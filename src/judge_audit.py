"""LLM-judge audit, fixed-sample vs anytime-valid bound, 1 vs 20 looks.

Question. A team audits an LLM judge by buying human labels and asks "is the
judge's error rate at most theta?". If they peek at the running bound and stop
as soon as it clears theta, how often do they certify a judge that is actually
worse than theta, how many labels do they spend, and how often do they end with
no decision?

Bounds compared on IDENTICAL label streams (common random numbers across
methods, look schedules and true error rates):
  cp_1      Clopper-Pearson one-sided 95% upper bound, one look at N labels
  cp_20     same bound, analyst looks every N/20 labels and stops at the first
            look where it clears theta (the usual peeking dashboard)
  cp_bonf20 Clopper-Pearson at alpha/20 per look, 20 looks (valid fixed-sample
            alternative to anytime validity)
  xu_1      Xu et al. betting e-process, certified bound, one look at N
  xu_20     same certified bound, 20 looks, stop at first clearing look
  xu_cont   same certified bound, checked after every label

Xu bound. Reuses the e-process reproduced in reproduce_xu_sim.py
(arXiv 2406.10490v2, GridMartingale): hypotheses H_j: error >= theta'_j on a
101-point grid, xi_j = theta'_j - r, lambda = sum xi / (sum xi + sum xi^2)
clipped to [0, 0.5/|min xi_j|], threshold log(1/alpha). Reported value is the
CERTIFIED grid point under the paper's Eq. (4) rule (every larger grid point
crossed), not the next uncertified candidate that simulation.py logs. One
difference from Xu's simulation: the grid indexes the error target rather than
a score threshold beta, so the lambda cap is per hypothesis. --check verifies
the vectorized engine against the scalar reproduction on Xu's own setting.

Part 2 (rare-failure slice). Same streams, a judge with 5% true failures, 3%
false-fail rate on passing outputs and miss rate m on true failures. Overall
error audit (theta 0.10) vs miss-rate audit on the failure slice (theta 0.20).
Labels are bought at random, so about 5% land in the slice.

Zero model calls, zero paid calls. numpy + scipy (+ matplotlib for --plot).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import beta as beta_dist

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
ALPHA = 0.05
N_LABELS = 1000
N_LOOKS = 20
GRID = np.round(np.linspace(0.0, 1.0, 101), 10)


class XuCertified:
    """Vectorized Xu GridMartingale (Eq. 4 certified rule) over T independent trials.

    Hypotheses are ordered so that a larger grid index is easier to certify; the
    certificate starts at the top and walks down. addobs takes xi of shape (T, G).
    """

    def __init__(self, T, G, cap, quirk=True):
        self.T, self.G = T, G
        self.idx = np.full(T, G - 1, dtype=np.int64)
        self.logw = np.zeros((T, G))
        self.s1 = np.zeros((T, G))
        self.s2 = np.zeros((T, G))
        self.lam = np.zeros((T, G))
        self.cap = np.broadcast_to(np.asarray(cap, dtype=float), (G,))
        self.thres = -math.log(ALPHA)
        self.j = np.arange(G)
        self.quirk = quirk  # False: bet only when sum xi > 0 (removes the sign quirk)

    def addobs(self, xi):
        live = (self.j[None, :] <= self.idx[:, None]) & (self.idx[:, None] > 0)
        xi = np.where(live, xi, 0.0)
        self.logw += np.log1p(self.lam * xi)
        self.s1 += xi
        self.s2 += xi * xi
        crossed = (self.logw >= self.thres) & live
        has = self.idx > 0
        rows = np.nonzero(has)[0]
        top_cross = np.zeros(self.T, dtype=bool)
        top_cross[rows] = crossed[rows, self.idx[rows] - 1]
        if top_cross.any():
            r = np.nonzero(top_cross)[0]
            below = self.j[None, :] < self.idx[r][:, None]
            nc = (~crossed[r]) & below
            anync = nc.any(axis=1)
            last_nc = np.where(anync, self.G - 1 - np.argmax(nc[:, ::-1], axis=1), -1)
            self.idx[r] = last_nc + 1
        den = self.s1 + self.s2
        # den != 0, as in Xu's code (den can be negative early; that sign quirk is kept)
        lam = np.divide(self.s1, den, out=np.zeros_like(self.s1), where=den != 0)
        if not self.quirk:
            lam = np.where(self.s1 > 0, lam, 0.0)
        lam = np.clip(lam, 0.0, self.cap[None, :])
        live = (self.j[None, :] <= self.idx[:, None]) & (self.idx[:, None] > 0)
        self.lam = np.where(live, lam, 0.0)


def cp_upper(k, n, alpha):
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    out = np.ones(np.broadcast(k, n).shape)
    ok = (n > 0) & (k < n)
    out[ok] = beta_dist.ppf(1 - alpha, (k + 1)[ok] if k.shape else k + 1,
                            (n - k)[ok] if np.ndim(n - k) else n - k)
    return out


def run_audit(r, active, theta, record_paths=False):
    """r, active: (T, N) arrays. active marks labels that fall in the audited slice.

    Returns per-trial outcomes for every method, all on the same streams.
    """
    T, N = r.shape
    look_at = np.arange(1, N_LOOKS + 1) * (N // N_LOOKS)  # labels at each look
    cap = 0.5 / np.maximum(1.0 - GRID, 1e-12)
    eng = XuCertified(T, len(GRID), cap)
    theta_idx = int(round(theta * 100))
    xu_bound_at_look = np.zeros((T, N_LOOKS))
    xu_first_label = np.full(T, -1)
    xu_path = np.zeros((T, N)) if record_paths else None
    k = np.zeros(T)
    n = np.zeros(T)
    k_look = np.zeros((T, N_LOOKS))
    n_look = np.zeros((T, N_LOOKS))
    li = 0
    for t in range(N):
        a = active[:, t]
        rt = r[:, t]
        xi = (GRID[None, :] - rt[:, None]) * a[:, None]
        eng.addobs(xi)
        k += rt * a
        n += a
        cert = eng.idx <= theta_idx
        newly = cert & (xu_first_label < 0)
        xu_first_label[newly] = t + 1
        if record_paths:
            xu_path[:, t] = GRID[eng.idx]
        if t + 1 == look_at[li]:
            xu_bound_at_look[:, li] = GRID[eng.idx]
            k_look[:, li] = k
            n_look[:, li] = n
            li += 1
            if li == N_LOOKS:
                break
    cp_look = cp_upper(k_look, n_look, ALPHA)
    cpb_look = cp_upper(k_look, n_look, ALPHA / N_LOOKS)

    def first_look(clear):
        any_ = clear.any(axis=1)
        first = np.argmax(clear, axis=1)
        labels = np.where(any_, look_at[first], N)
        return any_, labels

    out = {}
    c = cp_look[:, -1] <= theta
    out["cp_1"] = (c, np.full(T, N))
    out["cp_20"] = first_look(cp_look <= theta)
    out["cp_bonf20"] = first_look(cpb_look <= theta)
    c = xu_bound_at_look[:, -1] <= theta + 1e-12
    out["xu_1"] = (c, np.full(T, N))
    out["xu_20"] = first_look(xu_bound_at_look <= theta + 1e-12)
    cc = xu_first_label > 0
    out["xu_cont"] = (cc, np.where(cc, xu_first_label, N))
    extra = dict(look_at=look_at, cp_look=cp_look, xu_bound_at_look=xu_bound_at_look,
                 n_look=n_look, k_look=k_look, xu_path=xu_path)
    return out, extra


def rate(flags):
    k, n = int(np.sum(flags)), len(flags)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return dict(k=k, n=n, rate=round(k / n, 4), cp95=[round(lo, 4), round(hi, 4)])


def mean_se(x):
    x = np.asarray(x, dtype=float)
    return dict(mean=round(float(x.mean()), 1), se=round(float(x.std(ddof=1) / math.sqrt(len(x))), 1))


def summarize(out):
    s = {}
    for m, (cert, labels) in out.items():
        s[m] = dict(certified=rate(cert), inconclusive=rate(~cert), labels=mean_se(labels),
                    labels_if_certified=mean_se(labels[cert]) if cert.sum() > 1 else None)
    return s


def check_against_reproduction(seeds=20):
    """Run the vectorized engine on Xu Sec 4.1 'all' and compare with the scalar reproduction."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import reproduce_xu_sim as rep
    T, L = seeds, rep.LABELS
    p = np.zeros((T, L)); y = np.zeros((T, L))
    for i, s in enumerate(range(1, seeds + 1)):
        rng = np.random.default_rng(s)
        for t in range(L):
            p[i, t] = rng.random(); y[i, t] = float(rng.random() <= p[i, t])
    grid = np.linspace(0.0, 1.0, rep.N_BETAS)
    eng = XuCertified(T, rep.N_BETAS, 0.5 / abs(rep.THETA - 1))
    for t in range(L):
        risk = (1 - y[:, t])[:, None] * (grid[None, :] <= p[:, t][:, None])
        eng.addobs(rep.THETA - risk)
    mine = grid[eng.idx]
    ref = np.array([rep.run_trial("all", s, rule="eq4")["certified"] for s in range(1, seeds + 1)])
    return dict(seeds=seeds, max_abs_diff=float(np.max(np.abs(mine - ref))),
                identical=bool(np.allclose(mine, ref)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--theta", type=float, default=0.10)
    ap.add_argument("--errors", default="0.04,0.06,0.08,0.09,0.10,0.11,0.12")
    ap.add_argument("--slice-miss", default="0.10,0.20,0.30,0.40")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--part", choices=["overall", "slice", "both"], default="both",
                    help="run one part per call; results merge into --json")
    ap.add_argument("--json", default=os.path.join(RESULTS, "judge_audit.json"))
    ap.add_argument("--paths", default=os.path.join(RESULTS, "example_paths.npz"))
    a = ap.parse_args()
    t0 = time.time()
    res = dict(question="LLM-judge audit: fixed-sample vs anytime-valid bound, 1 vs 20 looks",
               alpha=ALPHA, labels_cap=N_LABELS, looks=N_LOOKS, look_every=N_LABELS // N_LOOKS,
               theta=a.theta, trials=a.trials, seed=a.seed, grid="theta' = 0.00..1.00 step 0.01")
    if os.path.exists(a.json):  # merge parts run in separate calls
        old = json.load(open(a.json))
        if old.get("trials") == a.trials and old.get("seed") == a.seed:
            res.update({k: v for k, v in old.items() if k in ("engine_check", "overall", "slice")})
    if a.check:
        res["engine_check"] = check_against_reproduction()
        print("engine check", res["engine_check"], flush=True)
    ones = np.ones((a.trials, N_LABELS), dtype=bool)
    if a.part in ("overall", "both"):
        run_overall(a, res, ones, t0)
    if a.part in ("slice", "both"):
        run_slice(a, res, ones, t0)
    res["seconds_last_call"] = round(time.time() - t0, 1)
    with open(a.json, "w") as f:
        json.dump(res, f, indent=1)


def run_overall(a, res, ones, t0):
    rng = np.random.default_rng(a.seed)
    U = rng.random((a.trials, N_LABELS))  # one stream per trial, shared by every e and method
    res["overall"] = {}
    for e in [float(x) for x in a.errors.split(",")]:
        r = (U < e).astype(float)
        out, extra = run_audit(r, ones, a.theta, record_paths=(e == a.theta))
        res["overall"][f"{e:.2f}"] = dict(null_true=bool(e >= a.theta - 1e-12), **summarize(out))
        if e == a.theta:
            np.savez_compressed(a.paths, look_at=extra["look_at"], cp_look=extra["cp_look"][:200],
                                xu_path=extra["xu_path"][:200].astype(np.float32),
                                cp20_cert=out["cp_20"][0][:200])
        print(f"e={e:.2f} done {time.time() - t0:.0f}s", flush=True)



def run_slice(a, res, ones, t0):
    # Part 2: rare-failure slice on its own streams, shared across miss rates and methods
    rng = np.random.default_rng(a.seed + 1)
    PI, F, THETA_S = 0.05, 0.03, 0.20
    U1 = rng.random((a.trials, N_LABELS))
    U2 = rng.random((a.trials, N_LABELS))
    fail = U1 < PI
    res["slice"] = dict(failure_rate=PI, false_fail_on_passes=F, theta_overall=a.theta,
                        theta_slice=THETA_S, mean_slice_labels_at_cap=round(float(fail.sum(1).mean()), 1),
                        by_miss_rate={})
    for m in [float(x) for x in a.slice_miss.split(",")]:
        wrong = np.where(fail, U2 < m, U2 < F).astype(float)
        overall_err = PI * m + (1 - PI) * F
        o_out, _ = run_audit(wrong, ones, a.theta)
        s_out, _ = run_audit(wrong, fail, THETA_S)
        res["slice"]["by_miss_rate"][f"{m:.2f}"] = dict(
            true_overall_error=round(overall_err, 4), overall_agreement=round(1 - overall_err, 4),
            overall_null_true=bool(overall_err >= a.theta),
            slice_null_true=bool(m >= THETA_S - 1e-12),
            overall=summarize(o_out), slice=summarize(s_out))
        print(f"slice m={m:.2f} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
