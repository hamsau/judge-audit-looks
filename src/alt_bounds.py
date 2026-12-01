"""Valid alternatives to peeking, on the identical streams used by judge_audit.py.

judge_audit.py showed that checking a Clopper-Pearson bound
every 50 labels raises false certification from 4.5% to 17.6% at true error
0.10, while the certified Xu bound stays below alpha at any look schedule but
certifies near-threshold judges about half as often as one look at 1,000.
This run asks what a valid alternative costs, and whether the power gap is
Xu's betting rule or anytime validity itself.

Same streams as judge_audit.py: seed 20261125, U ~ U[0,1]^(T x N), r = 1{U < e}.

Methods (all valid unless marked):
  cp_1        Clopper-Pearson one-sided upper bound, one look at N
  cp_20       same, stop at first of 20 looks that clears theta (INVALID)
  cp_bonf20   CP at alpha/20 at each look
  gs_pocock   exact discrete group-sequential design, 20 planned looks,
              constant nominal CP level alpha' calibrated so the exact
              crossing probability at e = theta is <= alpha
  gs_obf      exact discrete group-sequential design, 20 planned looks,
              O'Brien-Fleming-type alpha spending (Lan-DeMets)
  xu          certified Xu GridMartingale bound (as in judge_audit.py, code-faithful lambda)
  xu_fix      same, lambda set to 0 unless sum xi > 0 (removes the sign quirk)
  xu_fix_1h   Xu lambda without the quirk, single hypothesis H: e >= theta
              (no grid, isolates the cost of reporting a full bound)
  wsr         betting test of H: e >= theta, Waudby-Smith and Ramdas
              predictable plug-in lambda, truncated at 0.5 / (1 - theta)
Anytime methods certify at the first label where wealth crosses 1/alpha
(Ville); 1 look and 20 looks certify the same streams, only labels differ.

Zero model calls, zero paid calls. numpy + scipy.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import beta as beta_dist, binom, norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge_audit import (ALPHA, GRID, N_LABELS, N_LOOKS, XuCertified,  # noqa: E402
                                  cp_upper, mean_se, rate)

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
LOOK_AT = np.arange(1, N_LOOKS + 1) * (N_LABELS // N_LOOKS)


def cp_cutoff(n, level, theta):
    """Largest k with CP upper bound (one-sided, at `level`) <= theta, or -1."""
    ks = np.arange(n + 1)
    ok = cp_upper(ks, np.full(n + 1, n), level) <= theta
    return int(ks[ok].max()) if ok.any() else -1


def crossing_profile(cutoffs, theta):
    """Exact P(first crossing at look j) under e = theta, binomial increments."""
    step = N_LABELS // N_LOOKS
    inc = binom.pmf(np.arange(step + 1), step, theta)
    dist = np.zeros(N_LABELS + 1)
    dist[0] = 1.0
    out = []
    for j, n in enumerate(LOOK_AT):
        nd = np.convolve(dist, inc)[: N_LABELS + 1]
        c = cutoffs[j]
        mass = nd[: c + 1].sum() if c >= 0 else 0.0
        if c >= 0:
            nd[: c + 1] = 0.0
        out.append(mass)
        dist = nd
    return np.array(out)


def pocock_design(theta):
    lo, hi = ALPHA / N_LOOKS, ALPHA
    for _ in range(60):
        mid = (lo + hi) / 2
        cut = [cp_cutoff(int(n), mid, theta) for n in LOOK_AT]
        if crossing_profile(cut, theta).sum() <= ALPHA:
            lo = mid
        else:
            hi = mid
    cut = [cp_cutoff(int(n), lo, theta) for n in LOOK_AT]
    return dict(nominal_level=lo, cutoffs=cut, exact_size=float(crossing_profile(cut, theta).sum()))


def obf_design(theta):
    """Lan-DeMets O'Brien-Fleming-type spending, one-sided: a(t) = 2 - 2 Phi(z_{1-alpha/2} / sqrt t)."""
    t = LOOK_AT / N_LABELS
    spend = 2 - 2 * norm.cdf(norm.ppf(1 - ALPHA / 2) / np.sqrt(t))
    cut = []
    for j, n in enumerate(LOOK_AT):
        best = -1
        for c in range(-1, int(n) + 1):  # largest cutoff keeping cumulative crossing <= spend
            if crossing_profile(cut + [c] + [-1] * (N_LOOKS - j - 1), theta)[: j + 1].sum() <= spend[j] + 1e-15:
                best = c
            else:
                break
        cut.append(best)
    return dict(spending=[float(x) for x in spend], cutoffs=cut,
                exact_size=float(crossing_profile(cut, theta).sum()))


def run(e, U, theta, designs):
    T, N = U.shape
    r = (U < e).astype(float)
    cap = 0.5 / np.maximum(1.0 - GRID, 1e-12)
    theta_idx = int(round(theta * 100))
    engines = dict(xu=XuCertified(T, len(GRID), cap, quirk=True),
                   xu_fix=XuCertified(T, len(GRID), cap, quirk=False))
    first = {m: np.full(T, -1) for m in ("xu", "xu_fix", "xu_fix_1h", "wsr")}
    # single-hypothesis Xu lambda (quirk removed)
    h_logw = np.zeros(T); h_s1 = np.zeros(T); h_s2 = np.zeros(T); h_lam = np.zeros(T)
    hcap = 0.5 / (1 - theta)
    # WSR predictable plug-in
    w_logw = np.zeros(T); w_sum = np.zeros(T); w_sq = np.full(T, 0.25); w_lam = np.zeros(T)
    thres = -math.log(ALPHA)
    cum = np.cumsum(r, axis=1)
    for t in range(N):
        rt = r[:, t]
        xi = GRID[None, :] - rt[:, None]
        for m in ("xu", "xu_fix"):
            eng = engines[m]
            eng.addobs(xi)
            hit = (eng.idx <= theta_idx) & (first[m] < 0)
            first[m][hit] = t + 1
        # single hypothesis, Xu lambda without the quirk
        x = theta - rt
        h_logw += np.log1p(h_lam * x)
        h_s1 += x; h_s2 += x * x
        hit = (h_logw >= thres) & (first["xu_fix_1h"] < 0)
        first["xu_fix_1h"][hit] = t + 1
        den = h_s1 + h_s2
        h_lam = np.where((h_s1 > 0) & (den > 0), np.minimum(h_s1 / np.where(den > 0, den, 1), hcap), 0.0)
        # WSR: lambda_t uses mu-hat and sigma-hat through t-1
        w_logw += np.log1p(w_lam * x)
        hit = (w_logw >= thres) & (first["wsr"] < 0)
        first["wsr"][hit] = t + 1
        mu_prev = (0.5 + w_sum) / (t + 1)  # mu-hat_{t} built from r_1..r_{t}
        w_sum += rt
        w_sq += (rt - mu_prev) ** 2  # (r_i - mu-hat_{i-1})^2, WSR's sigma-hat numerator
        k = t + 2  # lambda for observation k = t + 2 uses sigma-hat_{k-1} with k-1 = t+1 obs
        sig2 = w_sq / (t + 2)
        w_lam = np.minimum(np.sqrt(2 * math.log(1 / ALPHA) / (sig2 * (k - 1) * math.log(k))), hcap)

    k_look = cum[:, LOOK_AT - 1]
    n_look = np.broadcast_to(LOOK_AT, k_look.shape)
    out = {}

    def first_look(clear):
        any_ = clear.any(axis=1)
        return any_, np.where(any_, LOOK_AT[np.argmax(clear, axis=1)], N)

    cpl = cp_upper(k_look, n_look, ALPHA)
    out["cp_1"] = (cpl[:, -1] <= theta, np.full(T, N), None)
    a, lab = first_look(cpl <= theta)
    out["cp_20"] = (a, lab, None)
    a, lab = first_look(cp_upper(k_look, n_look, ALPHA / N_LOOKS) <= theta)
    out["cp_bonf20"] = (a, lab, None)
    for name, d in designs.items():
        a, lab = first_look(k_look <= np.array(d["cutoffs"])[None, :])
        out[name] = (a, lab, None)
    for m in ("xu", "xu_fix", "xu_fix_1h", "wsr"):
        f = first[m]
        cert = f > 0
        at20 = np.where(cert, LOOK_AT[np.clip(np.searchsorted(LOOK_AT, np.maximum(f, 1)), 0, N_LOOKS - 1)], N)
        out[m] = (cert, at20, np.where(cert, f, N))
    res = {}
    for m, (cert, lab20, labc) in out.items():
        res[m] = dict(certified=rate(cert), inconclusive=rate(~cert), labels=mean_se(lab20),
                      labels_every_label=mean_se(labc) if labc is not None else None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--theta", type=float, default=0.10)
    ap.add_argument("--errors", default="0.04,0.06,0.08,0.09,0.10,0.11,0.12")
    ap.add_argument("--json", default=os.path.join(RESULTS, "alt_bounds.json"))
    a = ap.parse_args()
    t0 = time.time()
    res = dict(question="Cost of valid alternatives to peeking; same streams as judge_audit.py",
               alpha=ALPHA, labels_cap=N_LABELS, looks=N_LOOKS, theta=a.theta, trials=a.trials,
               seed=a.seed, by_error={})
    if os.path.exists(a.json):
        old = json.load(open(a.json))
        if old.get("trials") == a.trials and old.get("seed") == a.seed:
            res["by_error"] = old.get("by_error", {})
    designs = dict(gs_pocock=pocock_design(a.theta), gs_obf=obf_design(a.theta))
    res["designs"] = designs
    print("designs", {k: (v.get("nominal_level"), v["exact_size"]) for k, v in designs.items()}, flush=True)
    rng = np.random.default_rng(a.seed)
    U = rng.random((a.trials, N_LABELS))  # identical to judge_audit.py
    for e in [float(x) for x in a.errors.split(",")]:
        res["by_error"][f"{e:.2f}"] = dict(null_true=bool(e >= a.theta - 1e-12), **run(e, U, a.theta, designs))
        print(f"e={e:.2f} done {time.time() - t0:.0f}s", flush=True)
    with open(a.json, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
