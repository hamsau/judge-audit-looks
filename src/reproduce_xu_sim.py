"""Reproduction of Xu, Karampatziakis, Mineiro (arXiv 2406.10490v2), Sec. 4.1, Figure 2.

Reproduces the two baseline labeling policies ("all" and "oblivious") of the
numerical simulation: P ~ U[0,1], Y | P ~ Bern(P), risk 1{P >= beta, Y = 0},
theta = 0.1, alpha = 0.05, budget B = 0.3, 100-point beta grid, run until 2500
labels. Closed form: rho(beta) = (1 - beta)^2 / 2, so beta* = 1 - sqrt(2 theta).

Three readings of beta_hat are reported per trial:
  record    : the value simulation.py logs at the end (pre-update curbeta[1]),
              which is what the published Figure 2b / 2a are computed from
  certified : curbeta[0], the smallest grid beta the code has certified safe
  eq4       : certified under the paper's Eq. (4) rule (every grid beta above
              it must have crossed 1/alpha), instead of the code's argmax jump

Fidelity: written by reading github.com/neilzxu/active-rcps @ a67f85d
(IwUpperMartingale.py GridMartingale, Player.py, simulation.py, Risk.py).
The authors' code was read, not executed. Methods: "all"
(FullyObservedUpperMartingale), "oblivious" (DummyRegressor policy,
q = 0.3, PartialIwUpperMartingale), "cv_only" (q = 0.3 plus the exact
FalsePositivePredictor('mean') control variate).

Zero model calls, zero paid calls. numpy + scipy.
"""
import argparse
import json
import math
import sys
import time

import numpy as np

THETA, ALPHA, B, Q_MIN0, N_BETAS, LABELS = 0.1, 0.05, 0.3, 0.1, 100, 2500
BETA_STAR = 1 - math.sqrt(2 * THETA)  # 0.552786...


def rho(beta):
    return (1 - np.asarray(beta)) ** 2 / 2


class Grid:
    """Numpy re-implementation of IwUpperMartingale.GridMartingale."""

    def __init__(self, rule="argmax"):
        self.betas = np.linspace(0.0, 1.0, N_BETAS)
        self.stats = np.zeros((N_BETAS, 3))
        self.idx = N_BETAS - 1
        self.lam = np.zeros(N_BETAS)
        self.thres = -math.log(ALPHA)
        self.rule = rule
        self.skips = 0  # jumps that certified past an uncrossed grid beta

    @property
    def certified(self):
        return self.betas[self.idx]

    @property
    def candidate(self):
        return self.betas[max(0, self.idx - 1)]

    def addobs(self, xi_full, ximin):
        if self.idx > 0:
            xi = xi_full[: self.idx + 1]
            self.stats[:, 0] += np.log1p(self.lam * xi)
            self.stats[:, 1] += xi
            self.stats[:, 2] += xi ** 2
            crossed = self.stats[:, 0] >= self.thres
            if crossed[self.idx - 1]:
                new = int(np.argmax(crossed))  # authors' rule
                if not crossed[new: self.idx].all():
                    self.skips += 1
                if self.rule == "eq4":
                    # smallest i with crossed[i .. idx-1] all True
                    new = self.idx
                    while new > 0 and crossed[new - 1]:
                        new -= 1
                self.idx = new
                self.betas = self.betas[: new + 1]
                self.stats = self.stats[: new + 1]
        if self.idx > 0:
            s1, s2 = self.stats[:, 1], self.stats[:, 2]
            den = s1 + s2
            lam = np.divide(s1, den, out=np.zeros_like(s1), where=den != 0)
            self.lam = np.clip(lam, 0, 0.5 / abs(ximin))
        else:
            self.lam = np.zeros_like(self.betas)


def run_trial(method, seed, rule="argmax", trace=False):
    rng = np.random.default_rng(seed)
    g = Grid(rule)
    grid = np.linspace(0.0, 1.0, N_BETAS)
    q_min = Q_MIN0
    suml, n = 0, 0
    rec_betas, rec_labels = [g.certified], [0]
    path = []
    while suml < LABELS:
        p = rng.random()
        y = float(rng.random() <= p)
        r = (1 - y) * (grid <= p)
        cand_before = g.candidate
        if method == "all":
            suml += 1
            xi = THETA - r
            ximin = THETA - 1
        elif method == "oblivious":  # label w.p. q = 0.3, inverse-propensity weighted
            q = Q_MIN0 + (1 - Q_MIN0) * ((B - Q_MIN0) / (1 - Q_MIN0))
            L = float(rng.random() < q)
            suml += int(L)
            xi = THETA - (L / q) * r
            ximin = THETA - 1 / q_min
        else:  # "cv only": q = 0.3 plus the exact pretrain control variate
            # simulation.py optimal_cv_only_minimax: FalsePositivePredictor('mean'),
            # RiskPredictorPolicyPrimalPlayer never calls update_q_min, so the
            # martingale keeps q_min = 0.1 for its lambda cap
            q = B
            L = float(rng.random() < q)
            suml += int(L)
            cv = (1 - p) * (grid <= p)
            xi = THETA + (L / q) * (cv - r) - cv
            ximin = THETA - 1 / Q_MIN0
        g.addobs(xi, ximin)
        if method == "oblivious":  # LabellingPolicyPrimalPlayer.update
            q_min = max(Q_MIN0 + (1 - Q_MIN0) * ((B - Q_MIN0) / (1 - Q_MIN0)) - 1e-3, 0)
        n += 1
        if trace:
            path.append((p, y, g.idx))
        if g.certified < rec_betas[-1] or suml >= LABELS:
            rec_betas.append(cand_before)
            rec_labels.append(suml)
    out = dict(record=rec_betas[-1], certified=g.certified, skips=g.skips,
               points=n, rec_betas=rec_betas, rec_labels=rec_labels)
    if trace:
        out["path"] = path
    return out


def summarize(vals):
    v = np.asarray(vals, dtype=float)
    se = v.std(ddof=1) / math.sqrt(len(v))
    return dict(mean=round(float(v.mean()), 4), ci95=[round(float(v.mean() - 1.96 * se), 4),
                                                      round(float(v.mean() + 1.96 * se), 4)])


def rate(flags):
    k, n = int(np.sum(flags)), len(flags)
    # Clopper-Pearson 95%
    from scipy.stats import beta as bd
    lo = 0.0 if k == 0 else bd.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else bd.ppf(0.975, k + 1, n - k)
    return dict(k=k, n=n, rate=round(k / n, 4), cp95=[round(lo, 4), round(hi, 4)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=1)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    t0 = time.time()
    res = dict(paper="arXiv 2406.10490v2 Sec 4.1 Fig 2", theta=THETA, alpha=ALPHA, budget=B,
               labels=LABELS, n_betas=N_BETAS, beta_star=round(BETA_STAR, 4),
               smallest_safe_grid_beta=round(float(np.linspace(0, 1, N_BETAS)[
                   np.linspace(0, 1, N_BETAS) >= BETA_STAR][0]), 4),
               trials=a.trials, seeds=[a.seed0, a.seed0 + a.trials - 1], methods={})
    for method in ("all", "oblivious", "cv_only"):
        recs, certs, eq4s, skips = [], [], [], []
        for s in range(a.seed0, a.seed0 + a.trials):
            r = run_trial(method, s)
            e = run_trial(method, s, rule="eq4")
            recs.append(r["record"]); certs.append(r["certified"]); eq4s.append(e["certified"])
            skips.append(r["skips"] > 0)
        recs, certs, eq4s = map(np.array, (recs, certs, eq4s))
        res["methods"][method] = dict(
            final_beta_record=summarize(recs),
            final_beta_certified=summarize(certs),
            final_beta_eq4=summarize(eq4s),
            violation_record=rate(recs < BETA_STAR),
            violation_certified=rate(certs < BETA_STAR),
            violation_eq4=rate(eq4s < BETA_STAR),
            record_one_step_below_certified=round(float(np.mean(np.isclose(certs - recs, 1 / 99))), 4),
            trials_with_skip_jump=round(float(np.mean(skips)), 4),
            certified_rho_mean=round(float(rho(certs).mean()), 4),
        )
    res["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
