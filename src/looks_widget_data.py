"""Data for the L2 interactive looks figure.

Regenerates the post's 5,000 overall-audit label streams (seed 20261125, shared
across error rates) and, for each true error rate and number of equally spaced
looks, reports how often each bound passes the judge and the mean labels used.
Also exports a few example streams: bound paths every 10 labels plus exact stop
labels per look schedule. Reuses the shipped engine in the anonymous code package
so the 1-look and 20-look numbers must match judge_audit.json exactly.

Usage: python3 src/looks_widget_data.py . results/looks_widget.json
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1] + "/src")
import judge_audit as ja  # noqa: E402

SEED, TRIALS, N, THETA, ALPHA = 20261125, 5000, 1000, 0.10, 0.05
ERRORS = [0.06, 0.08, 0.10, 0.12]
LOOKS = [1, 2, 4, 5, 10, 20, 25, 50, 100, 1000]
N_EXAMPLES = 40
STEP = 10

t0 = time.time()
U = np.random.default_rng(SEED).random((TRIALS, N))
ones = np.ones((TRIALS, N))
out = dict(seed=SEED, trials=TRIALS, labels_cap=N, theta=THETA, alpha=ALPHA, looks=LOOKS,
           path_step=STEP, errors={})
for e in ERRORS:
    r = (U < e).astype(float)
    res, extra = ja.run_audit(r, ones, THETA, record_paths=True)
    xu = extra["xu_path"]                                  # certified bound after each label
    k = np.cumsum(r, axis=1)                               # errors seen after each label
    n = np.arange(1, N + 1)[None, :].repeat(TRIALS, 0)
    rates = {}
    stops = {"cp": {}, "xu": {}}
    for K in LOOKS:
        at = np.arange(1, K + 1) * (N // K)                # labels at each look
        cp = ja.cp_upper(k[:, at - 1], n[:, at - 1], ALPHA)
        rows = {}
        for name, clear in (("cp", cp <= THETA), ("xu", xu[:, at - 1] <= THETA + 1e-12)):
            anyc = clear.any(axis=1)
            lab = np.where(anyc, at[np.argmax(clear, axis=1)], N)
            rows[name] = dict(pass_rate=round(float(anyc.mean()), 4),
                              mean_labels=round(float(lab.mean()), 1))
            stops[name][str(K)] = [int(x) if a else None for x, a in
                                   zip(lab[:N_EXAMPLES], anyc[:N_EXAMPLES])]
        rates[str(K)] = rows
    idx = np.arange(STEP, N + 1, STEP) - 1
    cp_path = ja.cp_upper(k[:N_EXAMPLES][:, idx], n[:N_EXAMPLES][:, idx], ALPHA)
    out["errors"][f"{e:.2f}"] = dict(
        rates=rates,
        examples=dict(cp=np.round(cp_path, 4).tolist(),
                      xu=np.round(xu[:N_EXAMPLES][:, idx], 4).tolist(),
                      stops=stops))
    print(f"e={e:.2f} {time.time() - t0:.0f}s  K=1 cp {rates['1']['cp']['pass_rate']}  "
          f"K=20 cp {rates['20']['cp']['pass_rate']} xu {rates['20']['xu']['pass_rate']}", flush=True)

with open(sys.argv[2], "w") as f:
    json.dump(out, f, separators=(",", ":"))
