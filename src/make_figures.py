"""Blog post figures. Reads results/judge_audit.json and results/alt_bounds.json, writes PNGs.

usage: python3 src/make_figures.py [out_dir]   (default: figures/)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "figures")
R2 = json.load(open(os.path.join(HERE, "judge_audit.json")))
R3 = json.load(open(os.path.join(HERE, "alt_bounds.json")))
P = np.load(os.path.join(HERE, "example_paths.npz"))
theta, alpha = R3["theta"], R3["alpha"]

INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
# colour follows the method in every figure; order validated for adjacent pairs (light mode)
M = {
    "xu": ("Xu et al. betting bound", "#257de0", "D", "-"),
    "cp_1": ("Clopper-Pearson, checked once", "#00b894", "o", "-"),
    "cp_bonf20": ("Clopper-Pearson at α/20", "#f2a600", "^", "-"),
    "gs_pocock": ("Group sequential, Pocock", "#ee7fac", "v", "-"),
    "gs_obf": ("Group sequential, O'Brien-Fleming", "#008a17", "s", "-"),
    "wsr": ("Waudby-Smith and Ramdas betting", "#6a4ce2", "P", "--"),
    "cp_20": ("Clopper-Pearson, checked 20 times", "#f47230", "s", "-"),
}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 2})
B = R3["by_error"]


def style(ax, title):
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.grid(axis="y", color=GRIDC, lw=0.8)


# Figure 1: once vs 20 times
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
ax = axs[0]
es = ["0.10", "0.11", "0.12"]
x = np.arange(len(es))
w = 0.36
for j, m in enumerate(["cp_1", "cp_20"]):
    lab, col, _, _ = M[m]
    r = np.array([B[e][m]["certified"]["rate"] for e in es]) * 100
    lo = np.array([B[e][m]["certified"]["cp95"][0] for e in es]) * 100
    hi = np.array([B[e][m]["certified"]["cp95"][1] for e in es]) * 100
    xx = x + (j - 0.5) * (w + 0.02)
    ax.bar(xx, r, width=w, color=col, label=lab, zorder=2)
    ax.errorbar(xx, r, yerr=[r - lo, hi - r], fmt="none", ecolor=INK2, lw=1, zorder=3)
    for xi, ri in zip(xx, r):
        ax.text(xi, ri + 0.8, f"{ri:.1f}%", ha="center", va="bottom", color=INK, fontsize=8)
ax.axhline(alpha * 100, color=INK, lw=1, ls="--", zorder=4)
ax.text(x[-1] + 0.45, alpha * 100 + 0.4, "promised 5%", color=INK2, ha="right", va="bottom", fontsize=8)
ax.set_xticks(x, ["0.10\n(exactly at the bar)", "0.11", "0.12"])
ax.set_ylim(0, 21)
ax.set_xlabel("true judge error")
ax.set_ylabel("audits that pass a judge failing the 10% bar (%)")
style(ax, "A. Passing a judge that should fail")
ax.legend(frameon=False, fontsize=8, loc="upper right")

ax = axs[1]
look_at, cp_look, xu_path, cp20 = P["look_at"], P["cp_look"], P["xu_path"], P["cp20_cert"]
i = int(np.argmax(cp20))
ax.plot(look_at, cp_look[i], color=M["cp_20"][1], marker="s", ms=7, mec="white", mew=1, lw=1.5,
        label="Clopper-Pearson bound at each look")
ax.plot(np.arange(1, xu_path.shape[1] + 1), xu_path[i], color=M["xu"][1], drawstyle="steps-post",
        label="Xu et al. betting bound (certified)")
first = int(np.argmax(cp_look[i] <= theta))
ax.annotate(f"look {first + 1}: bound dips to the bar,\naudit stops and passes the judge",
            (look_at[first], cp_look[i][first]), xytext=(look_at[first] + 60, 0.25), color=INK,
            fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
ax.axhline(theta, color=INK2, lw=1, ls="--")
ax.text(995, theta - 0.006, "bar = true error = 0.10", color=INK2, ha="right", va="top", fontsize=8)
ax.set_ylim(0, 0.4)
ax.set_xlabel("human labels collected")
ax.set_ylabel("95% upper bound on judge error")
style(ax, "B. One simulated audit of a judge with error exactly 0.10")
ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig1_once_vs_20.png"), dpi=170, facecolor="white")

# Figure 2: what a valid way to check 20 times costs
alt = ["0.04", "0.06", "0.08", "0.09"]
xa = [float(e) for e in alt]
order = ["xu", "cp_1", "cp_bonf20", "gs_pocock", "gs_obf", "wsr"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
for m in order:
    lab, col, mk, ls = M[m]
    axs[0].plot(xa, [B[e][m]["certified"]["rate"] * 100 for e in alt], color=col, marker=mk, ls=ls,
                ms=7, mec="white", mew=1, label=lab)
    if m != "cp_1":
        axs[1].plot(xa, [B[e][m]["labels"]["mean"] for e in alt], color=col, marker=mk, ls=ls,
                    ms=7, mec="white", mew=1, label=lab)
ax = axs[0]
ax.set_ylim(0, 104)
ax.set_xlabel("true judge error (bar: 0.10)")
ax.set_ylabel("audits that pass a good judge by 1,000 labels (%)")
style(ax, "A. Power: passing judges that meet the bar")
ax.legend(frameon=False, fontsize=8, loc="lower left")
ax = axs[1]
ax.axhline(R3["labels_cap"], color=M["cp_1"][1], lw=2)
ax.text(xa[0], R3["labels_cap"] + 12, "checked once: always 1,000", color=INK2, va="bottom", fontsize=8)
ax.set_ylim(0, R3["labels_cap"] * 1.1)
ax.set_xlabel("true judge error (bar: 0.10)")
ax.set_ylabel("mean labels collected before stopping")
style(ax, "B. Label cost when checking every 50 labels")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_cost_of_validity.png"), dpi=170, facecolor="white")
print("wrote figures to", OUT, "example audit", i)
