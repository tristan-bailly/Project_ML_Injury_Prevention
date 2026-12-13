import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "savefig.bbox": "tight",
})

ROOT = Path(__file__).resolve().parent.parent
OUT = str(ROOT / "report" / "figures") + "/"
Path(OUT).mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "CSV" / "top14_ml_features_v2.csv", parse_dates=["match_date", "next_match_date"])


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h


df["acwr_bin"] = pd.qcut(df.acwr_ewma, 8)
settled = df[df.matches_since_return.isna() | (df.matches_since_return >= 5)]
fig, ax = plt.subplots(figsize=(5.8, 2.5))
bins = df.acwr_bin.cat.categories
x = np.arange(len(bins))
for d, lab, col, off in [(df, "All rows", ORANGE, -0.1), (settled, "Settled players ($\\geq$5 matches since last return)", BLUE, 0.1)]:
    t = d.groupby("acwr_bin", observed=False).y.agg(["sum", "count"])
    r = t["sum"] / t["count"]
    ci = np.array([wilson(k, n) for k, n in zip(t["sum"], t["count"])])
    ax.errorbar(x + off, r, yerr=[r - ci[:, 0], ci[:, 1] - r], fmt="o", ms=5, color=col, capsize=2.5, lw=1.2,
                mec="white", mew=0.8, label=lab)
ax.set_xticks(x); ax.set_xticklabels([f"{b.left:.1f}–{b.right:.1f}" for b in bins], rotation=0, fontsize=7)
ax.set_xlabel("ACWR (EWMA 7 d / 28 d), octiles"); ax.set_ylabel("P(injury return next)")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.legend(frameon=False, loc="upper left", fontsize=7.5); ax.grid(axis="x", visible=False)
fig.savefig(OUT + "acwr.pdf"); plt.close(fig)
med = df.groupby("acwr_bin", observed=False).matches_since_return.median()

fig, axs = plt.subplots(1, 2, figsize=(5.8, 2.4), sharey=True)
a = df.groupby(pd.cut(df.matches_since_return, [-1, 0, 2, 4, 9, 1000], labels=["0\n(return)", "1–2", "3–4", "5–9", "10+"]), observed=False).y.mean()
b = df.groupby(pd.cut(df.career_matches, [0, 20, 50, 100, 200, 600], labels=["$\\leq$20", "21–50", "51–100", "101–200", ">200"]), observed=False).y.mean()
for axx, s_, title, xl in [(axs[0], a, "Matches since last injury return", ""), (axs[1], b, "Career matches", "")]:
    axx.bar(range(len(s_)), s_.values, 0.62, color=BLUE)
    for i, v in enumerate(s_.values):
        axx.text(i, v + 0.004, f"{v:.0%}", ha="center", fontsize=7.5, color=INK)
    axx.axhline(df.y.mean(), color=GRAY, lw=1, ls=(0, (3, 3)))
    axx.set_xticks(range(len(s_))); axx.set_xticklabels(s_.index, fontsize=7.5)
    axx.set_title(title, color=INK); axx.grid(axis="x", visible=False)
axs[0].set_ylabel("P(injury return next)")
axs[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
axs[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
fig.savefig(OUT + "history.pdf"); plt.close(fig)


tg = pd.read_csv(ROOT / "CSV" / "top14_target_v2.csv", parse_dates=["match_date"])
pos = tg[tg.injury_return == 1]
month_rate = tg.groupby(tg.match_date.dt.month).injury_return.mean()
fig, axs = plt.subplots(1, 2, figsize=(5.8, 2.2))
axs[0].hist(pos.missed_club_matches, bins=np.arange(3, 41), color=ORANGE, edgecolor="white", linewidth=0.4)
axs[0].set_title("Missed club matches (positives)", color=INK)
axs[0].set_xlabel("club matches missed")
axs[0].grid(axis="x", visible=False)
months = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
axs[1].bar(month_rate.index, month_rate.values, 0.7, color=BLUE)
axs[1].set_xticks(range(1, 13))
axs[1].set_xticklabels(months)
axs[1].set_title("Label rate by month", color=INK)
axs[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
axs[1].grid(axis="x", visible=False)
fig.savefig(OUT + "target.pdf"); plt.close(fig)
