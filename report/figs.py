import json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import average_precision_score, brier_score_loss
warnings.filterwarnings("ignore")

BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Latin Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 2, "savefig.bbox": "tight",
})
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = str(ROOT / "report" / "figures") + "/"
Path(OUT).mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "CSV" / "top14_ml_features_v2.csv", parse_dates=["match_date", "next_match_date"])
G = json.load(open(ROOT / "CSV" / "feature_groups_v2.json"))
CAT = ["comp_level", "position"]
for c in CAT:
    df[c] = df[c].astype("category")
ALL = sum(G.values(), [])
SEASONS = list(range(2019, 2026))

def make_xgb():
    return xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                             min_child_weight=5, enable_categorical=True, tree_method="hist", n_jobs=2,
                             random_state=42, eval_metric="logloss")

def make_logreg(feats):
    num = [f for f in feats if f not in CAT]; cat = [f for f in feats if f in CAT]
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5))

def cal(tr, te):
    k, p0 = 50, tr.y.mean()
    a = tr.groupby("month").y.agg(["sum", "count"])
    return te.month.map((a["sum"] + k * p0) / (a["count"] + k)).fillna(p0).values

MODELS = {"Prevalence": ("prev", []), "Calendar baseline": ("cal", []), "Logistic regression (all)": ("lr", ALL),
          "XGB calendar": ("xgb", G["calendar"]), "XGB load": ("xgb", G["load"]), "XGB history": ("xgb", G["history"]),
          "XGB biometrics": ("xgb", G["bio"]), "XGB all but calendar": ("xgb", [f for f in ALL if f not in G["calendar"]]),
          "XGB all": ("xgb", ALL)}
out = []
for s in SEASONS:
    tr = df[(df.season < s) & (df.next_match_date < pd.Timestamp(s, 7, 1))]; te = df[df.season == s]
    r = te[["player_id", "season", "y"]].copy()
    for n, (k, f) in MODELS.items():
        if k == "prev": p = np.full(len(te), tr.y.mean())
        elif k == "cal": p = cal(tr, te)
        elif k == "lr": p = make_logreg(f).fit(tr[f], tr.y).predict_proba(te[f])[:, 1]
        else: p = make_xgb().fit(tr[f], tr.y).predict_proba(te[f])[:, 1]
        r[n] = p
    out.append(r)
oof = pd.concat(out, ignore_index=True)

rng = np.random.default_rng(0)
players = oof.player_id.unique()
idx = {p: np.where(oof.player_id.values == p)[0] for p in players}
boots = [np.concatenate([idx[p] for p in rng.choice(players, len(players))]) for _ in range(300)]
y = oof.y.values
stats = {}
for n in MODELS:
    v = oof[n].values
    bs = [average_precision_score(y[b], v[b]) for b in boots]
    stats[n] = (average_precision_score(y, v), *np.percentile(bs, [2.5, 97.5]))

order = ["XGB all", "Logistic regression (all)", "XGB all but calendar", "XGB history", "XGB load",
         "XGB biometrics", "XGB calendar", "Calendar baseline", "Prevalence"]
fig, ax = plt.subplots(figsize=(5.6, 3.0))
ypos = np.arange(len(order))[::-1]
for yy, n in zip(ypos, order):
    m, lo, hi = stats[n]
    col = BLUE if n.startswith("XGB") or n.startswith("Logistic") else GRAY
    if n in ("XGB all", "Logistic regression (all)"): col = BLUE
    elif n.startswith("XGB"): col = "#7fb0ec"
    ax.plot([lo, hi], [yy, yy], color=col, lw=2, solid_capstyle="round")
    ax.plot(m, yy, "o", color=col, ms=6, mec="white", mew=1.2)
    ax.text(hi + 0.002, yy, f"{m:.3f}", va="center", fontsize=8, color=INK)
prev = oof.y.mean()
ax.axvline(prev, color=GRAY, lw=1, ls=(0, (3, 3)))
ax.text(prev + 0.001, len(order) - 0.35, "prevalence", fontsize=7.5, color=INK2)
ax.set_yticks(ypos); ax.set_yticklabels(order)
ax.set_xlabel("PR-AUC (pooled out-of-time, 95% player-bootstrap CI)")
ax.set_xlim(0.09, 0.205); ax.grid(axis="y", visible=False)
fig.savefig(OUT + "ablation.pdf"); plt.close(fig)

per = {n: oof.groupby("season").apply(lambda d: average_precision_score(d.y, d[n])) for n in ["Prevalence", "Calendar baseline", "XGB load", "XGB all"]}
fig, ax = plt.subplots(figsize=(5.6, 2.6))
cols = {"Prevalence": GRAY, "Calendar baseline": AQUA, "XGB load": ORANGE, "XGB all": BLUE}
labels = [f"{s}/{str(s+1)[2:]}" for s in SEASONS]
for n, sr in per.items():
    ax.plot(range(len(SEASONS)), sr.values, marker="o", ms=4.5, color=cols[n], mec="white", mew=0.8,
            ls=(0, (3, 2)) if n == "Prevalence" else "-")
    ax.text(len(SEASONS) - 0.85, sr.values[-1], n, va="center", fontsize=8, color=INK)
ax.set_xticks(range(len(SEASONS))); ax.set_xticklabels(labels)
ax.set_xlim(-0.3, len(SEASONS) + 0.9); ax.set_ylabel("PR-AUC"); ax.set_xlabel("Test season")
ax.grid(axis="x", visible=False)
fig.savefig(OUT + "per_season.pdf"); plt.close(fig)

res = {}
for g, f in {"Biometrics": G["bio"], "Load": G["load"], "All features": ALL}.items():
    X, yy_ = df[f], df.y
    for name, cv in [("Seen players (KFold)", StratifiedKFold(5, shuffle=True, random_state=0).split(X, yy_)),
                     ("Unseen players (GroupKFold)", GroupKFold(5).split(X, yy_, df.player_id))]:
        p = np.zeros(len(df))
        for a, b in cv:
            p[b] = make_xgb().fit(X.iloc[a], yy_.iloc[a]).predict_proba(X.iloc[b])[:, 1]
        res[(g, name)] = average_precision_score(yy_, p)
fig, ax = plt.subplots(figsize=(4.6, 2.5))
groups = ["Biometrics", "Load", "All features"]; w = 0.36; x = np.arange(3)
for i, (name, col) in enumerate([("Seen players (KFold)", "#a8c9f2"), ("Unseen players (GroupKFold)", BLUE)]):
    vals = [res[(g, name)] for g in groups]
    ax.bar(x + (i - 0.5) * (w + 0.02), vals, w, color=col, label=name)
    for xi, v in zip(x, vals):
        ax.text(xi + (i - 0.5) * (w + 0.02), v + 0.003, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
ax.axhline(df.y.mean(), color=GRAY, lw=1, ls=(0, (3, 3)), label="Prevalence")
ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylabel("PR-AUC (5-fold CV)")
ax.set_ylim(0, 0.2); ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.5)
fig.savefig(OUT + "seen_unseen.pdf"); plt.close(fig)

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - h, c + h
df["acwr_bin"] = pd.qcut(df.acwr_ewma, 8)
settled = df[df.matches_since_return.isna() | (df.matches_since_return >= 5)]
fig, ax = plt.subplots(figsize=(5.6, 2.7))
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

s = 2025
tr = df[(df.season < s) & (df.next_match_date < pd.Timestamp(s, 7, 1))]; te = df[df.season == s]
p0 = make_xgb().fit(tr[ALL], tr.y).predict_proba(te[ALL])[:, 1]
mw = make_xgb(); mw.set_params(scale_pos_weight=(1 - tr.y.mean()) / tr.y.mean())
p1 = mw.fit(tr[ALL], tr.y).predict_proba(te[ALL])[:, 1]
fig, ax = plt.subplots(figsize=(3.4, 3.0))
ax.plot([0, 0.7], [0, 0.7], color=GRAY, lw=1, ls=(0, (3, 3)))
for p, lab, col in [(p0, "Unweighted", BLUE), (p1, "scale_pos_weight", ORANGE)]:
    q = pd.qcut(p, 10, duplicates="drop")
    r = pd.DataFrame({"p": p, "y": te.y.values}).groupby(q, observed=True).mean()
    ax.plot(r.p, r.y, "o-", ms=4, color=col, mec="white", mew=0.8,
            label=f"{lab} (Brier {brier_score_loss(te.y, p):.3f})")
ax.set_xlim(0, 0.7); ax.set_ylim(0, 0.3); ax.set_xlabel("Predicted probability (decile mean)")
ax.set_ylabel("Observed frequency"); ax.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.savefig(OUT + "calibration.pdf"); plt.close(fig)

