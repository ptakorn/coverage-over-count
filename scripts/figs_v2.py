"""Figures for the 18-page version. Output: latex/figures/*.pdf (+ .png previews in /tmp/figprev)."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
R = "./results/"; O = "./latex/figures/"; P = "/tmp/figprev/"
os.makedirs(O, exist_ok=True); os.makedirs(P, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREY, GREEN, PURPLE = "#2C6FD1", "#E06A2C", "#7a7a7a", "#2E9E5B", "#8E5BC9"
REPC = {"tfidf_svc": GREY, "svd_ridge": "#b0b0b0", "xlmr_ridge": ORANGE, "me5_ridge": BLUE, "wcb_ridge": GREEN}
REPN = {"tfidf_svc": "TF-IDF + SVM", "svd_ridge": "TF-IDF-SVD + ridge", "xlmr_ridge": "XLM-R + ridge", "me5_ridge": "mE5 + ridge", "wcb_ridge": "WangchanBERTa + ridge"}
DSN = {"clinc150": "CLINC150", "banking77": "Banking77", "massive_th": "MASSIVE Thai"}
def save(fig, name):
    fig.savefig(O + name + ".pdf", bbox_inches="tight"); fig.savefig(P + name + ".png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---- Figure: protocol diagram
fig, ax = plt.subplots(figsize=(6.0, 2.8)); ax.axis("off"); ax.set_xlim(0, 120); ax.set_ylim(0, 46)
def box(x, y, w, h, t, fc="#eef3fb", ec=BLUE, fs=6.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#444", lw=0.9))
box(0.5, 18, 15, 10, "Training set\n(all classes)")
box(20, 31, 19, 11, "Draw minority\nclasses ($\\lfloor C/3 \\rfloor$)")
box(20, 3, 19, 11, "Majority\nclasses keep\nall data", fc="#f2f2f2", ec=GREY)
box(44, 31, 21, 11, "Cluster each\nminority class\n($k$-means, $K$ = 8)")
box(70, 36, 16, 7, "$k$ = 1"); box(70, 27, 16, 7, "$k$ = 2, 4, 8"); box(70, 18, 16, 7, "random")
box(92, 18, 27, 25, "keep $n$ = 8 or 16\nexamples per\nminority class", fc="#fff4ec", ec=ORANGE)
box(44, 3, 75, 11, "Train classifier on majority + selected minority examples;\nscore minority-class F1 on the full test set", fc="#eaf6ef", ec=GREEN)
arr(15.5, 25, 20, 36); arr(15.5, 21, 20, 9); arr(39, 36.5, 44, 36.5)
for y in (39.5, 30.5, 21.5): arr(65, 36.5, 70, y); arr(86, y, 92, 30.5)
arr(105, 18, 98, 14.3); arr(39, 8.5, 44, 8.5)
save(fig, "protocol")

# ---- Figure: F1 versus k (n = 16 and 8, TF-IDF clusters)
lv = pd.read_csv(R + "v2_levels.csv", header=[0, 1], index_col=[0, 1, 2])
fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.5), sharey=False)
for ax, ds in zip(axs, ["clinc150", "banking77", "massive_th"]):
    for rep in ["tfidf_svc", "xlmr_ridge", "me5_ridge", "wcb_ridge"]:
        if (ds, "tfidf", rep) not in lv.index: continue
        row = lv.loc[(ds, "tfidf", rep)]
        for n, ls in (("16", "-"), ("8", ":")):
            ys = [row[(n, k)] for k in ["1", "2", "4", "8"]]
            ax.plot(range(4), ys, ls, color=REPC[rep], marker="o", ms=3, lw=1.4, label=REPN[rep] if n == "16" else None)
            ax.plot([3.25], [row[(n, "random")]], marker="D", ms=3.5, color=REPC[rep], mfc="white")
    ax.set_xticks(range(4)); ax.set_xticklabels(["1", "2", "4", "8"]); ax.set_xlabel("clusters covered (k)")
    ax.set_title(DSN[ds], fontsize=9); ax.grid(axis="y", color="#e5e5e5", lw=0.6)
axs[0].set_ylabel("minority-class F1")
h, l = axs[2].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.2))
plt.tight_layout(); save(fig, "f1_vs_k")

# ---- Figure: forest plot of coverage-vs-count with CIs
c = pd.read_csv(R + "v2_contrasts.csv"); cc = c[c.contrast == "cov_vs_count"].copy()
order_rep = ["tfidf_svc", "svd_ridge", "xlmr_ridge", "me5_ridge", "wcb_ridge"]
cc["o"] = cc.dataset.map({"clinc150": 0, "banking77": 1, "massive_th": 2}) * 100 + cc.basis.map({"tfidf": 0, "me5": 50}) + cc.rep.map({r: i for i, r in enumerate(order_rep)})
cc = cc.sort_values("o").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(5.4, 6.6)); y = 0; yt, yl = [], []; prev = None
for _, r in cc.iterrows():
    grp = (r.dataset, r.basis)
    if prev is not None and grp != prev: y += 0.8
    if grp != prev:
        ax.text(-0.075, y - 0.05, f"{DSN[r.dataset]}, {'TF-IDF' if r.basis == 'tfidf' else 'mE5'} clusters", fontsize=8.5, fontweight="bold", va="center", zorder=5, bbox=dict(fc="white", ec="none", pad=1.2))
        y += 1
    col = REPC[r.rep]
    ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=2); ax.plot(r["mean"], y, "o", color=col, ms=4)
    ax.text(0.205, y, f"{r['mean']:+.3f}", va="center", fontsize=8)
    yt.append(y); yl.append(REPN[r.rep]); y += 1; prev = grp
ax.axvline(0, color="#444", lw=0.8, zorder=1); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8); ax.invert_yaxis()
ax.set_xlim(-0.08, 0.23); ax.set_xlabel("F1(n = 8, k = 8) $-$ F1(n = 16, k = 1)\nmean and 95% bootstrap CI over 10 draws")
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
save(fig, "coverage_vs_count_ci")

# ---- Figure: gap by cluster basis (paired dots)
g = c[c.contrast == "gap"].pivot_table(index=["dataset", "rep"], columns="basis", values="mean").reset_index()
g["o"] = g.dataset.map({"clinc150": 0, "banking77": 1, "massive_th": 2}) * 10 + g.rep.map({r: i for i, r in enumerate(order_rep)})
g = g.sort_values("o").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(5.4, 4.2)); ys = []; y = 0; prev = None; labels = []
for _, r in g.iterrows():
    if prev is not None and r.dataset != prev: y += 0.7
    ax.plot([r.tfidf, r.me5], [y, y], color="#cccccc", lw=1.5, zorder=1)
    ax.scatter([r.tfidf], [y], color=GREY, s=22, zorder=2, label="TF-IDF clusters" if not ys else None)
    ax.scatter([r.me5], [y], color=BLUE, s=22, zorder=2, label="mE5 clusters" if not ys else None)
    ys.append(y); labels.append(f"{DSN[r.dataset]} | {REPN[r.rep]}"); y += 1; prev = r.dataset
ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 0.25)
ax.set_xlabel("concentration gap: F1(n = 16, k = 8) $-$ F1(n = 16, k = 1)"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
ax.grid(axis="x", color="#e5e5e5", lw=0.6); ax.tick_params(axis="y", length=0)
save(fig, "gap_by_basis")

# ---- Figure: dispersion vs gap across evidence sources
tok = pd.read_csv(R + "synthetic_grid_all.csv"); ph = pd.read_csv(R + "phrase_grid_both.csv"); se = pd.read_csv(R + "semi_all.csv")
real = pd.DataFrame([("CLINC150", 0.132, 0.209), ("Banking77", 0.105, 0.188), ("MASSIVE Thai", 0.074, 0.141), ("Wisesight", 0.013, -0.002)],
                    columns=["name", "ev", "gap"])
fig, ax = plt.subplots(figsize=(5.4, 3.9))
ax.scatter(tok.ev8_excess, tok.gap_k8_k1, s=10, color="#bdbdbd", label="token-level synthetic (120)")
ax.scatter(ph.ev8_excess, ph.gap_k8_k1, s=12, marker="^", color=PURPLE, alpha=0.7, label="phrase-level synthetic (80)")
ax.scatter(se.ev8_excess, se.gap_k8_k1, s=18, marker="s", color=ORANGE, alpha=0.85, label="semi-synthetic (26)")
ax.scatter(real.ev, real.gap, s=40, marker="*", color=BLUE, zorder=5, label="real corpora")
offs = {"CLINC150": (8, -12), "Banking77": (-10, 12), "MASSIVE Thai": (-70, -14), "Wisesight": (6, 4)}
for _, r in real.iterrows(): ax.annotate(r["name"], (r.ev, r.gap), xytext=offs[r["name"]], textcoords="offset points", fontsize=8, color=BLUE, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
ax.set_xlim(-0.01, 0.2)
ax.annotate("template email corpus\n(0.489, 0.457), off scale", xy=(0.2, 0.44), xytext=(0.12, 0.425), fontsize=7.5, color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))
ax.set_xlabel(r"dispersion index EV$_8^{\mathrm{excess}}$"); ax.set_ylabel("concentration gap (minority F1)")
ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3); ax.grid(color="#eeeeee", lw=0.6)
save(fig, "dispersion_vs_gap")
print("ok")
