"""Figures for the report and slides, from results/<split>.csv and results/masks/.

fig_examples.png   ground truth and each method's layout for a reproducible plan selection
                   (the first 2 held-out-size and first 2 in-distribution test plans whose
                   baseline layout fails at least one check, plus 1 that passes; seed 0)
fig_metrics.png    overlap rate, adjacency satisfaction, all-satisfied per method (mean +/- s.d.
                   over 3 seeds), small multiples with a shared method axis
fig_tradeoff.png   all-satisfied rate vs diversity, one point per method, directly labelled
fig_overview.png   the 11-pass House-GAN++ inference chain and where each correction acts
fig_diagnosis.png  (a) failure modes of failing baseline layouts (results/failure_modes_<split>.csv);
                   (b) dev search-design check: which noise to search (results/RUNS.md, run 3)
"""
import argparse, json, pickle, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from metrics import ROOM_IDS
from analyze import LABEL

# reference categorical palette, slots 1-5 in fixed order (one per method, never cycled)
METHOD_COLOR = {"hg": "#2a78d6", "hg_geo": "#eb6834", "bok": "#1baf7a", "zs": "#eda100",
                "zs_ovl": "#e87ba4"}
SHOW = ["hg", "hg_geo", "bok", "zs", "zs_ovl"]
# House-GAN++'s own room colours (misc/utils.py ID_COLOR), so layouts look like the paper's
ID_COLOR = {1: '#EE4D4D', 2: '#C67C7B', 3: '#FFD274', 4: '#BEBEBE', 5: '#BFE3E8', 6: '#7BA779',
            7: '#E87A90', 8: '#FF8C69', 10: '#1F849B', 15: '#727171', 17: '#D3A2C7'}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e2dc"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "sans-serif"})


def render(hard, types, size=192):
    img = np.full((64, 64, 3), 255, np.uint8)
    order = [i for i, t in enumerate(types) if t in ROOM_IDS] + \
            [i for i, t in enumerate(types) if t not in ROOM_IDS]
    cover = np.zeros((64, 64), int)
    for i in order:
        c = tuple(int(ID_COLOR[types[i]][k:k + 2], 16) for k in (1, 3, 5))
        img[hard[i]] = c
        if types[i] in ROOM_IDS:
            cover += hard[i]
    img[cover >= 2] = (0, 0, 0)                     # overlap shown in black
    big = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    for i in order:                                 # thin outline per region
        m = cv2.resize(hard[i].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(big, cs, -1, (60, 60, 60), 1)
    return big


def fig_examples(df, graphs, splits, out):
    base = df[(df.method == "hg") & (df.seed == 0)].set_index("plan")
    fail8 = [p for p in splits["test_8rooms"][:100] if p in base.index and not base.loc[p, "all_ok"]][:2]
    failo = [p for p in splits["test_other"][:100] if p in base.index and not base.loc[p, "all_ok"]][:2]
    ok = [p for p in splits["test_other"][:100] if p in base.index and base.loc[p, "all_ok"]][:1]
    plans = fail8 + failo + ok
    cols = ["gt"] + [m for m in ["hg", "hg_geo", "bok", "zs"]]
    names = {"gt": "RPLAN ground truth", "hg": "HG++ baseline", "hg_geo": "+ geometric fix",
             "bok": "Best-of-K", "zs": "Noise search"}
    fig, axes = plt.subplots(len(plans), len(cols), figsize=(1.6 * len(cols), 1.6 * len(plans)))
    for r, pid in enumerate(plans):
        G = graphs[pid]
        for c, m in enumerate(cols):
            ax = axes[r, c]
            if m == "gt":
                hard = G["masks"] > 0
            else:
                hard = np.load(ROOT / "results/masks" / f"{pid}_0_{m}.npz")["hard"]
            ax.imshow(render(hard, G["types"]))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if m != "gt":
                row = df[(df.plan == pid) & (df.seed == 0) & (df.method == m)].iloc[0]
                ax.set_xlabel(f"ovl {100 * row.overlap_frac:.0f}%  adj {100 * row.adj_sat:.0f}%",
                              fontsize=7, color=MUTED)
            if r == 0:
                ax.set_title(names[m], fontsize=8, color=INK)
        n8 = "8 rooms" if pid in splits["test_8rooms"] else f"{sum(t in ROOM_IDS for t in G['types'])} rooms"
        axes[r, 0].set_ylabel(f"plan {pid}\n{n8}", fontsize=7, color=MUTED)
    from matplotlib.patches import Patch
    names_rt = {1: "living", 2: "kitchen", 3: "bedroom", 4: "bathroom", 5: "balcony",
                6: "entrance", 7: "dining", 8: "study", 10: "storage", 15: "front door",
                17: "interior door"}
    present = sorted({t for p in plans for t in graphs[p]["types"]})
    handles = [Patch(facecolor=ID_COLOR[t], edgecolor="#3c3c3c", label=names_rt[t]) for t in present]
    handles.append(Patch(facecolor="black", label="overlap"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7, handlelength=1.2,
               columnspacing=1.0,
               frameon=False)
    fig.tight_layout(rect=(0, 0.45 / fig.get_figheight(), 1, 1))   # 0.45 in for the key
    fig.savefig(out / "fig_examples.png", dpi=200)
    plt.close(fig)


def fig_metrics(df, out):
    panels = [("has_overlap", "Layouts with overlap (%)"), ("adj_sat", "Connections met (%)"),
              ("all_ok", "All satisfied (%)")]
    meths = [m for m in SHOW if m in df.method.unique()]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
    y = np.arange(len(meths))[::-1]
    for ax, (col, title) in zip(axes, panels):
        per = df[df.method.isin(meths)].groupby(["method", "seed"])[col].mean().mul(100).unstack()
        mu, sd = per.mean(1), per.std(1, ddof=1).fillna(0.0)   # ablation has one seed
        for yi, m in zip(y, meths):
            ax.barh(yi, mu[m], height=0.6, color=METHOD_COLOR[m], edgecolor="white", linewidth=2)
            ax.errorbar(mu[m], yi, xerr=sd[m], color=INK, lw=1, capsize=2)
            ax.text(mu[m] + sd[m] + 1.5, yi, f"{mu[m]:.0f}", va="center", fontsize=7, color=INK)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.set_xlim(0, 112); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_yticks(y); axes[0].set_yticklabels([LABEL[m] for m in meths])
    fig.tight_layout()
    fig.savefig(out / "fig_metrics.png", dpi=200)
    plt.close(fig)


def fig_tradeoff(summary, out):
    s = summary[summary.group == "all"].dropna(subset=["Diversity_mean"])
    inv = {v: k for k, v in LABEL.items()}
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for _, r in s.iterrows():
        m = inv[r.method]
        if m not in METHOD_COLOR:
            continue
        ax.scatter(r["All satisfied_mean"], r["Diversity_mean"], s=60, color=METHOD_COLOR[m],
                   edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(LABEL[m], (r["All satisfied_mean"], r["Diversity_mean"]), fontsize=7,
                    color=INK, xytext=(6, 3), textcoords="offset points")
    ax.set_xlabel("All constraints satisfied (%)")
    ax.set_ylabel("Diversity across seeds (1 - IoU, %)")
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "fig_tradeoff.png", dpi=200)
    plt.close(fig)


# dev search-design check, 8 dev plans (results/RUNS.md, run 3): mean constraint loss
DEV_LOSS = {"Baseline": 0.272, "Final pass only": 0.271, "All 11 passes": 0.090}


def fig_overview(out):
    """Schematic of the inference chain (eq. 2-3) and where each correction acts."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.2, 2.35))
    ax.set_xlim(0, 100); ax.set_ylim(0, 34); ax.axis("off")
    def box(x, y, w, h, txt, fc="#f3f2ee", ec=MUTED, fs=7, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal")
    def arr(x0, y0, x1, y1, c=MUTED, ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.9,
                    linestyle=ls, shrinkA=0, shrinkB=0))
    ax.text(0, 32.3, "Frozen House-GAN++ generator G, run as a chain of 11 passes",
            fontsize=7.5, color=INK, fontweight="bold")
    xs = [0, 14.5, 29, 49]
    labels = ["Pass 0\nall masks\nunknown", "Pass 1\nliving room\nfixed", "Pass 2\n+ kitchen\nfixed",
              "Pass 10\nall rooms\nfixed"]
    for i, (x, t) in enumerate(zip(xs, labels)):
        box(x, 17.5, 12, 10, t, fs=6.5)
        ax.text(x + 6, 12.2, f"noise $Z^{{({[0, 1, 2, 10][i]})}}$", ha="center", fontsize=7,
                color=METHOD_COLOR["zs"])
        arr(x + 6, 14.2, x + 6, 17.1, c=METHOD_COLOR["zs"])
    for a, b in [(0, 1), (1, 2)]:
        arr(xs[a] + 12.3, 22.5, xs[b] - 0.3, 22.5)
    ax.text(45.0, 22.5, "...", ha="center", va="center", fontsize=9, color=MUTED)
    arr(41.3, 22.5, 43.4, 22.5); arr(46.6, 22.5, 48.7, 22.5)
    box(64.5, 17.5, 9, 10, "layout\n$M^{(10)}>0$", fc="#ffffff")
    arr(61.3, 22.5, 64.2, 22.5)
    ax.text(30, 7.0, "each pass re-reads the previous masks", ha="center", fontsize=6.5,
            color=MUTED, style="italic")
    # gradient path of the noise search
    ax.annotate("", (6, 4.2), (69, 4.2), arrowprops=dict(arrowstyle="-|>",
                color=METHOD_COLOR["zs"], lw=1.1, linestyle=(0, (3, 2))))
    ax.text(38, 1.2, "noise search: gradient of the constraint loss $\\mathcal{L}$ back through all 11 passes",
            ha="center", fontsize=6.5, color=METHOD_COLOR["zs"])
    ax.plot([69, 69], [4.2, 17.1], color=METHOD_COLOR["zs"], lw=1.1, ls=(0, (3, 2)))
    rows = [("hg", "Baseline", "official inference with $Z_0$"),
            ("hg_geo", "Geometric fix", "contested pixels go to the\nroom with the largest output"),
            ("bok", "Best-of-K (K=24)", "redraw all $Z$ 24 times,\nkeep the lowest-loss layout"),
            ("zs", "Noise search", "Adam on all of $Z$ from $Z_0$,\n10 steps, keep best iterate")]
    for j, (m, name, d) in enumerate(rows):
        y = 26.5 - j * 7.6
        ax.add_patch(FancyBboxPatch((76, y), 1.6, 4.2, boxstyle="square,pad=0", fc=METHOD_COLOR[m], ec="none"))
        ax.text(79, y + 3.3, name, fontsize=7, color=INK, fontweight="bold", va="center")
        ax.text(79, y + 0.9, d, fontsize=6.2, color=MUTED, va="center", linespacing=1.1)
    fig.savefig(out / "fig_overview.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_diagnosis(fm, out):
    """(a) why failing baseline layouts fail; (b) which noise the search must act on."""
    r = fm.set_index("method").loc["hg"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    items = [("A requested connection is missing", r["connection_missed_%"]),
             ("A room vanishes", r["room_missing_%"]),
             ("Rooms overlap", r["overlap_%"])]
    y = np.arange(len(items))[::-1]
    for yi, (lab, v) in zip(y, items):
        ax.barh(yi, v, height=0.6, color=METHOD_COLOR["hg"], edgecolor="white")
        ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=7, color=INK)
    ax.set_yticks(y); ax.set_yticklabels([i[0] for i in items], fontsize=7)
    ax.tick_params(axis="x", labelsize=7); ax.set_xlim(0, 105); ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(f"(a) Why the {int(r['failing'])} failing baseline layouts fail (% of them)",
                 fontsize=7.5, color=INK, loc="left")
    ax = axes[1]
    names = list(DEV_LOSS); vals = list(DEV_LOSS.values())
    cols = ["#a8a7a0", "#a8a7a0", METHOD_COLOR["zs"]]
    ax.bar(names, vals, color=cols, width=0.6, edgecolor="white")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    ax.set_ylabel("constraint loss", fontsize=7); ax.set_ylim(0, 0.32)
    ax.tick_params(labelsize=7); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title("(b) Dev check, 8 plans: noise searched", fontsize=7.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out / "fig_diagnosis.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    df = pd.read_csv(ROOT / "results" / f"{a.split}.csv")
    for c in ("has_overlap", "all_ok", "adj_all"):
        df[c] = df[c].astype(str) == "True"
    graphs = pickle.load(open(ROOT / "data/graphs.pkl", "rb"))
    splits = json.load(open(ROOT / "data/splits.json"))
    out = ROOT / "figures"; out.mkdir(exist_ok=True)
    fig_metrics(df, out)
    summ = ROOT / "results" / f"summary_{a.split}.csv"
    if False and summ.exists():   # trade-off scatter dropped: diversity spread too small to chart honestly
        fig_tradeoff(pd.read_csv(summ), out)
    fig_overview(out)
    fm = ROOT / "results" / f"failure_modes_{a.split}.csv"
    if fm.exists():
        fig_diagnosis(pd.read_csv(fm), out)
    if a.split == "test":
        fig_examples(df, graphs, splits, out)
    print("figures written to", out)
