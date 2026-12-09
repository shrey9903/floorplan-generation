"""Aggregate results/<split><tag>.csv into tables (CSV + LaTeX) and a JSON summary.

Per method and test group:
  * each metric averaged over plans for each seed, then mean +/- std over the 3 seeds;
  * paired difference to the baseline (hg): plan-level mean over seeds, 95 % bootstrap CI over plans
    (10,000 resamples, seed 0);
  * diversity: per plan, mean of pairwise (1 - per-room IoU) between the 3 seeds' layouts.
Usage: python scripts/analyze.py --split test [--tag ""]
"""
import argparse, itertools, json, pickle, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metrics import pair_diversity

ORDER = ["hg_single", "hg", "hg_geo", "bok", "zs", "zs_ovl", "zs_geo"]
LABEL = {"hg_single": "HG++ single pass", "hg": "HG++ (baseline)", "hg_geo": "HG++ + geometric fix",
         "bok": "Best-of-K (K=24)", "zs": "Noise search", "zs_ovl": "Noise search, overlap only",
         "zs_geo": "Noise search + geometric fix"}
METRICS = [("has_overlap", "Overlap rate", 100), ("overlap_frac", "Overlap area", 100),
           ("adj_sat", "Adj. sat.", 100), ("door_sat", "Door sat.", 100),
           ("missing", "Missing rooms", 1), ("all_ok", "All satisfied", 100),
           ("rectangularity", "Rectang.", 100), ("time_s", "Time (s)", 1)]


def boot_ci(x, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def diversity(split, tag, df, graphs):
    out = {}
    mdir = ROOT / "results" / f"masks{tag}"
    for meth, d in df.groupby("method"):
        vals = []
        for pid, dp in d.groupby("plan"):
            seeds = sorted(dp.seed.unique())
            hs = []
            for s in seeds:
                f = mdir / f"{pid}_{s}_{meth}.npz"
                if f.exists():
                    hs.append(np.load(f)["hard"])
            if len(hs) >= 2:
                vals.append((pid, np.mean([pair_diversity(a, b, graphs[pid]) for a, b in
                                           itertools.combinations(hs, 2)])))
        if vals:
            out[meth] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    df = pd.read_csv(ROOT / "results" / f"{a.split}{a.tag}.csv")
    df["has_overlap"] = df.has_overlap.astype(str) == "True"
    df["all_ok"] = df.all_ok.astype(str) == "True"
    splits = json.load(open(ROOT / "data/splits.json"))
    eight = set(splits["test_8rooms"])
    df["group"] = np.where(df.plan.isin(eight), "8 rooms (held-out size)", "5-7 rooms")
    graphs = pickle.load(open(ROOT / "data/graphs.pkl", "rb"))
    div = diversity(a.split, a.tag, df, graphs)

    summary, rows = {}, []
    for group, dg in list(df.groupby("group")) + [("all", df)]:
        base = dg[dg.method == "hg"].groupby("plan")
        for meth in [m for m in ORDER if m in dg.method.unique()]:
            d = dg[dg.method == meth]
            rec = {"group": group, "method": LABEL[meth], "n_plans": d.plan.nunique(),
                   "n_layouts": len(d)}
            for col, name, sc in METRICS:
                # wall-clock time is skewed by machine load: report the per-seed median
                agg = "median" if col == "time_s" else "mean"
                per_seed = d.groupby("seed")[col].agg(agg) * sc
                rec[name] = f"{per_seed.mean():.1f} ± {per_seed.std(ddof=1):.1f}" if len(per_seed) > 1 \
                    else f"{per_seed.mean():.1f}"
                rec[name + "_mean"] = float(per_seed.mean())
                if meth != "hg" and col != "time_s":
                    a_ = d.groupby("plan")[col].mean() * sc
                    b_ = base[col].mean() * sc
                    common = a_.index.intersection(b_.index)
                    diff = (a_[common] - b_[common]).to_numpy(float)
                    lo, hi = boot_ci(diff)
                    rec[name + "_diff"] = f"{diff.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
            # the central control: gradient search vs. compute-matched best-of-K, paired by plan
            if meth in ("zs", "zs_geo") and "bok" in dg.method.unique():
                bk = dg[dg.method == "bok"].groupby("plan")
                for col, name, sc in METRICS:
                    if col == "time_s":
                        continue
                    a_ = d.groupby("plan")[col].mean() * sc
                    b_ = bk[col].mean() * sc
                    common = a_.index.intersection(b_.index)
                    diff = (a_[common] - b_[common]).to_numpy(float)
                    lo, hi = boot_ci(diff)
                    rec[name + "_vs_bok"] = f"{diff.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
            if meth in div:
                dv = pd.Series(dict(div[meth])) * 100
                dv = dv[dv.index.isin(dg.plan.unique())]
                rec["Diversity"] = f"{dv.mean():.1f}"
                rec["Diversity_mean"] = float(dv.mean())
                for ref, key in (("hg", "Diversity_diff"), ("bok", "Diversity_vs_bok")):
                    if meth != ref and ref in div and (ref == "hg" or meth in ("zs", "zs_geo")):
                        rv = pd.Series(dict(div[ref])) * 100
                        common = dv.index.intersection(rv.index)
                        diff = (dv[common] - rv[common]).to_numpy(float)
                        lo, hi = boot_ci(diff)
                        rec[key] = f"{diff.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
            rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / f"summary_{a.split}{a.tag}.csv", index=False)
    show = ["group", "method", "n_layouts"] + [m[1] for m in METRICS] + ["Diversity"]
    print(out[[c for c in show if c in out]].to_string(index=False))
    print()
    dcols = ["group", "method"] + [m[1] + "_diff" for m in METRICS if m[0] != "time_s"] + ["Diversity_diff"]
    print(out[[c for c in dcols if c in out]].dropna(how="all", subset=[c for c in dcols[2:] if c in out]).to_string(index=False))
    print()
    bcols = ["group", "method"] + [m[1] + "_vs_bok" for m in METRICS if m[0] != "time_s"] + ["Diversity_vs_bok"]
    bcols = [c for c in bcols if c in out]
    if len(bcols) > 2:
        print("Noise search minus best-of-K (paired by plan, 95% bootstrap CI):")
        print(out[bcols].dropna(subset=bcols[2:3]).to_string(index=False))


if __name__ == "__main__":
    main()
