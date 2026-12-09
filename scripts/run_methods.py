"""Run one or more methods on a split, for given seeds. Resumable: rows already in the CSV are skipped.

Methods
  hg_single   House-GAN++ first pass only (no refinement)                 [reference]
  hg          House-GAN++ full pipeline (pass + 10 refinement passes)   [BASELINE]
  hg_geo      baseline layout + geometric_fix (argmax pixel ownership)   [non-neural control]
  bok         best-of-K resampling by constraint loss, K = --k           [neural control, no grads]
  zs          noise search, full constraint loss, --steps Adam steps     [MAIN METHOD]
  zs_ovl      noise search, overlap + vanish terms only                  [ablation]
  zs_geo      zs layout + geometric_fix                                   [combination]
Every method of a (plan, seed) pair starts from the same noise z0 = f(plan id, seed); bok uses z0
as its first candidate, so bok and zs can never be worse than hg on the loss.

Example:  python scripts/run_methods.py --split dev --limit 30 --methods hg,zs --seeds 0
"""
import argparse, csv, json, pickle, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import hgpp
from metrics import layout_metrics
from corrections import geometric_fix_graph, best_of_k, z_search

FIELDS = ["split", "plan", "seed", "method", "time_s", "loss", "overlap_frac", "has_overlap",
          "adj_sat", "adj_all", "door_sat", "missing", "all_ok", "rectangularity", "n_rooms",
          "n_req_rr"]


def z_for(gi, pid, seed, k=0):
    gen = torch.Generator().manual_seed(int(pid) * 1000 + seed * 100 + k)
    return gi.sample_z(gen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--methods", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=24)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--tag", default="")
    ap.add_argument("--loss", default="{}", help="JSON dict of ConstraintLoss weights")
    ap.add_argument("--save-masks", action="store_true")
    a = ap.parse_args()

    graphs = pickle.load(open(ROOT / "data/graphs.pkl", "rb"))
    splits = json.load(open(ROOT / "data/splits.json"))
    if a.split == "test":
        # 75 per group: the size one M2 can run with 3 seeds in ~10 h (see results/RUNS.md)
        pids = splits["test_8rooms"][:75] + splits["test_other"][:75]
    else:
        pids = splits[a.split]
    pids = pids[a.offset:]
    if a.limit:
        pids = pids[:a.limit]
    methods = a.methods.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    loss_kw = json.loads(a.loss)

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / f"{a.split}{a.tag}.csv"
    done = set()
    if csv_path.exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                done.add((int(r["plan"]), int(r["seed"]), r["method"]))
    fh = open(csv_path, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if not done and csv_path.stat().st_size == 0:
        w.writeheader()
    mask_dir = out_dir / f"masks{a.tag}"
    mask_dir.mkdir(exist_ok=True)

    model = hgpp.load_generator(a.device)
    t_all = time.time()
    for i, pid in enumerate(pids):
        G = graphs[pid]
        gi = hgpp.GraphInput(G, a.device)
        for seed in seeds:
            todo = [m for m in methods if (pid, seed, m) not in done]
            if not todo:
                continue
            z0 = z_for(gi, pid, seed)
            cache = {}

            def get_hg():
                if "hg" not in cache:
                    t = time.time()
                    with torch.no_grad():
                        cache["hg"] = (hgpp.run(model, gi, z0).cpu().numpy(), time.time() - t)
                return cache["hg"]

            def get_zs():
                if "zs" not in cache:
                    t = time.time()
                    m, l, _ = z_search(model, gi, G, z0, steps=a.steps, lr=a.lr, loss_kw=loss_kw)
                    cache["zs"] = (m.cpu().numpy(), time.time() - t, l)
                return cache["zs"]

            for meth in todo:
                loss = ""
                if meth == "hg_single":
                    t = time.time()
                    with torch.no_grad():
                        soft = hgpp.run(model, gi, z0, refine=False).cpu().numpy()
                    dt, hard = time.time() - t, soft > 0
                elif meth == "hg":
                    soft, dt = get_hg(); hard = soft > 0
                elif meth == "hg_geo":
                    soft, dt = get_hg(); t = time.time()
                    hard = geometric_fix_graph(soft, G["types"]); dt += time.time() - t
                elif meth == "bok":
                    t = time.time()
                    zl = [z0] + [z_for(gi, pid, seed, k) for k in range(1, a.k)]
                    m, loss = best_of_k(model, gi, G, zl, loss_kw)
                    soft = m.cpu().numpy(); dt = time.time() - t; hard = soft > 0
                elif meth == "zs":
                    soft, dt, loss = get_zs(); hard = soft > 0
                elif meth == "zs_geo":
                    soft, dt, loss = get_zs(); t = time.time()
                    hard = geometric_fix_graph(soft, G["types"]); dt += time.time() - t
                elif meth == "zs_ovl":
                    t = time.time()
                    kw = dict(loss_kw, w_adj=0.0, w_door=0.0)
                    m, loss, _ = z_search(model, gi, G, z0, steps=a.steps, lr=a.lr, loss_kw=kw)
                    soft = m.cpu().numpy(); dt = time.time() - t; hard = soft > 0
                else:
                    raise ValueError(meth)
                row = {"split": a.split, "plan": pid, "seed": seed, "method": meth,
                       "time_s": round(dt, 3), "loss": loss if loss == "" else round(loss, 5)}
                row.update(layout_metrics(hard, G))
                w.writerow(row); fh.flush()
                if a.save_masks:
                    np.savez_compressed(mask_dir / f"{pid}_{seed}_{meth}.npz", hard=hard)
        el = time.time() - t_all
        print(f"[{i + 1}/{len(pids)}] plan {pid} done, elapsed {el / 60:.1f} min", flush=True)
    fh.close()


if __name__ == "__main__":
    main()
