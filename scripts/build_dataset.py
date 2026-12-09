"""Convert a random sample of RPLAN plans into graphs and make the dev / test splits.

Splits (fixed seed 0, disjoint plan ids):
  dev  : 120 plans, used to choose correction settings (step size, loss weights, iterations)
  test : 400 plans with 8 rooms ("held-out size": House-GAN++ trains with target_set=8 excluded)
         + 400 plans with other room counts ("in-distribution": may have been seen in training)
Output: data/graphs.pkl  {id: graph}, data/splits.json
"""
import json, pickle, random, sys, time
from multiprocessing import Pool
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rplan_graph import to_graph, ROOM_IDS

PNG = ROOT / "data/rplan_raw/dataset/floorplan_dataset"
N_CONVERT = 9000


def work(pid):
    try:
        g = to_graph(PNG / f"{pid}.png")
    except Exception:
        g = None
    return pid, g


def n_rooms(g):
    return sum(t in ROOM_IDS for t in g["types"])


if __name__ == "__main__":
    ids = sorted(int(p.stem) for p in PNG.glob("*.png"))
    rng = random.Random(0)
    rng.shuffle(ids)
    t0 = time.time()
    with Pool(8) as pool:
        out = pool.map(work, ids[:N_CONVERT], chunksize=50)
    graphs = {pid: g for pid, g in out if g is not None}
    print(f"converted {len(graphs)}/{N_CONVERT} usable plans in {time.time() - t0:.0f}s")
    sizes = Counter(n_rooms(g) for g in graphs.values())
    print("room counts:", dict(sorted(sizes.items())))

    order = [pid for pid in ids[:N_CONVERT] if pid in graphs]   # keep the shuffled order
    eight = [p for p in order if n_rooms(graphs[p]) == 8]
    other = [p for p in order if n_rooms(graphs[p]) != 8]
    test_8, test_other = eight[:400], other[:400]
    rest = eight[400:] + other[400:]
    rng.shuffle(rest)
    dev = rest[:120]
    splits = {"dev": dev, "test_8rooms": test_8, "test_other": test_other}
    assert not (set(dev) & set(test_8 + test_other))
    keep = set(dev) | set(test_8) | set(test_other)
    with open(ROOT / "data/graphs.pkl", "wb") as f:
        pickle.dump({p: graphs[p] for p in keep}, f)
    json.dump(splits, open(ROOT / "data/splits.json", "w"))
    print({k: len(v) for k, v in splits.items()})
