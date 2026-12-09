"""Check src/rplan_graph.py against the six official House-GAN++ JSON samples (same RPLAN ids)."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rplan_graph import to_graph, ROOM_IDS

HG = Path.home() / "Downloads/houseganpp-main/data/json"
PNG = ROOT / "data/rplan_raw/dataset/floorplan_dataset"


def json_graph(path):
    d = json.load(open(path))
    types = d["room_type"]
    ed_rm = d["ed_rm"]
    n = len(types)
    adj = set()
    for k in range(n):
        for l in range(k + 1, n):
            if any(k in e and l in e for e in ed_rm):
                adj.add((k, l))
    return types, adj


tot = agree = 0
for f in sorted(HG.glob("*.json")):
    jt, jadj = json_graph(f)
    g = to_graph(PNG / f"{f.stem}.png")
    mt = g["types"]
    # compare room multiset and room-room adjacency (as type pairs, since node order differs)
    jr = sorted(t for t in jt if t in ROOM_IDS)
    mr = sorted(t for t in mt if t in ROOM_IDS)
    def pairs(types, adj):
        return sorted(tuple(sorted((types[a], types[b]))) for a, b in adj
                      if types[a] in ROOM_IDS and types[b] in ROOM_IDS)
    madj = {(a, b) for a, s, b in g["triples"] if s > 0}
    jp, mp = pairs(jt, jadj), pairs(mt, madj)
    nd_j = sum(t == 17 for t in jt); nd_m = sum(t == 17 for t in mt)
    print(f"{f.stem}: rooms json={jr} mine={mr} match={jr == mr} | interior doors json={nd_j} mine={nd_m}"
          f" | room-room adj json={len(jp)} mine={len(mp)} same={jp == mp}")
    tot += 1; agree += (jr == mr and jp == mp)
print(f"{agree}/{tot} plans identical in room types and room-room adjacency")
