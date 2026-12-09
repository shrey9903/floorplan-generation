"""Our differentiable pipeline must equal the official test.py loop given the same noise."""
import sys, pickle, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
import torch, numpy as np
import hgpp

def fix_nodes(prev_mks, ind_fixed_nodes):   # verbatim from houseganpp misc/utils.py
    given_masks = torch.tensor(prev_mks)
    ind_not_fixed_nodes = torch.tensor([k for k in range(given_masks.shape[0]) if k not in ind_fixed_nodes])
    given_masks[ind_not_fixed_nodes.long()] = -1.0
    given_masks = given_masks.unsqueeze(1)
    inds_masks = torch.zeros_like(given_masks)
    inds_masks[ind_not_fixed_nodes.long()] = 0.0
    inds_masks[ind_fixed_nodes.long()] = 1.0
    return torch.cat([given_masks, inds_masks], 1)

g = pickle.load(open(ROOT / 'data/graphs.pkl', 'rb')); sp = json.load(open(ROOT / 'data/splits.json'))
m = hgpp.load_generator()
worst = 0
for pid in sp['dev'][:10]:
    gi = hgpp.GraphInput(g[pid]); z = gi.sample_z(torch.Generator().manual_seed(pid))
    with torch.no_grad():
        ours = hgpp.run(m, gi, z)
        rn = gi.types - 1; ts = sorted(set(rn)); sel = [ts[:k+1] for k in range(10)]
        masks = m(z[0], fix_nodes(torch.zeros(gi.n, 64, 64) - 1, torch.tensor([])), gi.nds, gi.eds)
        for k, t in enumerate(sel):
            fx = np.concatenate([np.where(rn == tt)[0] for tt in t])
            masks = m(z[k+1], fix_nodes(masks, torch.tensor(fx)), gi.nds, gi.eds)
    worst = max(worst, (ours - masks).abs().max().item())
print('max abs diff over 10 graphs:', worst); assert worst < 1e-5
