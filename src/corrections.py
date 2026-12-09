"""Correction methods applied to House-GAN++ layouts.

geometric_fix  non-neural post-processing: every pixel claimed by several rooms is given to the
               room with the largest generator output there (argmax ownership). Doors untouched.
best_of_k      neural resampling control: draw K noise sets, keep the layout with the lowest
               constraint loss. No gradients; same number of generator evaluations as z_search.
z_search       test-time optimisation of all noise vectors (11 passes x n rooms x 128) with Adam on
               a differentiable constraint loss, generator weights frozen. Keeps the best iterate.
"""
import numpy as np
import torch
import torch.nn.functional as F

import hgpp
from metrics import ROOM_IDS, DOOR_IDS


# ---------------------------------------------------------------- geometric (non-neural) control

def geometric_fix_graph(masks, types):
    m = np.asarray(masks)
    hard = m > 0
    rooms = [i for i, t in enumerate(types) if t in ROOM_IDS]
    R = m[rooms]
    owner = np.argmax(R, 0)
    covered = (R > 0).any(0)
    for j, i in enumerate(rooms):
        hard[i] = covered & (owner == j)
    return hard


# ---------------------------------------------------------------- differentiable constraint loss
SHARPNESS = 4.0
class ConstraintLoss:
    def __init__(self, graph, device, w_overlap=1.0, w_adj=1.0, w_door=0.5, w_vanish=1.0,
                 w_prior=1e-3, touch_target=0.5, min_area=12.0):
        types = np.asarray(graph["types"])
        self.rooms = torch.tensor([i for i, t in enumerate(types) if t in ROOM_IDS], device=device)
        rr, dr = [], []
        for k, s, l in np.asarray(graph["triples"]):
            if s > 0:
                (rr if (types[k] in ROOM_IDS and types[l] in ROOM_IDS) else dr).append((k, l))
        self.rr = torch.tensor(rr, device=device).view(-1, 2)
        self.dr = torch.tensor(dr, device=device).view(-1, 2)
        self.w = dict(overlap=w_overlap, adj=w_adj, door=w_door, vanish=w_vanish, prior=w_prior)
        self.touch_target = touch_target
        self.min_area = min_area

    def _touch(self, s, pairs):
        if len(pairs) == 0:
            return s.new_zeros(0)
        grown = F.max_pool2d(s.unsqueeze(1), 3, 1, 1).squeeze(1)      # 1-px dilation
        prod = grown[pairs[:, 0]] * s[pairs[:, 1]]
        return prod.flatten(1).max(1).values                            # in [0, 1]

    def __call__(self, masks, z=None):
        s = torch.sigmoid(SHARPNESS * masks)          # soft occupancy in (0, 1); 0.5 at the m > 0 cut
        S = s[self.rooms]
        tot = S.sum(0)
        pair_sum = (tot ** 2 - (S ** 2).sum(0)) / 2                     # sum_{i<j} s_i s_j per px
        overlap = pair_sum.sum() / tot.clamp(min=1e-6).sum().clamp(min=1.0)
        adj = F.relu(self.touch_target - self._touch(s, self.rr)).sum()
        door = F.relu(self.touch_target - self._touch(s, self.dr)).sum()
        vanish = F.relu(self.min_area - S.flatten(1).sum(1)).sum() / self.min_area
        parts = {"overlap": overlap, "adj": adj, "door": door, "vanish": vanish}
        loss = sum(self.w[k] * v for k, v in parts.items())
        if z is not None:
            parts["prior"] = (z ** 2).mean()
            loss = loss + self.w["prior"] * parts["prior"] * z.numel() / z.shape[-1]
        return loss, parts


# ---------------------------------------------------------------- neural corrections
@torch.no_grad()
def best_of_k(model, gi, graph, z_list, loss_kw=None):
    crit = ConstraintLoss(graph, gi.device, **(loss_kw or {}))
    best, best_l = None, float("inf")
    for z in z_list:
        m = hgpp.run(model, gi, z)
        l, _ = crit(m)                                                  # no prior: z are samples
        if l.item() < best_l:
            best, best_l = m, l.item()
    return best, best_l


def z_search(model, gi, graph, z0, steps=30, lr=0.05, loss_kw=None, passes="all"):
    """passes="all": optimise the noise of all 11 passes through the whole chain.
    passes="last": run passes 0..9 once with z0, then optimise only the final pass's noise
    (one generator pass per step, about 11x cheaper)."""
    crit = ConstraintLoss(graph, gi.device, **(loss_kw or {}))
    if passes == "last":
        with torch.no_grad():
            prev = hgpp.run_prefix(model, gi, z0)
        z = z0[-1:].clone().requires_grad_(True)
        forward = lambda zz: hgpp.run_last(model, gi, prev, zz[0])
    else:
        z = z0.clone().requires_grad_(True)
        forward = lambda zz: hgpp.run(model, gi, zz)
    opt = torch.optim.Adam([z], lr=lr)
    best, best_l, trace = None, float("inf"), []
    for t in range(steps + 1):
        m = forward(z)
        l, parts = crit(m, z)
        lc = (l - crit.w["prior"] * parts["prior"] * z.numel() / z.shape[-1]).item()
        trace.append(lc)
        if lc < best_l:                                  # select on constraint loss only
            best, best_l = m.detach(), lc
        if t == steps:
            break
        opt.zero_grad()
        l.backward()
        opt.step()
    return best, best_l, trace
