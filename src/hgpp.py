"""Pretrained House-GAN++ generator and its inference procedure, written so that gradients can
flow back to the noise vectors.

The procedure reproduces test.py of the official code (Nauata et al., CVPR 2021):
  pass 0  : every room mask is unknown (-1), fresh noise z_0
  pass k  : (k = 1..10) the masks of all nodes whose type is among the first k distinct types
            (sorted by type id) are given back to the generator from the previous pass, together
            with a 0/1 "fixed" channel; every pass draws fresh noise z_k.
The output of pass 10 is the layout: real-valued maps at 64 x 64, > 0 is "inside". (The official
decoder requests act="tanh", but conv_block ignores it, so outputs are unbounded, roughly [-1.5, 1.5].)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/houseganpp"))
from models import Generator  # noqa: E402  (official architecture, unchanged)

CKPT = ROOT / "third_party/houseganpp/pretrained.pth"
N_REFINE = 10
Z_DIM = 128


def load_generator(device="cpu"):
    g = Generator()
    g.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=True)
    g.eval().to(device)
    for p in g.parameters():
        p.requires_grad_(False)
    return g


class GraphInput:
    """Tensors for one graph (House-GAN++ one-hot uses type-1 over 18 slots)."""

    def __init__(self, graph, device="cpu"):
        types = np.array(graph["types"])
        self.types = types
        self.n = len(types)
        nds = np.zeros((self.n, 18), np.float32)
        nds[np.arange(self.n), types - 1] = 1.0
        self.nds = torch.from_numpy(nds).to(device)
        self.eds = torch.from_numpy(np.asarray(graph["triples"])).long().to(device)
        distinct = sorted(set(types.tolist()))
        # fixed-node indicator for each refinement pass (same schedule as test.py)
        self.fixed = []
        for k in range(N_REFINE):
            sel = set(distinct[:k + 1])
            self.fixed.append(torch.tensor([t in sel for t in types], dtype=torch.float32,
                                           device=device).view(-1, 1, 1))
        self.device = device

    def sample_z(self, gen):
        """All noise for one layout: (N_REFINE + 1, n, 128)."""
        return torch.randn(N_REFINE + 1, self.n, Z_DIM, generator=gen).to(self.device)


def run_prefix(model, gi, z):
    """Masks after pass N_REFINE - 1 (the input of the final pass)."""
    unknown = -torch.ones(gi.n, 1, 64, 64, device=gi.device)
    masks = model(z[0], torch.cat([unknown, torch.zeros_like(unknown)], 1), gi.nds, gi.eds)
    for k in range(N_REFINE - 1):
        masks = _pass(model, gi, masks, z[k + 1], k)
    return masks


def run_last(model, gi, prev_masks, z_last):
    return _pass(model, gi, prev_masks, z_last, N_REFINE - 1)


def _pass(model, gi, masks, z, k):
    f = gi.fixed[k].view(-1, 1, 1, 1)
    given = masks.unsqueeze(1) * f + (-1.0) * (1 - f)
    return model(z, torch.cat([given, f.expand_as(given)], 1), gi.nds, gi.eds)


def run(model, gi, z, refine=True):
    """Differentiable House-GAN++ inference. z: (N_REFINE + 1, n, 128). Returns (n, 64, 64)."""
    unknown = -torch.ones(gi.n, 1, 64, 64, device=gi.device)
    m_in = torch.cat([unknown, torch.zeros_like(unknown)], 1)
    masks = model(z[0], m_in, gi.nds, gi.eds)
    if not refine:
        return masks
    for k in range(N_REFINE):
        f = gi.fixed[k].view(-1, 1, 1, 1)
        given = masks.unsqueeze(1) * f + (-1.0) * (1 - f)       # unfixed masks are set to -1
        m_in = torch.cat([given, f.expand_as(given)], 1)
        masks = model(z[k + 1], m_in, gi.nds, gi.eds)
    return masks
