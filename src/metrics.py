"""Constraint, validity and diversity metrics for generated layouts.

All metrics take hard masks: bool array (n, 64, 64), mask > 0 of the generator output, plus the
input graph. Only room nodes (not doors) count for overlap; doors are checked for attachment.

Definitions (also given in the report):
  overlap_frac   pixels covered by >= 2 rooms / pixels covered by >= 1 room
  has_overlap    overlap_frac > OVERLAP_TOL (1 %)
  adj_sat        fraction of requested room-room connections (+1 edges: rooms joined by a door)
                 whose masks touch (within 1 px at 64 x 64)
  door_sat       fraction of requested door-room edges whose masks touch
  missing        rooms whose mask has fewer than MIN_ROOM_PX pixels
  all_ok         no overlap above tolerance, every connection satisfied, no missing room
  rectangularity mean over rooms of area / bounding-box area (realism proxy: RPLAN rooms ~0.95)
  diversity      for two layouts of the same graph: 1 - mean per-room IoU
"""
import numpy as np
import cv2

ROOM_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 10)
DOOR_IDS = (15, 17)
OVERLAP_TOL = 0.01
MIN_ROOM_PX = 4
_K3 = np.ones((3, 3), np.uint8)


def _dil(m):
    return cv2.dilate(m.astype(np.uint8), _K3).astype(bool)


def layout_metrics(hard, graph):
    types = np.asarray(graph["types"])
    rooms = [i for i, t in enumerate(types) if t in ROOM_IDS]
    R = hard[rooms].astype(np.int32)
    cover = R.sum(0)
    union = (cover >= 1).sum()
    overlap_frac = float((cover >= 2).sum() / max(union, 1))

    dil = {i: _dil(hard[i]) for i in range(len(types))}
    rr, dr = [], []
    for k, s, l in np.asarray(graph["triples"]):
        if s <= 0:
            continue
        ok = bool((dil[k] & hard[l]).any())
        if types[k] in ROOM_IDS and types[l] in ROOM_IDS:
            rr.append(ok)
        else:
            dr.append(ok)
    areas = hard[rooms].reshape(len(rooms), -1).sum(1)
    missing = int((areas < MIN_ROOM_PX).sum())

    rect = []
    for i in rooms:
        ys, xs = np.where(hard[i])
        if len(ys) >= MIN_ROOM_PX:
            rect.append(len(ys) / ((np.ptp(ys) + 1) * (np.ptp(xs) + 1)))
    adj_sat = float(np.mean(rr)) if rr else 1.0
    door_sat = float(np.mean(dr)) if dr else 1.0
    return {
        "overlap_frac": overlap_frac,
        "has_overlap": overlap_frac > OVERLAP_TOL,
        "adj_sat": adj_sat,
        "adj_all": all(rr),
        "door_sat": door_sat,
        "missing": missing,
        "all_ok": (overlap_frac <= OVERLAP_TOL) and all(rr) and missing == 0,
        "rectangularity": float(np.mean(rect)) if rect else 0.0,
        "n_rooms": len(rooms),
        "n_req_rr": len(rr),
    }


def pair_diversity(hard_a, hard_b, graph):
    types = np.asarray(graph["types"])
    ious = []
    for i, t in enumerate(types):
        if t not in ROOM_IDS:
            continue
        a, b = hard_a[i], hard_b[i]
        u = (a | b).sum()
        ious.append((a & b).sum() / u if u else 1.0)
    return 1.0 - float(np.mean(ious))
