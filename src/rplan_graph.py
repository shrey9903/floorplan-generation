"""Convert one raw RPLAN floorplan PNG into a House-GAN++ input graph.

RPLAN PNG channels (from dataset/label.xlsx):
  0 boundary (127 exterior wall, 255 front door), 1 room/structure category (0-17),
  2 room instance id (0 = not a room), 3 interior mask (255 inside).

Output graph (same conventions as House-GAN++'s FloorplanGraphDataset.build_graph):
  types   : list of House-GAN++ room ids (1 living, 2 kitchen, 3 bedroom, 4 bathroom, 5 balcony,
            6 entrance, 7 dining, 8 study, 10 storage, 15 front door, 17 interior door)
  triples : every node pair (k, +1/-1, l), k < l; +1 if the two regions touch (share a wall)
  masks   : (N, 64, 64) float32 ground-truth masks in {0, 1} after centring the plan in a square
"""
import numpy as np
import cv2
from PIL import Image

# RPLAN category -> House-GAN++ id
RPLAN_TO_HG = {0: 1, 1: 3, 2: 2, 3: 4, 4: 7, 5: 3, 6: 8, 7: 3, 8: 3, 9: 5, 10: 6, 11: 10, 12: 10,
               15: 15, 17: 17}
ROOM_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 10)
DOOR_IDS = (15, 17)
NAMES = {1: "living", 2: "kitchen", 3: "bedroom", 4: "bathroom", 5: "balcony", 6: "entrance",
         7: "dining", 8: "study", 10: "storage", 15: "front door", 17: "interior door"}

# touching test: a wall in RPLAN is ~3 px thick at 256 px; dilate by this radius before testing
TOUCH_RADIUS = 4


def _components(binary, min_px):
    n, lab = cv2.connectedComponents(binary.astype(np.uint8), connectivity=4)
    return [lab == i for i in range(1, n) if (lab == i).sum() >= min_px]


def extract_regions(png_path):
    im = np.array(Image.open(png_path))
    cat, inst, inside = im[..., 1], im[..., 2], im[..., 3] > 0
    regions = []  # (hg_type, bool mask 256x256)
    for k in np.unique(inst):
        if k == 0:
            continue
        m = inst == k
        vals, counts = np.unique(cat[m], return_counts=True)
        c = int(vals[np.argmax(counts)])
        if c not in RPLAN_TO_HG or RPLAN_TO_HG[c] in DOOR_IDS:
            return None  # unexpected label: drop the plan
        regions.append((RPLAN_TO_HG[c], m))
    room_masks = [m for _, m in regions]
    for c in (17, 15):
        for m in _components(cat == c, min_px=4):
            parts = [m]
            # two doors drawn side by side form one component: split it along its long axis
            if c == 17 and sum(touching(m, r) for r in room_masks) >= 3:
                ys, xs = np.where(m)
                axis, coord = (xs, 1) if np.ptp(xs) >= np.ptp(ys) else (ys, 0)
                cut = np.median(axis)
                a = m.copy(); b = m.copy()
                idx = np.indices(m.shape)[coord]
                a[idx > cut] = False; b[idx <= cut] = False
                ra, rb = door_rooms(a, room_masks), door_rooms(b, room_masks)
                # keep the split only if the halves join two different pairs of rooms
                if len(ra) == 2 and len(rb) == 2 and set(ra) != set(rb):
                    parts = [a, b]
            for p in parts:
                regions.append((RPLAN_TO_HG[c], p))
    return regions, inside


def door_rooms(door_mask, room_masks, radius=TOUCH_RADIUS):
    """The (at most two) rooms an interior door connects: the two with most contact."""
    k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    d = cv2.dilate(door_mask.astype(np.uint8), k).astype(bool)
    contact = [(int((d & r).sum()), i) for i, r in enumerate(room_masks)]
    contact = sorted([c for c in contact if c[0] > 0], reverse=True)[:2]
    return [i for _, i in contact]


def touching(mask_a, mask_b, radius=TOUCH_RADIUS):
    k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return bool((cv2.dilate(mask_a.astype(np.uint8), k) & mask_b.astype(np.uint8)).any())


def to_graph(png_path, out_size=64):
    res = extract_regions(png_path)
    if res is None:
        return None
    regions, inside = res
    rooms = [r for r in regions if r[0] in ROOM_IDS]
    doors = [r for r in regions if r[0] in DOOR_IDS]
    if len(rooms) < 2 or sum(t == 15 for t, _ in doors) != 1:
        return None
    regions = rooms + doors            # rooms first, then doors (House-GAN++ order)
    types = [t for t, _ in regions]
    n = len(regions)
    # House-GAN++ semantics (checked against its released JSON): a room-room edge is +1 when an
    # interior door connects the two rooms; a room-door edge is +1 when the door touches the room.
    touch = np.zeros((n, n), bool)
    for k in range(n):
        for l in range(k + 1, n):
            if not (types[k] in DOOR_IDS and types[l] in DOOR_IDS):
                touch[k, l] = touch[l, k] = touching(regions[k][1], regions[l][1])
    nr = len(rooms)
    room_masks = [m for _, m in rooms]
    connected = set()
    for d in range(nr, n):
        if types[d] == 17:
            rs = door_rooms(regions[d][1], room_masks)
            if len(rs) == 2:
                connected.add(tuple(sorted(rs)))
    triples = []
    for k in range(n):
        for l in range(k + 1, n):
            if k < nr and l < nr:
                adj = (k, l) in connected
            else:
                adj = bool(touch[k, l])
            triples.append([k, 1 if adj else -1, l])

    # centre the plan in a square box, then resize every region to out_size
    ys, xs = np.where(inside | np.any([m for _, m in regions], 0))
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = max(y1 - y0, x1 - x0)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    pad = int(side * 0.1)
    side += 2 * pad
    top, left = int(round(cy - side / 2)), int(round(cx - side / 2))
    masks = np.zeros((n, out_size, out_size), np.float32)
    for i, (_, m) in enumerate(regions):
        canvas = np.zeros((side, side), np.uint8)
        sy0, sx0 = max(top, 0), max(left, 0)
        sy1, sx1 = min(top + side, 256), min(left + side, 256)
        canvas[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = m[sy0:sy1, sx0:sx1]
        r = cv2.resize(canvas * 255, (out_size, out_size), interpolation=cv2.INTER_AREA)
        masks[i] = (r > 127).astype(np.float32)
        if masks[i].sum() == 0:            # tiny door: keep at least its centre pixel
            yy, xx = np.unravel_index(np.argmax(r), r.shape)
            masks[i, yy, xx] = 1.0
    return {"types": types, "triples": np.array(triples, np.int64), "masks": masks}
