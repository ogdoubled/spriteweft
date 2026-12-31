"""Opt-in subpixel dark ridge/valley centerline projection for melted AI outlines.

When an AI generator paints an outline in high-res and downscales/blurs it onto a
pixel grid, crisp 1px dark strokes often "melt" into washed-out gray/midtone seams
or uneven 2-3px blobs. This module detects continuous dark valleys in high-res OKLab
luma, thins them via directional non-maximum suppression, requires neighbor continuity,
and projects the DARKEST OBSERVED RGB in the matching source cell onto the native frame
(zero invented colors, alpha channel 100% preserved).
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
from weft.color_space import luma709


def project_dark_ridges(
    native_im: Image.Image,
    raw_im: Image.Image,
    offset=(0.0, 0.0),
    *,
    valley_depth: float = 28.0,
    max_ridge_luma: float = 82.0,
    min_neighbors: int = 2,
) -> tuple[Image.Image, dict]:
    """Reinforce continuous melted dark strokes strictly using observed dark RAW pixels."""
    nat = np.array(native_im.convert('RGBA'), dtype=np.uint8)
    raw = np.asarray(raw_im.convert('RGBA'), dtype=np.uint8)
    h, w = nat.shape[:2]
    H, W = raw.shape[:2]
    sx, sy = W / w, H / h
    dx, dy = float(offset[0]), float(offset[1])

    if min(sx, sy) < 2.5 or min(h, w) < 6:
        return Image.fromarray(nat), {'changed': 0, 'reason': 'pitch_too_small'}

    L = luma709(raw[..., :3]).astype(np.float32)
    op = raw[..., 3] == 255
    # Pad with low-pass border
    Lp = np.pad(L, ((2, 2), (2, 2)), mode='edge')
    opp = np.pad(op, ((2, 2), (2, 2)), mode='constant', constant_values=False)

    # Multi-radius (r = 1..max(2, round(pitch*0.45))) dark valley detector across 4 orientations
    r = max(2, min(8, int(round(0.45 * min(sx, sy)))))
    # Use r-clamped padding
    Lpr = np.pad(L, ((r, r), (r, r)), mode='edge')
    oppr = np.pad(op, ((r, r), (r, r)), mode='constant', constant_values=False)

    def valley_axis(oy: int, ox: int):
        a = Lpr[r + oy:r + oy + H, r + ox:r + ox + W]
        b = Lpr[r - oy:r - oy + H, r - ox:r - ox + W]
        ok = oppr[r + oy:r + oy + H, r + ox:r + ox + W] & oppr[r - oy:r - oy + H, r - ox:r - ox + W]
        dep = np.minimum(a - L, b - L)
        return np.where(ok, dep, 0.0)

    d_h = valley_axis(0, r)
    d_v = valley_axis(r, 0)
    d_d1 = valley_axis(r, r)
    d_d2 = valley_axis(r, -r)
    best_dep = np.maximum(np.maximum(d_h, d_v), np.maximum(d_d1, d_d2))
    ridge = op & (L <= max_ridge_luma) & (best_dep >= valley_depth)

    # Non-maximum suppression along dominant axis keeps 1-pixel-thin valley centerlines
    nms = np.zeros_like(ridge)
    dom_h = (d_h >= d_v) & (d_h >= d_d1) & (d_h >= d_d2)
    dom_v = (d_v > d_h) & (d_v >= d_d1) & (d_v >= d_d2)
    dom_1 = (d_d1 > d_h) & (d_d1 > d_v) & (d_d1 >= d_d2)
    dom_2 = ~(dom_h | dom_v | dom_1)

    nms |= ridge & dom_h & (L <= Lp[2:-2, 1:-3]) & (L <= Lp[2:-2, 3:-1])
    nms |= ridge & dom_v & (L <= Lp[1:-3, 2:-2]) & (L <= Lp[3:-1, 2:-2])
    nms |= ridge & dom_1 & (L <= Lp[1:-3, 1:-3]) & (L <= Lp[3:-1, 3:-1])
    nms |= ridge & dom_2 & (L <= Lp[1:-3, 3:-1]) & (L <= Lp[3:-1, 1:-3])

    # Project active ridge cells onto native grid (using core sample count)
    ys_r, xs_r = np.nonzero(nms)
    if not len(ys_r):
        return Image.fromarray(nat), {'changed': 0, 'ridge_raw_px': 0}

    cu = np.clip(np.floor((xs_r.astype(np.float32) + 0.5 - dx) / sx).astype(int), 0, w - 1)
    cv = np.clip(np.floor((ys_r.astype(np.float32) + 0.5 - dy) / sy).astype(int), 0, h - 1)
    hits = np.zeros((h, w), dtype=np.int32)
    np.add.at(hits, (cv, cu), 1)

    min_hits = max(1, int(round(min(sx, sy) * 0.45)))
    cand = (nat[..., 3] == 255) & (hits >= min_hits)
    # Continuity gate: ridge cell must connect to >= min_neighbors other dark/ridge native cells
    nat_L = luma709(nat[..., :3]).astype(np.float32)
    dark_nat = (nat[..., 3] == 255) & ((nat_L <= max_ridge_luma + 16.0) | cand)
    dp = np.pad(dark_nat.astype(np.int32), ((1, 1), (1, 1)), mode='constant', constant_values=0)
    nbr_cnt = sum(dp[1 + oy:1 + oy + h, 1 + ox:1 + ox + w] for oy in (-1, 0, 1) for ox in (-1, 0, 1) if (oy, ox) != (0, 0))
    cand &= nbr_cnt >= min_neighbors

    # Only reinforce cells that are currently noticeably brighter than the valley peak (melted strokes!)
    cy_i, cx_i = np.nonzero(cand)
    changed = 0
    for v, u in zip(cy_i.tolist(), cx_i.tolist()):
        y0 = max(0, math.floor(v * sy + dy))
        y1 = min(H, max(y0 + 1, math.ceil((v + 1) * sy + dy)))
        x0 = max(0, math.floor(u * sx + dx))
        x1 = min(W, max(x0 + 1, math.ceil((u + 1) * sx + dx)))
        sub_mask = nms[y0:y1, x0:x1]
        if not sub_mask.any():
            continue
        sub_L = L[y0:y1, x0:x1]
        sub_rgb = raw[y0:y1, x0:x1, :3]
        vals_L = sub_L[sub_mask]
        vals_rgb = sub_rgb[sub_mask]
        # Observed darkest pixel on the verified ridge centerline
        pick = int(vals_L.argmin())
        target_L = float(vals_L[pick])
        if nat_L[v, u] - target_L >= 18.0:
            nat[v, u, :3] = vals_rgb[pick]
            changed += 1

    return Image.fromarray(nat), {
        'changed': changed,
        'ridge_raw_px': int(len(ys_r)),
        'candidate_cells': int(len(cy_i)),
        'alpha_unchanged': True,
    }
