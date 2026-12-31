"""Explicit opt-in painterly-to-pixel-art abstraction (NOT grid recovery!).

For images flagged as `likely_painterly` (e.g. painted retro illustrations with no real
native grid), faithfully recovering a nonexistent grid fails. This module implements a
fast, deterministic OKLab superpixel + observed-medoid palette abstraction inspired by
Gerstner et al. (2012, 'Pixelated Image Abstraction').

Always labeled `mode: 'stylized-abstraction'` in report.json so it is never confused
with lossless or periodic pixel-grid recovery.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from weft.color_space import oklab
from weft.palette import indexed_rgb


def abstract_to_pixel_art(
    im: Image.Image,
    target_size,
    *,
    colors: int = 24,
    alpha_mode: str = 'preserve',
    iterations: int = 4,
) -> tuple[Image.Image, dict]:
    """Abstract a painterly/non-grid image onto an exact WxH pixel grid with N observed tones."""
    w, h = int(target_size[0]), int(target_size[1])
    if not (4 <= w <= 512 and 4 <= h <= 512):
        raise ValueError('Use --abstract-pixel-art entre 4x4 e 512x512.')
    if not (2 <= colors <= 256):
        raise ValueError('--abstract-colors deve ficar entre 2 e 256.')

    rgba_src = np.asarray(im.convert('RGBA'), dtype=np.uint8)
    # Work at an intermediate grid (2x target, bounded) so superpixel edges align cleanly before pooling
    work_w = min(rgba_src.shape[1], w * 2)
    work_h = min(rgba_src.shape[0], h * 2)
    work = np.asarray(Image.fromarray(rgba_src).resize((work_w, work_h), Image.Resampling.BOX), dtype=np.uint8)

    # Start from downsampled target grid (area average) in OKLab space, then refine via local k-means-like bilateral pull
    seed_rgba = np.asarray(Image.fromarray(rgba_src).resize((w, h), Image.Resampling.BOX), dtype=np.uint8)
    seed_lab = oklab(seed_rgba[..., :3], scale=100.0).astype(np.float32)
    work_lab = oklab(work[..., :3], scale=100.0).astype(np.float32)

    # Iterative local superpixel update: each work pixel votes for the closest of its 3x3 target cells in OKLab+space
    yy_w, xx_w = np.mgrid[:work_h, :work_w].astype(np.float32)
    gy = (yy_w + 0.5) * h / work_h - 0.5
    gx = (xx_w + 0.5) * w / work_w - 0.5
    base_y = np.clip(np.rint(gy).astype(np.int32), 0, h - 1)
    base_x = np.clip(np.rint(gx).astype(np.int32), 0, w - 1)
    spatial_w = 6.5

    cur_lab = seed_lab.copy()
    for _ in range(iterations):
        best_cost = np.full((work_h, work_w), np.inf, dtype=np.float32)
        assign_y = base_y.copy()
        assign_x = base_x.copy()
        for oy in (-1, 0, 1):
            ny = np.clip(base_y + oy, 0, h - 1)
            for ox in (-1, 0, 1):
                nx = np.clip(base_x + ox, 0, w - 1)
                dc = np.sum((work_lab - cur_lab[ny, nx]) ** 2, axis=-1)
                ds = (gy - ny) ** 2 + (gx - nx) ** 2
                cost = dc + (spatial_w ** 2) * ds
                take = cost < best_cost
                if take.any():
                    best_cost[take] = cost[take]
                    assign_y[take] = ny[take]
                    assign_x[take] = nx[take]
        # Update cell centers from assigned work pixels
        flat_id = (assign_y * w + assign_x).ravel()
        cnt = np.bincount(flat_id, minlength=w * h).astype(np.float32)
        for ch in range(3):
            s = np.bincount(flat_id, weights=work_lab[..., ch].ravel(), minlength=w * h).astype(np.float32)
            upd = np.divide(s, cnt, out=cur_lab[..., ch].ravel().copy(), where=cnt > 0)
            cur_lab[..., ch] = upd.reshape(h, w)

    # Map each superpixel back to the nearest OBSERVED RGB among its assigned source pixels (never invent gray slush)
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 3] = seed_rgba[..., 3]
    flat_id = (assign_y * w + assign_x).ravel()
    w_rgb = work[..., :3].reshape(-1, 3)
    w_lab = work_lab.reshape(-1, 3)
    # Vectorized per-cell nearest-to-centroid pick via sort on cell ID
    order = np.argsort(flat_id, kind='stable')
    sorted_id = flat_id[order]
    sorted_dist = np.sum((w_lab[order] - cur_lab.reshape(-1, 3)[sorted_id]) ** 2, axis=-1)
    # Find min-dist pixel per cell (fall back to seed_rgba if empty)
    out_rgb_flat = seed_rgba[..., :3].reshape(-1, 3).copy()
    if len(sorted_id):
        splits = np.flatnonzero(np.diff(sorted_id)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [len(sorted_id)]))
        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            cid = int(sorted_id[s_i])
            best_pos = s_i + int(sorted_dist[s_i:e_i].argmin())
            out_rgb_flat[cid] = w_rgb[order[best_pos]]
    out[..., :3] = out_rgb_flat.reshape(h, w, 3)

    # Quantize to N observed colors using SpriteWeft's existing `indexed_rgb`
    op = out[..., 3] > 0
    if op.any():
        pal, idx = indexed_rgb(out[op, :3], colors)
        out[op, :3] = pal[idx]

    if alpha_mode in ('area', 'center'):
        keep = out[..., 3] >= 128
        out[keep, 3] = 255
        out[~keep] = 0

    return Image.fromarray(out), {
        'mode': 'stylized-abstraction',
        'target_size': [w, h],
        'colors_requested': int(colors),
        'colors_used': int(len(np.unique((out[op, 0].astype(np.uint32) << 16) | (out[op, 1].astype(np.uint32) << 8) | out[op, 2]))) if op.any() else 0,
        'note': 'Explicit painterly abstraction (not lossless grid recovery).',
    }
