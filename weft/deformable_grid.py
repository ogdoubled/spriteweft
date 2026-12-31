"""Opt-in 2D regularized deformable phase-field grid recovery.

Handles non-rigid AI 'rubber-sheet warp' where local pixel boundaries drift sinusoidally
or non-linearly across the canvas (e.g. 1.0-2.5 raw px wave). Estimates local (dx, dy)
phase offsets on a coarse control lattice via circular complex phasor correlation of
edge gradients, pulls low-confidence tiles back to zero, applies neighbor smoothing to
avoid grid folds, bilinearly interpolates the smooth 2D field to every native cell,
and extracts OBSERVED RAW colors (zero invented colors, alpha area-integrated).
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
from weft.grade import area_alpha


def _local_phasor(strip_rgba: np.ndarray, axis: int, pitch: float) -> tuple[float, float]:
    """Return (circular_phase_offset_px, coherence_strength) along axis (1=X, 0=Y)."""
    arr = strip_rgba.transpose(1, 0, 2) if axis == 0 else strip_rgba
    a = arr.astype(np.float32).copy()
    a[..., :3] *= a[..., 3:4] / 255.0
    d = np.clip(np.max(np.abs(np.diff(a, axis=1)), axis=2) - 5.0, 0.0, 64.0).sum(axis=0)
    tot = float(d.sum())
    if tot < 90.0:
        return 0.0, 0.0
    # Position of edge between pixel k and k+1 is k+1
    x = np.arange(1, len(d) + 1, dtype=np.float64)
    z = np.sum(d * np.exp(2j * np.pi * x / pitch)) / tot
    strength = float(abs(z))
    if strength < 0.22:
        return 0.0, strength
    phase = float(np.angle(z) * pitch / (2.0 * np.pi))
    # Wrap to (-pitch/2, +pitch/2]
    phase = (phase + 0.5 * pitch) % pitch - 0.5 * pitch
    return phase, strength


def estimate_phase_field(
    raw_rgba: np.ndarray,
    target_size,
    *,
    base_offset=(0.0, 0.0),
    lattice: int = 5,
    max_shift_frac: float = 0.48,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Estimate smooth 2D displacement arrays (dx_map, dy_map) of shape (h, w)."""
    w, h = int(target_size[0]), int(target_size[1])
    H, W = raw_rgba.shape[:2]
    sx, sy = W / w, H / h
    bdx, bdy = float(base_offset[0]), float(base_offset[1])

    if min(sx, sy) < 3.0 or min(w, h) < 8:
        return (
            np.full((h, w), bdx, dtype=np.float32),
            np.full((h, w), bdy, dtype=np.float32),
            {'status': 'skipped', 'reason': 'pitch_too_small', 'max_local_shift_px': 0.0},
        )

    # Coarse control grid centered on tiles; store relative phase offset vs base_offset
    ny = max(2, min(lattice, h // 4))
    nx = max(2, min(lattice, w // 4))
    ctrl_dx = np.zeros((ny, nx), dtype=np.float32)
    ctrl_dy = np.zeros((ny, nx), dtype=np.float32)
    conf_x = np.zeros((ny, nx), dtype=np.float32)
    conf_y = np.zeros((ny, nx), dtype=np.float32)

    lim_x = sx * max_shift_frac
    lim_y = sy * max_shift_frac

    for ty in range(ny):
        y0 = max(0, int(round((ty - 0.15) * H / ny)))
        y1 = min(H, int(round((ty + 1.15) * H / ny)))
        for tx in range(nx):
            x0 = max(0, int(round((tx - 0.15) * W / nx)))
            x1 = min(W, int(round((tx + 1.15) * W / nx)))
            # Shift window anchor into global coordinate frame by keeping exact global coordinate mod pitch!
            tile = raw_rgba[y0:y1, x0:x1]
            px, cx = _local_phasor(tile, 1, sx)
            py, cy = _local_phasor(tile, 0, sy)
            # Rebase local phase into global image coords: tile start x0 maps to global edge x0 + phase
            gx = ((x0 + px - bdx) + 0.5 * sx) % sx - 0.5 * sx
            gy = ((y0 + py - bdy) + 0.5 * sy) % sy - 0.5 * sy
            if cx >= 0.25 and abs(gx) <= lim_x:
                ctrl_dx[ty, tx] = gx
                conf_x[ty, tx] = min(1.0, cx)
            if cy >= 0.25 and abs(gy) <= lim_y:
                ctrl_dy[ty, tx] = gy
                conf_y[ty, tx] = min(1.0, cy)

    # Regularize: confidence-weighted 2-pass neighbor diffusion fills low-signal interior tiles cleanly
    for _ in range(3):
        for arr, conf in ((ctrl_dx, conf_x), (ctrl_dy, conf_y)):
            nxt = arr.copy()
            nc = conf.copy()
            for ty in range(ny):
                for tx in range(nx):
                    num = float(arr[ty, tx] * conf[ty, tx])
                    den = float(conf[ty, tx])
                    for oy, ox in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                        nt, ns = ty + oy, tx + ox
                        if 0 <= nt < ny and 0 <= ns < nx:
                            num += float(arr[nt, ns] * conf[nt, ns] * 0.55)
                            den += float(conf[nt, ns] * 0.55)
                    if den > 1e-5:
                        # Only softly damp high-confidence knots; fill weak knots smoothly
                        blend = 0.25 if conf[ty, tx] >= 0.55 else 0.85
                        nxt[ty, tx] = (1.0 - blend) * arr[ty, tx] + blend * (num / den)
                        nc[ty, tx] = max(conf[ty, tx], min(0.5, den / 3.0))
            arr[:] = nxt
            conf[:] = nc

    # Upsample coarse lattice bilinearly to exact (h, w) cell grid
    dx_rel = np.asarray(
        Image.fromarray(ctrl_dx, mode='F').resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32
    )
    dy_rel = np.asarray(
        Image.fromarray(ctrl_dy, mode='F').resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32
    )
    max_shift = float(max(np.abs(dx_rel).max(), np.abs(dy_rel).max()))
    active_knots = int(((conf_x >= 0.25) | (conf_y >= 0.25)).sum())
    return (
        dx_rel + bdx,
        dy_rel + bdy,
        {
            'status': 'applied' if max_shift >= 0.12 and active_knots >= 2 else 'flat_zero',
            'lattice': [nx, ny],
            'active_knots': active_knots,
            'max_local_shift_px': round(max_shift, 3),
            'mean_shift_x_px': round(float(dx_rel.mean()), 3),
            'mean_shift_y_px': round(float(dy_rel.mean()), 3),
        },
    )


def reconstruct_deformable(
    im: Image.Image,
    target_size,
    *,
    offset=(0.0, 0.0),
    alpha_mode: str = 'preserve',
    lattice: int = 5,
) -> tuple[Image.Image, dict]:
    """Sample native grid following a smooth 2D local phase field (observed RGB only)."""
    raw = np.asarray(im.convert('RGBA'), dtype=np.uint8)
    H, W = raw.shape[:2]
    w, h = int(target_size[0]), int(target_size[1])
    sx, sy = W / w, H / h

    dx_map, dy_map, meta = estimate_phase_field(raw, (w, h), base_offset=offset, lattice=lattice)

    # Precompute gradient-flatness weight for clean interior picking under blur
    rf = raw[..., :3].astype(np.float32)
    rp = np.pad(rf, ((1, 1), (1, 1), (0, 0)), mode='edge')
    grad = np.maximum(
        np.maximum(np.max(np.abs(rf - rp[1:-1, :-2]), axis=-1), np.max(np.abs(rf - rp[1:-1, 2:]), axis=-1)),
        np.maximum(np.max(np.abs(rf - rp[:-2, 1:-1]), axis=-1), np.max(np.abs(rf - rp[2:, 1:-1]), axis=-1)),
    )

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 3] = area_alpha(raw[..., 3], (w, h), offset=offset)

    # Vectorized 3x3 inner core sampling around each cell's warped center (cx, cy)!
    uu = np.arange(w, dtype=np.float32)[None, :]
    vv = np.arange(h, dtype=np.float32)[:, None]
    cx = (uu + 0.5) * sx + dx_map
    cy = (vv + 0.5) * sy + dy_map

    # Sample radius ~ 0.25 of pitch (3x3 taps)
    rx = max(0.0, sx * 0.22)
    ry = max(0.0, sy * 0.22)
    taps_x = np.stack([np.clip(np.floor(cx + ox * rx).astype(np.int32), 0, W - 1) for ox in (-1, 0, 1)], axis=-1)  # (h,w,3)
    taps_y = np.stack([np.clip(np.floor(cy + oy * ry).astype(np.int32), 0, H - 1) for oy in (-1, 0, 1)], axis=-1)  # (h,w,3)

    # Build 9 samples (h, w, 9)
    yy = taps_y[:, :, :, None]
    xx = taps_x[:, :, None, :]
    # Broadcast to (h, w, 3, 3) -> (h, w, 9)
    yy = np.broadcast_to(yy, (h, w, 3, 3)).reshape(h, w, 9)
    xx = np.broadcast_to(xx, (h, w, 3, 3)).reshape(h, w, 9)

    patch_rgb = raw[yy, xx, :3]      # (h, w, 9, 3)
    patch_a = raw[yy, xx, 3]         # (h, w, 9)
    patch_g = grad[yy, xx]           # (h, w, 9)
    center_pen = np.array([1.2, 0.5, 1.2, 0.5, 0.0, 0.5, 1.2, 0.5, 1.2], dtype=np.float32)[None, None, :]

    # Recompute warped alpha cleanly inside the same 3x3 warped cell core for silhouette fidelity
    if raw[..., 3].min() < 255:
        out[..., 3] = np.clip(np.rint(patch_a.astype(np.float32).mean(axis=-1)), 0, 255).astype(np.uint8)

    pf = patch_rgb.astype(np.float32)
    vis = patch_a == 255
    has_op = vis.any(axis=-1, keepdims=True)
    vis = np.where(has_op, vis, patch_a > 0)
    # Weighted mean + flatness-weighted observed pick (zero invented RGB!)
    w_t = np.where(vis, 1.0 / (1.0 + (patch_g / 12.0) ** 2), 0.0)
    wsum = np.maximum(w_t.sum(axis=-1, keepdims=True), 1e-8)
    wm = (pf * w_t[..., None]).sum(axis=2, keepdims=True) / wsum[..., None]
    dist = np.max(np.abs(pf - wm), axis=-1)
    cost = dist + 0.65 * patch_g + 1.8 * center_pen
    cost = np.where(vis, cost, 1e9)
    pick = cost.argmin(axis=-1)
    gy_idx = np.arange(h)[:, None]
    gx_idx = np.arange(w)[None, :]
    out[..., :3] = patch_rgb[gy_idx, gx_idx, pick]
    out[out[..., 3] == 0] = 0

    if alpha_mode == 'area':
        keep = out[..., 3] >= 128
        out[keep, 3] = 255
        out[~keep] = 0
    elif alpha_mode == 'center':
        cxi = np.clip(np.floor(cx).astype(np.int32), 0, W - 1)
        cyi = np.clip(np.floor(cy).astype(np.int32), 0, H - 1)
        cp = raw[cyi, cxi]
        keep = cp[..., 3] >= 128
        out[keep, :3] = cp[keep, :3]
        out[keep, 3] = 255
        out[~keep] = 0

    return Image.fromarray(out), meta
