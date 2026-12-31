"""Matte-aware white background, JPEG halo, and enclosed-gap removal.

Operates strictly from border/contour evidence and observed source RGBs,
with no coordinate assumptions, file-name rules, or global white thresholds.
Already-transparent inputs are preserved untouched by default.
"""
from __future__ import annotations
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def detect_white_background(image):
    """Detect an opaque image with a uniform flat white exterior background.

    Returns (matte_rgb_float32, info_dict). Returns (None, info_dict) if the
    image already contains transparency, has a non-white or non-uniform border,
    or is a blank flat canvas with no foreground content.
    """
    rgba = np.asarray(image.convert('RGBA')) if isinstance(image, Image.Image) else np.asarray(image)
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        return None, {'status': 'skipped', 'reason': 'invalid-image'}
    if int(rgba[..., 3].min()) < 255:
        return None, {'status': 'skipped', 'reason': 'already-transparent'}
    h, w = rgba.shape[:2]
    if min(h, w) < 4:
        return None, {'status': 'skipped', 'reason': 'too-small'}
    border = np.concatenate([
        rgba[0, :, :3],
        rgba[-1, :, :3],
        rgba[1:-1, 0, :3],
        rgba[1:-1, -1, :3],
    ]).astype(np.float32)
    matte = np.median(border, axis=0)
    if float(matte.min()) < 242.0 or float(np.ptp(matte)) > 10.0:
        return None, {'status': 'skipped', 'reason': 'non-white-border'}
    dist = np.max(np.abs(border - matte), axis=-1)
    chroma = np.ptp(border, axis=-1)
    white_frac = float(np.mean((dist <= 16.0) & (chroma <= 18.0)))
    if white_frac < 0.85:
        return None, {
            'status': 'skipped',
            'reason': 'non-uniform-border',
            'border_white_fraction': round(white_frac, 4),
        }
    rgb = rgba[..., :3].astype(np.float32)
    if int(np.count_nonzero(np.max(np.abs(rgb - matte), axis=-1) > 28.0)) < 4:
        return None, {
            'status': 'skipped',
            'reason': 'flat-canvas',
            'border_white_fraction': round(white_frac, 4),
        }
    return matte.astype(np.float32), {
        'status': 'detected',
        'matte_rgb': [int(round(float(v))) for v in matte],
        'border_white_fraction': round(white_frac, 4),
    }


def _matte_fit(rgb, matte, fg):
    """Estimate foreground blend fraction k and residuals for P = matte + k*(fg - matte).

    Accounts for JPEG 4:2:0 chroma bleeding near white where a dominant channel
    of the foreground (or a channel near 255) overshoots upward toward matte,
    without forgiving unrelated warm/cool hue shifts (such as skin next to ink).
    """
    vec = fg - matte
    delta = rgb - matte
    denom = np.sum(vec * vec, axis=-1)
    safe = denom > 400.0
    k = np.where(safe, np.sum(delta * vec, axis=-1) / np.maximum(denom, 1.0), 1.0)
    k_clip = np.clip(k, 0.0, 1.0)
    pred = matte + k_clip[..., None] * vec
    resid = np.max(np.abs(rgb - pred), axis=-1)

    fg_min = np.min(fg, axis=-1, keepdims=True)
    dom_ch = fg >= fg_min + 18.0
    upward = (rgb > pred) & (vec < 0.0) & ((rgb >= matte - 3.0) | dom_ch)
    clamped = np.abs(rgb - pred)
    clamped = np.where(upward, np.maximum(0.0, clamped - 28.0), clamped)
    resid_clamped = np.max(clamped, axis=-1)

    lum_b = float(matte.mean())
    lum_f = fg.mean(axis=-1)
    lum_p = rgb.mean(axis=-1)
    k_lum = np.where(lum_b - lum_f > 30.0, (lum_b - lum_p) / np.maximum(lum_b - lum_f, 1.0), k_clip)
    return k, k_lum, resid, resid_clamped, safe


def _anchor_foreground_mask(rgb, matte, exclude=None, interior_safe=None):
    """Identify deep/vivid unblended foreground anchors, excluding 35-65% edge blends.

    A 42-55% anti-aliased blend of dark ink onto white lands around lum 135-160;
    only genuinely deep darks (lum <= 112), vivid saturated pigments (chroma >= 85
    and lum <= 172), or pixels well inside the sprite (past the halo band) act as
    unblended anchors.
    """
    diff_b = np.max(np.abs(rgb - matte), axis=-1)
    chroma = np.ptp(rgb, axis=-1)
    lum = rgb.mean(axis=-1)
    anchor = (lum <= 112.0) | ((chroma >= 85.0) & (lum <= 172.0))
    if interior_safe is not None:
        anchor |= interior_safe & (diff_b >= 38.0)
    if exclude is not None:
        anchor &= ~exclude
    return anchor


def key_white_frame(frame, matte_rgb, target_size, *, allow_empty=True):
    """Remove white exterior, JPEG edge halos, and enclosed background gaps on a source frame.

    Mid-opacity edge pixels (including 40-65% anti-aliased matte blends) receive
    fractional alpha proportional to their estimated opacity so background-majority
    cells become transparent (and are not resurrected by edge recovery), while their
    RGB is unmixed to the nearest observed solid foreground anchor so foreground-
    majority outline cells keep crisp dark/vivid RGB.
    """
    a = np.array(frame.convert('RGBA'))
    H, W = a.shape[:2]
    w, h = target_size
    pitch_x = W / max(1, w)
    pitch_y = H / max(1, h)
    pitch = float(np.sqrt(max(1.0, pitch_x * pitch_y)))
    matte = np.asarray(matte_rgb, dtype=np.float32)

    pad_transparent = a[..., 3] == 0
    rgb = a[..., :3].astype(np.float32)
    diff_b = np.max(np.abs(rgb - matte), axis=-1)
    chroma = np.ptp(rgb, axis=-1)
    lum = rgb.mean(axis=-1)

    non_bg_px = int(np.count_nonzero((~pad_transparent) & (diff_b > 28.0)))
    if allow_empty and non_bg_px < max(4, int(0.45 * pitch * pitch)):
        a[:] = 0
        return Image.fromarray(a), {
            'empty': True,
            'enclosed_gaps': 0,
            'bg_px': int(H * W),
            'unmixed_px': 0,
        }

    # 1. Exterior flood fill seeded from canvas border and any transparent slot padding.
    seed = pad_transparent.copy()
    seed[0, :] = seed[-1, :] = seed[:, 0] = seed[:, -1] = True
    ext_cand = pad_transparent | ((diff_b <= 18.0) & (chroma <= 18.0))
    ext = ndi.binary_propagation(seed & ext_cand, mask=ext_cand)

    # 2. Deep/unblended foreground anchors and linear matte decomposition.
    halo_band = max(1, int(round(pitch * 0.75)))
    near_ext_band = ndi.binary_dilation(ext, iterations=halo_band)
    anchor_fg = _anchor_foreground_mask(rgb, matte, exclude=ext, interior_safe=~near_ext_band)

    if anchor_fg.any():
        dist_fg, (fy, fx) = ndi.distance_transform_edt(~anchor_fg, return_indices=True)
        fg = rgb[fy, fx]
        k, k_lum, resid, resid_c, safe = _matte_fit(rgb, matte, fg)
    else:
        dist_fg = np.full((H, W), 999.0, np.float32)
        fg = rgb
        k = k_lum = np.ones((H, W), np.float32)
        resid = resid_c = np.full((H, W), 999.0, np.float32)
        safe = np.zeros((H, W), bool)

    halo_reach = max(2.0, pitch * 1.45)
    k_eff = np.minimum(k, np.maximum(k_lum, k * 0.6))

    # Low-opacity JPEG ringing/halos next to foreground outlines (dropped to alpha=0).
    halo_like = (~anchor_fg) & (
        (safe & (dist_fg <= halo_reach) & (k <= 0.34) & (chroma <= 26.0) & (resid <= 18.0)) |
        (safe & (dist_fg <= halo_reach) & (k <= 0.28) & (resid <= 18.0)) |
        (safe & (dist_fg <= halo_reach) & (k_eff <= 0.28) & (resid_c <= 18.0) & (lum >= 176.0)) |
        ((dist_fg <= halo_reach) & (diff_b <= 32.0) & (chroma <= 24.0)) |
        ((diff_b <= 22.0) & (chroma <= 16.0))
    )

    step_r = max(1, int(round(pitch * 0.8)))
    near1 = ndi.binary_dilation(ext, iterations=step_r)
    ext_bg = ndi.binary_propagation(ext, mask=ext_cand | (halo_like & near1))
    ext_bg = ndi.binary_propagation(ext_bg, mask=ext_cand)
    near2 = ndi.binary_dilation(ext_bg, iterations=max(1, int(round(pitch * 0.65))))
    ext_bg = ndi.binary_propagation(ext_bg, mask=ext_cand | (halo_like & near2))

    # 3. Conservative enclosed white background gaps (vãos fechados, including narrow 1-cell cracks).
    # Protects 1x1 white catchlights, sclera touching skin/iris, speculars, and shaded white fill.
    cell_area = max(1.0, pitch_x * pitch_y)
    gap_core = (~ext_bg) & (diff_b <= 18.0) & (chroma <= 12.0)
    gap_cand = (~ext_bg) & (diff_b <= 26.0) & (chroma <= 16.0)
    gap_regions = ndi.binary_propagation(gap_core, mask=gap_cand)
    lbl, n_gaps = ndi.label(gap_regions)
    enclosed_mask = np.zeros((H, W), bool)
    kept_gaps = 0
    if pitch < 1.5:
        r_in, r_out = 0, 1
    else:
        r_in = max(1, int(round(pitch * 0.30)))
        r_out = max(r_in + 1, int(round(pitch * 0.80)))

    for cid in range(1, n_gaps + 1):
        comp = lbl == cid
        area = int(comp.sum())
        area_cells = area / cell_area
        if area_cells < 1.10:
            continue
        ys, xs = np.where(comp)
        bw = int(xs.max() - xs.min()) + 1
        bh = int(ys.max() - ys.min()) + 1
        # A 1x1 native white glint on a fractional grid can span ceil(pitch) x ceil(pitch).
        # Require the gap to span strictly more than one native cell along at least one axis.
        if max(bw / max(1.0, pitch_x), bh / max(1.0, pitch_y)) < 1.45:
            continue
        core_px = comp & gap_core
        min_core = max(2 if pitch < 1.5 else 4, int(0.55 * cell_area))
        if int(core_px.sum()) < min_core:
            continue
        c_diff = float(np.median(diff_b[core_px]))
        c_ch = float(np.median(chroma[core_px]))
        if c_diff > 14.0 or c_ch > 8.0:
            continue
        y0, y1 = max(0, int(ys.min()) - r_out - 1), min(H, int(ys.max()) + r_out + 2)
        x0, x1 = max(0, int(xs.min()) - r_out - 1), min(W, int(xs.max()) + r_out + 2)
        sub = comp[y0:y1, x0:x1]
        outer = ndi.binary_dilation(sub, iterations=r_out)
        inner = ndi.binary_dilation(sub, iterations=r_in) if r_in > 0 else sub
        ring = outer & ~inner & ~ext_bg[y0:y1, x0:x1] & ~sub
        if not ring.any():
            continue
        ring_lum = lum[y0:y1, x0:x1][ring]
        ring_diff = diff_b[y0:y1, x0:x1][ring]
        outline_frac = float(np.mean((ring_lum <= 105.0) | ((ring_lum <= 130.0) & (ring_diff >= 145.0))))
        light_frac = float(np.mean((ring_lum >= 150.0) & (ring_diff < 135.0)))
        ring_lum_med = float(np.median(ring_lum))
        if area_cells >= 4.0:
            is_gap = (outline_frac >= 0.72 and ring_lum_med <= 95.0 and light_frac <= 0.16)
        else:
            is_gap = (
                c_diff <= 14.0 and c_ch <= 7.0 and
                outline_frac >= 0.80 and ring_lum_med <= 82.0 and light_frac <= 0.12
            )
        if is_gap:
            enclosed_mask |= comp
            kept_gaps += 1

    if enclosed_mask.any():
        near_enc = ndi.binary_dilation(enclosed_mask, iterations=max(1, int(round(pitch * 0.65))))
        bg_mask = ndi.binary_propagation(
            ext_bg | enclosed_mask,
            mask=ext_bg | enclosed_mask | (halo_like & near_enc),
        )
    else:
        bg_mask = ext_bg

    # 4. Mid-blend edge unmixing along exterior and enclosed-gap boundaries:
    # Covers 25-82% linear blends (including 42-55% gray/pink hair/boot/sleeve anti-aliasing).
    # Re-evaluate anchors excluding newly opened bg_mask so interior edges unmix cleanly too.
    near_bg = ndi.binary_dilation(bg_mask, iterations=max(1, int(round(pitch * 0.55)))) & ~bg_mask
    anchor_final = _anchor_foreground_mask(rgb, matte, exclude=bg_mask, interior_safe=~near_bg)
    if anchor_final.any():
        dist_f2, (fy2, fx2) = ndi.distance_transform_edt(~anchor_final, return_indices=True)
        fg2 = rgb[fy2, fx2]
        k2, k_lum2, resid2, resid_c2, safe2 = _matte_fit(rgb, matte, fg2)
        k_eff2 = np.minimum(k2, np.maximum(k_lum2, k2 * 0.6))
    else:
        dist_f2, fg2, k2, k_lum2, resid2, resid_c2, safe2, k_eff2 = (
            dist_fg, fg, k, k_lum, resid, resid_c, safe, k_eff
        )

    mid_blend = (
        near_bg & (~anchor_final) & safe2 & (dist_f2 <= halo_reach) & (
            ((k2 > 0.22) & (k2 < 0.84) & (resid2 <= 20.0)) |
            ((k_eff2 > 0.20) & (k_eff2 < 0.80) & (resid_c2 <= 20.0) & (lum >= 128.0))
        )
    )

    a[bg_mask] = 0
    if mid_blend.any():
        a[mid_blend, :3] = np.clip(np.rint(fg2[mid_blend]), 0, 255).astype(np.uint8)
        alpha_est = np.where(resid2 <= 20.0, k2, np.maximum(k_eff2, k_lum2))
        a[mid_blend, 3] = np.clip(np.rint(alpha_est[mid_blend] * 255.0), 1, 254).astype(np.uint8)

    return Image.fromarray(a), {
        'empty': False,
        'enclosed_gaps': kept_gaps,
        'bg_px': int(bg_mask.sum()),
        'unmixed_px': int(mid_blend.sum()),
    }


def _observed_core_color(patch_rgb, core_mask):
    """Pick an actual observed core foreground pixel closest to the core median."""
    cores = patch_rgb[core_mask]
    med = np.median(cores, axis=0)
    pick = cores[np.abs(cores - med).sum(axis=1).argmin()]
    return np.clip(np.rint(pick), 0, 255).astype(np.uint8)


def recover_thin_strokes(frame, keyed_source, raw_source, matte_rgb, offset=(0.0, 0.0), alpha_mode='area'):
    """Restore 1-cell-thin foreground strokes/tips split across a fractional grid seam.

    A thin high-contrast stroke (e.g. a 1-px red thread or horn tip) compressed
    over white can straddle a cell boundary with 20-49% solid coverage in each
    straddled cell. Restore only the stronger straddled cell when both normal
    neighbors are empty (so thick silhouettes are never fattened) and the stroke
    connects to an existing opaque cell along its tangent.
    """
    if alpha_mode == 'preserve':
        return frame, 0
    out = np.array(frame.convert('RGBA'))
    h, w = out.shape[:2]
    keyed = np.asarray(keyed_source.convert('RGBA'))
    raw = np.asarray(raw_source.convert('RGBA'))[..., :3].astype(np.float32)
    H, W = raw.shape[:2]
    sx, sy = W / max(1, w), H / max(1, h)
    if min(h, w) < 4 or min(sx, sy) < 2.0:
        return frame, 0

    vis = out[..., 3] >= 128
    if not vis.any():
        return frame, 0

    matte = np.asarray(matte_rgb, dtype=np.float32)
    # Include vivid thin colored threads (chroma >= 60, lum <= 185) and deep dark strokes.
    raw_lum = raw.mean(axis=-1)
    raw_ch = np.ptp(raw, axis=-1)
    raw_strong = ((raw_lum <= 118.0) | ((raw_ch >= 60.0) & (raw_lum <= 185.0))) & (keyed[..., 3] >= 128)
    if not raw_strong.any():
        return frame, 0

    cand = np.zeros((h, w), bool)
    cand_axis = np.zeros((h, w), np.uint8)
    cand_score = np.zeros((h, w), np.float32)
    cand_rgb = np.zeros((h, w, 3), np.uint8)

    dx_off, dy_off = offset
    ry, rx = np.nonzero(raw_strong)
    cy = np.clip(np.floor((ry - dy_off) / sy).astype(int), 0, h - 1)
    cx = np.clip(np.floor((rx - dx_off) / sx).astype(int), 0, w - 1)
    has_strong = np.zeros((h, w), bool)
    has_strong[cy, cx] = True
    search = (~vis) & has_strong

    for y, x in zip(*np.where(search)):
        x0 = max(0, int(round(x * sx + dx_off)))
        x1 = min(W, max(x0 + 1, int(round((x + 1) * sx + dx_off))))
        y0 = max(0, int(round(y * sy + dy_off)))
        y1 = min(H, max(y0 + 1, int(round((y + 1) * sy + dy_off))))
        s_patch = raw_strong[y0:y1, x0:x1]
        if not s_patch.any():
            continue
        frac = float(s_patch.mean())
        if frac < 0.20:
            continue
        col_cov = float(s_patch.any(axis=0).mean())
        row_cov = float(s_patch.any(axis=1).mean())
        if max(col_cov, row_cov) < 0.72:
            continue
        cand[y, x] = True
        cand_axis[y, x] = 1 if col_cov >= row_cov else 2
        cand_score[y, x] = frac
        cand_rgb[y, x] = _observed_core_color(raw[y0:y1, x0:x1], s_patch)

    if not cand.any():
        return frame, 0

    keep_cand = cand.copy()
    for y, x in zip(*np.where(cand)):
        if cand_axis[y, x] == 1:
            for ny in (y - 1, y + 1):
                if 0 <= ny < h and cand[ny, x] and (cand_score[ny, x] > cand_score[y, x] or (cand_score[ny, x] == cand_score[y, x] and ny < y)):
                    keep_cand[y, x] = False
                    break
        else:
            for nx in (x - 1, x + 1):
                if 0 <= nx < w and cand[y, nx] and (cand_score[y, nx] > cand_score[y, x] or (cand_score[y, nx] == cand_score[y, x] and nx < x)):
                    keep_cand[y, x] = False
                    break

    restored = 0
    changed = True
    while changed:
        changed = False
        for y, x in zip(*np.where(keep_cand & ~vis)):
            ax = cand_axis[y, x]
            if ax == 1:
                if (y > 0 and vis[y - 1, x]) or (y + 1 < h and vis[y + 1, x]):
                    continue
                anchors = [(y + dy, x + dx) for dx in (-1, 1) for dy in (-1, 0, 1)]
            else:
                if (x > 0 and vis[y, x - 1]) or (x + 1 < w and vis[y, x + 1]):
                    continue
                anchors = [(y + dy, x + dx) for dy in (-1, 1) for dx in (-1, 0, 1)]
            if any(0 <= ny < h and 0 <= nx < w and vis[ny, nx] for ny, nx in anchors):
                out[y, x, :3] = cand_rgb[y, x]
                out[y, x, 3] = 255
                vis[y, x] = True
                restored += 1
                changed = True

    return Image.fromarray(out), restored


def _keeps_local_connectivity(vis, y, x):
    """Return True if clearing (y, x) does not disconnect its 8-adjacent visible neighbors."""
    h, w = vis.shape
    nbrs = [
        (y + dy, x + dx)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        if (dy or dx) and 0 <= y + dy < h and 0 <= x + dx < w and vis[y + dy, x + dx]
    ]
    if len(nbrs) <= 1:
        return True
    reach = {nbrs[0]}
    while True:
        more = reach | {
            q for q in nbrs
            if any(max(abs(q[0] - p[0]), abs(q[1] - p[1])) <= 1 for p in reach)
        }
        if more == reach:
            return len(reach) == len(nbrs)
        reach = more


def _single_matte_fit(P, matte, F):
    """Scalar matte blend check between pixel P and reference foreground F."""
    V = F - matte
    denom = float(V @ V)
    if denom < 900.0:
        return None
    k = float(((P - matte) @ V) / denom)
    k_clip = min(1.0, max(0.0, k))
    pred = matte + k_clip * V
    err = float(np.max(np.abs(P - pred)))

    f_min = float(F.min())
    dom = F >= f_min + 18.0
    upward = (P > pred) & (V < 0.0) & ((P >= matte - 3.0) | dom)
    err_c = np.abs(P - pred)
    err_c = np.where(upward, np.maximum(0.0, err_c - 28.0), err_c)
    ec = float(np.max(err_c))

    lum_b = float(matte.mean())
    lum_f = float(F.mean())
    lum_p = float(P.mean())
    kl = (lum_b - lum_p) / max(1.0, lum_b - lum_f) if lum_b - lum_f > 30.0 else k_clip
    keff = min(k, max(kl, k * 0.6))
    if err <= 18.0:
        return k, err
    if ec <= 18.0 and lum_p >= 132.0:
        return keff, ec
    return None


def clean_white_residual(frame, raw_source, matte_rgb, offset=(0.0, 0.0), alpha_mode='area', keyed_source=None):
    """Iterative native-grid audit and repair before final scaling/export.

    Distinguishes two residual failure modes at each frame's exact sampling phase:
    1. Background cell (low effective foreground support in source): set transparent.
    2. Foreground cell whose RGB was contaminated by white/matte blend (solid core
       present in source): keep opaque and restore observed foreground core RGB.
    3. Narrow enclosed white gaps (2+ cells ringed by dark/high-contrast outline):
       set transparent while preserving 1x1 catchlights, sclera, teeth, and speculars.
    """
    out = np.array(frame.convert('RGBA'))
    h, w = out.shape[:2]
    report = {
        'residual_halo_removed': 0,
        'residual_rgb_unmixed': 0,
        'residual_gaps_removed': 0,
        'cleared_xy': [],
        'unmixed_xy': [],
        'gaps_xy': [],
    }
    if min(h, w) < 4:
        return frame, report

    vis = out[..., 3] >= 128
    if not vis.any() or vis.all():
        return frame, report

    matte = np.asarray(matte_rgb, dtype=np.float32)
    raw = np.asarray(raw_source.convert('RGBA'))[..., :3].astype(np.float32)
    keyed_alpha = (
        np.asarray(keyed_source.convert('RGBA'))[..., 3].astype(np.float32) / 255.0
        if keyed_source is not None else None
    )
    H, W = raw.shape[:2]
    sx, sy = W / max(1, w), H / max(1, h)
    dx_off, dy_off = offset

    cleared_set = set()
    unmixed_set = set()
    gaps_set = set()

    def boundary_pass():
        nonlocal vis
        rgb = out[..., :3].astype(np.float32)
        lum = rgb.mean(axis=-1)
        chroma = np.ptp(rgb, axis=-1)
        diff_b = np.max(np.abs(rgb - matte), axis=-1)

        deep_anchor = vis & _anchor_foreground_mask(rgb, matte)
        bg = ~vis
        ring = ndi.binary_dilation(bg, structure=np.ones((3, 3))) & vis & ~deep_anchor

        to_clear = []
        to_unmix = []
        for y, x in zip(*np.where(ring)):
            P = rgb[y, x]
            p_lum = float(lum[y, x])
            p_diff = float(diff_b[y, x])
            p_ch = float(chroma[y, x])

            x0 = max(0, int(round(x * sx + dx_off)))
            x1 = min(W, max(x0 + 1, int(round((x + 1) * sx + dx_off))))
            y0 = max(0, int(round(y * sy + dy_off)))
            y1 = min(H, max(y0 + 1, int(round((y + 1) * sy + dy_off))))
            patch = raw[y0:y1, x0:x1]
            patch_diff = np.max(np.abs(patch - matte), axis=-1)
            patch_ch = np.ptp(patch, axis=-1)
            bg_frac = float(np.mean((patch_diff <= 26.0) & (patch_ch <= 24.0)))
            halo_frac = float(np.mean(patch_diff <= 65.0))
            solid_in_cell = _anchor_foreground_mask(patch, matte)
            solid_frac = float(np.mean(solid_in_cell))
            if keyed_alpha is not None:
                eff_cov = float(keyed_alpha[y0:y1, x0:x1].mean())
            else:
                eff_cov = 1.0 - bg_frac

            # Gather reference foreground candidates: deeper 8-neighbors AND the cell's own solid core.
            refs = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and vis[ny, nx]:
                        if deep_anchor[ny, nx] or (lum[ny, nx] <= p_lum - 45.0 and diff_b[ny, nx] >= p_diff + 45.0):
                            refs.append(rgb[ny, nx])
            if solid_in_cell.any():
                refs.append(_observed_core_color(patch, solid_in_cell).astype(np.float32))
            if not refs:
                continue

            best_k = 1.0
            best_err = 999.0
            matched = False
            for F in refs:
                fit = _single_matte_fit(P, matte, F)
                if fit is not None and fit[0] < best_k:
                    best_k, best_err, matched = fit[0], fit[1], True
            if not matched:
                continue

            has_matte_evidence = (
                (bg_frac >= 0.12) or
                (halo_frac >= 0.22) or
                (eff_cov < 0.72) or
                (min(sx, sy) < 1.5)
            )
            if not has_matte_evidence:
                continue

            is_very_pale = (
                (p_diff <= 38.0 and p_ch <= 26.0) or
                (best_k <= 0.28 and p_lum >= 190.0)
            )

            # Protect 1-cell-thin strokes spanning cleanly across the cell with empty normal flanks.
            is_thin_stroke = False
            if solid_in_cell.any() and solid_frac >= 0.20:
                col_cov = float(solid_in_cell.any(axis=0).mean())
                row_cov = float(solid_in_cell.any(axis=1).mean())
                horiz_free = (y == 0 or not vis[y - 1, x]) and (y + 1 == h or not vis[y + 1, x])
                vert_free = (x == 0 or not vis[y, x - 1]) and (x + 1 == w or not vis[y, x + 1])
                if (col_cov >= 0.72 and horiz_free) or (row_cov >= 0.72 and vert_free):
                    is_thin_stroke = True

            # Decision: background cell -> transparent; contaminated foreground cell -> unmix RGB.
            is_bg_cell = (
                alpha_mode != 'preserve' and not is_thin_stroke and best_k <= 0.60 and best_err <= 18.0 and (
                    (eff_cov < 0.46 and solid_frac < 0.38) or
                    (is_very_pale and eff_cov < 0.56 and bg_frac >= solid_frac) or
                    (best_k <= 0.36 and solid_frac < 0.35 and (bg_frac >= 0.15 or halo_frac >= 0.25))
                )
            )
            if is_bg_cell:
                if is_very_pale or best_k <= 0.32 or _keeps_local_connectivity(vis, y, x):
                    to_clear.append((y, x))
            elif best_k <= 0.66 and best_err <= 18.0 and p_lum >= 125.0 and solid_in_cell.any():
                col = _observed_core_color(patch, solid_in_cell)
                if int(np.max(np.abs(col.astype(np.int16) - out[y, x, :3].astype(np.int16)))) >= 18:
                    to_unmix.append((y, x, col))

        changed_here = 0
        for y, x in to_clear:
            if vis[y, x]:
                out[y, x] = 0
                vis[y, x] = False
                cleared_set.add((int(x), int(y)))
                changed_here += 1
        for y, x, col in to_unmix:
            if vis[y, x]:
                out[y, x, :3] = col
                unmixed_set.add((int(x), int(y)))
                changed_here += 1
        return changed_here

    def enclosed_gap_pass():
        nonlocal vis
        if alpha_mode == 'preserve':
            return 0
        rgb = out[..., :3].astype(np.float32)
        lum = rgb.mean(axis=-1)
        chroma = np.ptp(rgb, axis=-1)
        diff_b = np.max(np.abs(rgb - matte), axis=-1)
        gap_nat = vis & (diff_b <= 28.0) & (chroma <= 14.0) & (lum >= 226.0)
        if not gap_nat.any():
            return 0
        lbl, ng = ndi.label(gap_nat)
        opened = 0
        for cid in range(1, ng + 1):
            comp = lbl == cid
            area = int(comp.sum())
            if area < 2:
                # Always protect 1x1 white catchlights.
                continue
            ring_n = ndi.binary_dilation(comp) & ~comp
            if not ring_n.any() or np.any(~vis[ring_n]):
                continue
            rl = lum[ring_n]
            rd = diff_b[ring_n]
            dark_f = float(np.mean((rl <= 105.0) | ((rl <= 130.0) & (rd >= 145.0))))
            light_f = float(np.mean((rl >= 150.0) & (rd < 135.0)))
            c_ch = float(np.median(chroma[comp]))
            c_min_diff = float(np.min(diff_b[comp]))
            # Warm cream highlights (R - B >= 14) are protected even if bright.
            warmth = float(np.median(rgb[comp, 0] - rgb[comp, 2]))
            if c_min_diff > 28.0 or c_ch > 14.0 or warmth >= 14.0:
                continue
            if area >= 4:
                ok = (dark_f >= 0.78 and float(np.median(rl)) <= 90.0 and light_f <= 0.12)
            else:
                ok = (dark_f >= 0.84 and float(np.median(rl)) <= 78.0 and light_f == 0.0)
            if ok:
                ys, xs = np.where(comp)
                out[comp] = 0
                vis[comp] = False
                for y, x in zip(ys, xs):
                    gaps_set.add((int(x), int(y)))
                opened += area
        return opened

    # Run iterative boundary audit (peeling multi-cell exposed pockets cleanly).
    for _ in range(4):
        if boundary_pass() == 0:
            break

    # Open any remaining narrow native enclosed gaps, then clean newly exposed inner halo.
    if enclosed_gap_pass() > 0:
        for _ in range(3):
            if boundary_pass() == 0:
                break

    report['residual_halo_removed'] = len(cleared_set)
    report['residual_rgb_unmixed'] = len(unmixed_set)
    report['residual_gaps_removed'] = len(gaps_set)
    report['cleared_xy'] = [list(p) for p in sorted(cleared_set)[:64]]
    report['unmixed_xy'] = [list(p) for p in sorted(unmixed_set)[:64]]
    report['gaps_xy'] = [list(p) for p in sorted(gaps_set)[:64]]
    return Image.fromarray(out), report
