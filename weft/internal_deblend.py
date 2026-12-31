"""Experimental internal edge deblending for opaque pixel art, fixed geometry.

Detects narrow RGB transition bands (including linear-light blends and perceptually
distinct low-contrast material boundaries) backed by two locally supported color
regions or thin outlines. Avoids smooth ramps, dithering, alternating textures,
and isolated 1-pixel details. Refines decisions with contour continuity,
normal-direction monotonicity, staircase/orphan cleanup, and optional stationary
temporal consensus across animation frames.

Never globally quantizes, invents unobserved RGB colors, resizes, or alters alpha.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from weft.color_space import lin_to_srgb_255, luma709, oklab_from_lin, opaque_bbox, srgb_to_lin

_PAD = 4
_AXES = ((0, 1), (1, 0), (1, 1), (1, -1))
_SPANS = ((1, 1), (1, 2), (2, 1), (2, 2))
_ORTHO = ((0, 1), (0, -1), (1, 0), (-1, 0))
_EIGHT = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _lin_to_srgb_255(lin: np.ndarray) -> np.ndarray:
    return lin_to_srgb_255(lin)


def _oklab_from_lin(lin: np.ndarray) -> np.ndarray:
    return oklab_from_lin(lin)


def _norm_inf(x: np.ndarray) -> np.ndarray:
    return np.max(np.abs(x), axis=-1)


def _view(padded: np.ndarray, dy: int, dx: int, h: int, w: int) -> np.ndarray:
    """Zero-copy slice reading offset (y + dy, x + dx) from a _PAD-bordered array."""
    y0 = _PAD + dy
    x0 = _PAD + dx
    return padded[y0:y0 + h, x0:x0 + w]


def _tangent_offsets(dy: int, dx: int) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Return symmetric tangent steps (primary perpendicular + valid diagonal/ortho continuations).

    Fixes the original asymmetry bug where (0,1) and (1,0) only checked one diagonal
    sign and (1,1)/(1,-1) jumped by distance 2 instead of adjacent pixel-art steps.
    """
    if (dy, dx) == (0, 1):      # vertical edge, normal along X
        return ((1, 0), (-1, 0)), ((1, 1), (1, -1), (-1, 1), (-1, -1))
    if (dy, dx) == (1, 0):      # horizontal edge, normal along Y
        return ((0, 1), (0, -1)), ((1, 1), (1, -1), (-1, 1), (-1, -1))
    if (dy, dx) == (1, 1):      # '/' edge, normal (1,1), tangent (1,-1)/(-1,1)
        return ((1, -1), (-1, 1)), ((1, 0), (0, -1), (-1, 0), (0, 1))
    # '\\' edge, normal (1,-1), tangent (1,1)/(-1,-1)
    return ((1, 1), (-1, -1)), ((1, 0), (0, 1), (-1, 0), (0, -1))


def _detect_dither(rgb_pad: np.ndarray, op_pad: np.ndarray, h: int, w: int) -> np.ndarray:
    """Detect checkerboard, 1px alternating stripes, and isolated stipple/weave patterns."""
    c = _view(rgb_pad, 0, 0, h, w)
    op = _view(op_pad, 0, 0, h, w)

    # 1. Exact/near 1px horizontal or vertical alternating stripes (e.g. fabric/wood weave)
    l1 = _view(rgb_pad, 0, -1, h, w)
    r1 = _view(rgb_pad, 0, 1, h, w)
    l2 = _view(rgb_pad, 0, -2, h, w)
    r2 = _view(rgb_pad, 0, 2, h, w)
    u1 = _view(rgb_pad, -1, 0, h, w)
    d1 = _view(rgb_pad, 1, 0, h, w)
    u2 = _view(rgb_pad, -2, 0, h, w)
    d2 = _view(rgb_pad, 2, 0, h, w)

    diff_h = np.minimum(_norm_inf(c - l1), _norm_inf(c - r1))
    stripe_h = (
        (diff_h >= 12.0)
        & (_norm_inf(l1 - r1) <= np.maximum(8.0, diff_h * 0.35))
        & (
            (_norm_inf(c - l2) <= np.maximum(8.0, diff_h * 0.35))
            | (_norm_inf(c - r2) <= np.maximum(8.0, diff_h * 0.35))
        )
    )
    diff_v = np.minimum(_norm_inf(c - u1), _norm_inf(c - d1))
    stripe_v = (
        (diff_v >= 12.0)
        & (_norm_inf(u1 - d1) <= np.maximum(8.0, diff_v * 0.35))
        & (
            (_norm_inf(c - u2) <= np.maximum(8.0, diff_v * 0.35))
            | (_norm_inf(c - d2) <= np.maximum(8.0, diff_v * 0.35))
        )
    )

    # Require continuation along at least one parallel row/col or alternating pair
    # so a genuine 1px dark outline does NOT trigger stripe_h/stripe_v falsely.
    stripe_h &= (
        (_norm_inf(l2 - c) <= np.maximum(8.0, diff_h * 0.35))
        & (_norm_inf(r2 - c) <= np.maximum(8.0, diff_h * 0.35))
    )
    stripe_v &= (
        (_norm_inf(u2 - c) <= np.maximum(8.0, diff_v * 0.35))
        & (_norm_inf(d2 - c) <= np.maximum(8.0, diff_v * 0.35))
    )

    # 2. Checkerboard / 2D Bayer alternating neighbors (center matches diags, ortho match each other)
    ul = _view(rgb_pad, -1, -1, h, w)
    ur = _view(rgb_pad, -1, 1, h, w)
    dl = _view(rgb_pad, 1, -1, h, w)
    dr = _view(rgb_pad, 1, 1, h, w)
    ortho_spread = np.maximum(
        np.maximum(_norm_inf(l1 - r1), _norm_inf(u1 - d1)),
        np.maximum(_norm_inf(l1 - u1), _norm_inf(r1 - d1)),
    )
    diag_match = (
        (_norm_inf(c - ul) <= 10.0)
        + (_norm_inf(c - ur) <= 10.0)
        + (_norm_inf(c - dl) <= 10.0)
        + (_norm_inf(c - dr) <= 10.0)
    )
    checker = (diff_h >= 12.0) & (diff_v >= 12.0) & (ortho_spread <= np.maximum(10.0, np.minimum(diff_h, diff_v) * 0.45)) & (diag_match >= 2)

    # 3. General 1px stipple / Bayer 4x4 sparse dot (differs from >=3 ortho neighbors that match each other)
    ortho_vals = [l1, r1, u1, d1]
    med_o = np.median(np.stack(ortho_vals, axis=0), axis=0)
    close_to_med = sum((_norm_inf(o - med_o) <= 14.0).astype(np.uint8) for o in ortho_vals)
    far_from_c = _norm_inf(c - med_o) >= 14.0
    stipple = (close_to_med >= 3) & far_from_c

    # Also protect direct 1px neighbors of strong 2-tone Bayer/checker cells (so rim of dither ramp isn't snapped)
    core = op & (checker | stripe_h | stripe_v)
    dither_pad = np.zeros((h + 2 * _PAD, w + 2 * _PAD), dtype=bool)
    dither_pad[_PAD:_PAD + h, _PAD:_PAD + w] = core
    near_core = core.copy()
    for ny, nx in _ORTHO:
        near_core |= _view(dither_pad, ny, nx, h, w)

    # For stipple, protect pixels where a Bayer-like 3x3 has >=2 distinct stipple/checker hits
    stip_pad = np.zeros((h + 2 * _PAD, w + 2 * _PAD), dtype=bool)
    stip_pad[_PAD:_PAD + h, _PAD:_PAD + w] = stipple & op
    stip_cnt = np.zeros((h, w), dtype=np.uint8)
    for ny in (-1, 0, 1):
        for nx in (-1, 0, 1):
            stip_cnt += _view(stip_pad, ny, nx, h, w)
    # Protect stipple only where local pattern is repetitive texture (not a single isolated blur notch)
    bayer_like = (stipple & op) | (stip_cnt >= 2)
    return near_core | bayer_like


def _pair_close(a1: np.ndarray, b1: np.ndarray, a2: np.ndarray, b2: np.ndarray, tol: float = 28.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (same_polarity_close, swapped_polarity_close) between two endpoint pairs."""
    same = (_norm_inf(a1 - a2) <= tol) & (_norm_inf(b1 - b2) <= tol)
    swap = (_norm_inf(a1 - b2) <= tol) & (_norm_inf(b1 - a2) <= tol)
    return same, swap


def _component_bucket_8(mask: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy 8-connected component size bucket: 0 (off), 1 (lone), 2 (pair), 3 (3+)."""
    h, w = mask.shape
    if not mask.any():
        return np.zeros((h, w), dtype=np.uint8)
    pad = np.pad(mask, ((1, 1), (1, 1)), mode='constant', constant_values=False)
    cnt = np.zeros((h, w), dtype=np.uint8)
    for oy, ox in _EIGHT:
        cnt += pad[1 + oy:1 + oy + h, 1 + ox:1 + ox + w]
    size1 = mask & (cnt == 0)
    # A pixel belongs to a 2-pixel component iff it has exactly 1 active 8-neighbor
    # and that neighbor also has exactly 1 active 8-neighbor.
    deg1 = mask & (cnt == 1)
    d1_pad = np.pad(deg1, ((1, 1), (1, 1)), mode='constant', constant_values=False)
    has_d1_nbr = np.zeros((h, w), dtype=bool)
    for oy, ox in _EIGHT:
        has_d1_nbr |= d1_pad[1 + oy:1 + oy + h, 1 + ox:1 + ox + w]
    size2 = deg1 & has_d1_nbr
    out = np.where(mask, 3, 0).astype(np.uint8)
    out[size2] = 2
    out[size1] = 1
    return out


def _detect_global_uniform_bevel(rgb_pad: np.ndarray, op_pad: np.ndarray, h: int, w: int) -> np.ndarray:
    """Protect strictly uniform straight 1px intentional midtone bevels (conservative mode).

    Checked globally across H and V orientations so diagonal candidate passes cannot bypass it.
    A genuine hand-drawn 1px bevel between two solid plates is RGB-identical across >= 5
    consecutive pixels with identical solid plates on both sides.
    """
    c = _view(rgb_pad, 0, 0, h, w)
    op = _view(op_pad, 0, 0, h, w)
    bevel = np.zeros((h, w), dtype=bool)
    for (dy, dx), (ty, tx) in (((0, 1), (1, 0)), ((1, 0), (0, 1))):
        a = _view(rgb_pad, -dy, -dx, h, w)
        b = _view(rgb_pad, dy, dx, h, w)
        vec = b - a
        contrast = _norm_inf(vec)
        den = np.maximum((vec * vec).sum(-1), 1e-6)
        t = ((c - a) * vec).sum(-1) / den
        res = _norm_inf(c - (a + t[..., None] * vec))
        mid = op & (contrast >= 24.0) & (np.abs(t - 0.5) <= 0.14) & (res <= np.maximum(3.5, contrast * 0.08))
        # Also verify a 5-pixel contiguous uniform run (checking sliding windows containing pixel).
        unit = mid.copy()
        for k in (-1, 1):
            unit &= _norm_inf(c - _view(rgb_pad, ty * k, tx * k, h, w)) == 0
            unit &= _norm_inf(a - _view(rgb_pad, -dy + ty * k, -dx + tx * k, h, w)) == 0
            unit &= _norm_inf(b - _view(rgb_pad, dy + ty * k, dx + tx * k, h, w)) == 0
        # 5-pixel uniform run means at least 1 pixel in [p-1..p+1] has centered 3-run & outer match
        unit_ext = unit.copy()
        for k in (-2, 2):
            unit_ext &= _norm_inf(c - _view(rgb_pad, ty * k, tx * k, h, w)) == 0
            unit_ext &= _norm_inf(a - _view(rgb_pad, -dy + ty * k, -dx + tx * k, h, w)) == 0
            unit_ext &= _norm_inf(b - _view(rgb_pad, dy + ty * k, dx + tx * k, h, w)) == 0
        # Dilate confirmed run centers +/-2 along the bevel tangent to also protect its endpoints.
        up = np.pad(unit_ext, ((_PAD, _PAD), (_PAD, _PAD)), mode='constant', constant_values=False)
        for k in (-2, -1, 0, 1, 2):
            bevel |= _view(up, ty * k, tx * k, h, w) & mid
    return bevel


def _midtone_contour_guard(raw, chosen, endpoint_a, endpoint_b, t, choice_b, mask, *, strong=False):
    """Veto large snaps across an existing intermediate color region at a junction.

    Require source support for the current tone, no orthogonal source support
    for the proposed endpoint, and a substantial (not tiny) ambiguous change.
    A diagonal or distant endpoint alone cannot annex a locally backed tone.
    """
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    rgb = raw[..., :3].astype(np.float32)
    target = chosen.astype(np.float32)
    contrast = _norm_inf(endpoint_a.astype(np.float32) - endpoint_b.astype(np.float32))
    delta = _norm_inf(target - rgb)
    confidence = np.where(choice_b, t, 1.0 - t)
    h, w = mask.shape
    p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode='edge')
    opaque = raw[..., 3] == 255
    op = np.pad(opaque, ((1, 1), (1, 1)), constant_values=False)
    mid, mid_ortho, target_ortho = (np.zeros(mask.shape, dtype=np.uint8) for _ in range(3))
    for dy, dx in _EIGHT:
        neighbor = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        valid = op[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        near_mid = valid & (_norm_inf(neighbor - rgb) <= np.maximum(8.0, contrast * 0.11))
        mid += near_mid
        if not (dy and dx):
            mid_ortho += near_mid
            target_ortho += valid & (_norm_inf(neighbor - target) <= np.maximum(8.0, contrast * 0.16))
    guard = (mask & opaque & (delta >= np.maximum(20.0 if strong else 16.0, contrast * 0.22))
             & (confidence <= (0.70 if strong else 0.78))
             & (mid >= (3 if strong else 2)) & (mid_ortho >= 1) & (target_ortho == 0))
    if strong:
        return guard
    # Conservative: a coherent near-uniform H/V tone run is evidence of a
    # genuine strip, even when it touches a darker or brighter region.
    # Preserve a narrow run of >=4 cells against a moderate color jump.
    # At multi-tonal junctions, veto large leaps if the source has sustained
    # intermediate tones or a shorter (>=3 cell) tone run.
    pp = np.pad(rgb, ((3, 3), (3, 3), (0, 0)), mode='edge')
    oo = np.pad(opaque, ((3, 3), (3, 3)), constant_values=False)
    endpoint_delta = endpoint_a.astype(np.float32) - endpoint_b.astype(np.float32)
    # This stricter protection is for tonal edges, not distinct hue boundaries.
    # A large opponent-channel change is evidence of two different materials.
    tonal = ((np.min(endpoint_delta, axis=-1) >= 0) | (np.max(endpoint_delta, axis=-1) <= 0))
    tonal &= np.min(np.abs(endpoint_delta), axis=-1) >= contrast * 0.55
    sy, sx = np.nonzero(mask & ~guard & opaque & tonal)
    if not len(sy):
        return guard
    cur = rgb[sy, sx]
    cc = contrast[sy, sx]
    dd = delta[sy, sx]
    cf = confidence[sy, sx]
    lim = np.maximum(5.0, cc * 0.055)

    def close(dy, dx):
        ny, nx = sy + dy + 3, sx + dx + 3
        return oo[ny, nx] & (_norm_inf(pp[ny, nx] - cur) <= lim)

    run3 = np.zeros(len(sy), dtype=bool)
    run4 = run3.copy()
    for dy, dx in ((0, 1), (1, 0)):
        l1, l2, l3 = (close(-i * dy, -i * dx) for i in (1, 2, 3))
        r1, r2, r3 = (close(i * dy, i * dx) for i in (1, 2, 3))
        run3 |= (l1 & r1) | (l1 & l2) | (r1 & r2)
        run4 |= (l1 & l2 & l3) | (r1 & r2 & r3) | (l1 & r1 & (l2 | r2))
    line = run4 & (cf <= 0.88) & (dd >= np.maximum(10.0, cc * 0.12)) & (dd <= 35.0)
    major = (cc >= 95.0) & (dd >= np.maximum(30.0, cc * 0.23)) & (cf <= 0.78) & ~line
    junction = major & run3
    ix = np.nonzero(major & ~run3)[0]
    if len(ix):
        yy, xx = sy[ix], sx[ix]
        dest = target[yy, xx]
        aa = endpoint_a[yy, xx].astype(np.float32)
        bb = endpoint_b[yy, xx].astype(np.float32)
        other = np.where(choice_b[yy, xx, None], aa, bb)
        vec = dest - other
        den = np.maximum((vec * vec).sum(-1), 1e-6)
        counts = np.zeros((5, len(ix)), dtype=np.uint8)
        levels = (0.12, 0.28, 0.44, 0.60, 0.76)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                ny, nx = yy + dy + 3, xx + dx + 3
                q = pp[ny, nx]
                tproj = ((q - other) * vec).sum(-1) / den
                valid = oo[ny, nx]
                for k, lo in enumerate(levels):
                    counts[k] += valid & (tproj >= lo) & (tproj < lo + 0.15)
        junction[ix] |= ((counts >= 2).sum(0) >= 3)
    proposed = np.nonzero(line | junction)[0]
    if len(proposed):
        # Do not mistake a true two-color blur band for an intentional strip.
        # A locally planar two-color transition has high projected position
        # correlation, stays between both plateaus, and low RGB residual.
        yy, xx = sy[proposed], sx[proposed]
        aa = endpoint_a[yy, xx].astype(np.float32)
        bb = endpoint_b[yy, xx].astype(np.float32)
        vec = bb - aa
        den = np.maximum((vec * vec).sum(-1), 1e-6)
        ts, rs, colors = [], [], []
        valid = np.ones(len(proposed), dtype=bool)
        offsets = [(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)]
        for dy, dx in offsets:
            ny, nx = yy + dy + 3, xx + dx + 3
            q = pp[ny, nx]
            valid &= oo[ny, nx]
            tp = ((q - aa) * vec).sum(-1) / den
            ts.append(tp)
            colors.append(q)
            rs.append(_norm_inf(q - (aa + tp[:, None] * vec)))
        tv, rv = np.stack(ts), np.stack(rs)
        dy, dx = np.asarray(offsets, dtype=np.float32).T
        centered = tv - tv.mean(0)
        var = np.maximum((centered * centered).sum(0), 1e-6)
        r2 = (((tv * dx[:, None]).sum(0) ** 2) / (dx * dx).sum()
              + ((tv * dy[:, None]).sum(0) ** 2) / (dy * dy).sum()) / var
        outside = ((tv < -0.10) | (tv > 1.10)).sum(0)
        nonplanar = (r2 < 0.79) | (outside >= 2) | ((r2 < 0.845) & (np.median(rv, axis=0) >= 0.5))
        patch = np.stack(colors).reshape(5, 5, len(proposed), 3)
        variation_x = _norm_inf(np.diff(patch, axis=1)).mean(axis=(0, 1))
        variation_y = _norm_inf(np.diff(patch, axis=0)).mean(axis=(0, 1))
        # A clean axis-aligned edge can have noise but not independent texture
        # in both directions; retain its original Deblend treatment.
        texture = np.minimum(variation_x, variation_y) > np.maximum(6.0, cc[proposed] * 0.04)
        guard[yy, xx] |= valid & nonplanar & texture
    return guard


def _analyze_frame(im: Image.Image, profile: str, *, _bbox_cropped: bool = False, protect_manual_aa: bool = False) -> dict:
    """Run spatial detection + contour/staircase resolution on a single RGBA frame."""
    if profile not in ('conservative', 'strong'):
        raise ValueError('Invalid Deblend profile')
    strong = profile == 'strong'
    raw = np.array(im.convert('RGBA'), dtype=np.uint8)
    h, w = raw.shape[:2]
    # Fast opaque-bbox crop skips transparent sprite margins (3-4x speedup on characters).
    if not _bbox_cropped:
        bb = opaque_bbox(raw, pad=_PAD + 2, min_alpha=255)
        if bb is None:
            empty_b = np.zeros((h, w), dtype=bool)
            empty_f = np.zeros((h, w), dtype=np.float32)
            empty_u8 = np.zeros((h, w, 3), dtype=np.uint8)
            return dict(out=raw, raw=raw, mask=empty_b, score=empty_f, t=empty_f,
                        choice_b=empty_b, a_u8=empty_u8, b_u8=empty_u8,
                        dir_idx=np.full((h, w), -1, dtype=np.int8), stair_adj=0, orphan_adj=0, manual_aa_protected=0)
        y0, y1, x0, x1 = bb
        if (y1 - y0) * (x1 - x0) < 0.80 * h * w:
            sub = _analyze_frame(Image.fromarray(raw[y0:y1, x0:x1]), profile, _bbox_cropped=True, protect_manual_aa=protect_manual_aa)
            out = raw.copy()
            mask = np.zeros((h, w), dtype=bool)
            score = np.zeros((h, w), dtype=np.float32)
            t = np.zeros((h, w), dtype=np.float32)
            choice_b = np.zeros((h, w), dtype=bool)
            a_u8 = np.zeros((h, w, 3), dtype=np.uint8)
            b_u8 = np.zeros((h, w, 3), dtype=np.uint8)
            dir_idx = np.full((h, w), -1, dtype=np.int8)
            out[y0:y1, x0:x1] = sub['out']
            mask[y0:y1, x0:x1] = sub['mask']
            score[y0:y1, x0:x1] = sub['score']
            t[y0:y1, x0:x1] = sub['t']
            choice_b[y0:y1, x0:x1] = sub['choice_b']
            a_u8[y0:y1, x0:x1] = sub['a_u8']
            b_u8[y0:y1, x0:x1] = sub['b_u8']
            dir_idx[y0:y1, x0:x1] = sub['dir_idx']
            return dict(out=out, raw=raw, mask=mask, score=score, t=t, choice_b=choice_b,
                        a_u8=a_u8, b_u8=b_u8, dir_idx=dir_idx,
                        stair_adj=sub['stair_adj'], orphan_adj=sub['orphan_adj'],
                        manual_aa_protected=sub.get('manual_aa_protected', 0),
                        midtone_protected=sub.get('midtone_protected', 0))
    if h < 9 or w < 9:
        empty_b = np.zeros((h, w), dtype=bool)
        empty_f = np.zeros((h, w), dtype=np.float32)
        empty_u8 = np.zeros((h, w, 3), dtype=np.uint8)
        return dict(
            out=raw,
            raw=raw,
            mask=empty_b,
            score=empty_f,
            t=empty_f,
            choice_b=empty_b,
            a_u8=empty_u8,
            b_u8=empty_u8,
            dir_idx=np.full((h, w), -1, dtype=np.int8),
            stair_adj=0,
            orphan_adj=0,
        )

    rgb_u8 = raw[..., :3]
    rgb = rgb_u8.astype(np.float32)
    opaque = raw[..., 3] == 255
    lin = srgb_to_lin(rgb_u8)
    lab = _oklab_from_lin(lin) * 100.0

    rgb_pad = np.pad(rgb, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
    u8_pad = np.pad(rgb_u8, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
    lin_pad = np.pad(lin, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
    lab_pad = np.pad(lab, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
    op_pad = np.pad(opaque, ((_PAD, _PAD), (_PAD, _PAD)), mode='constant', constant_values=False)

    # Global per-pixel anti-dither / anti-stipple / anti-weave mask (plus uniform bevels in conservative).
    dither_guard = _detect_dither(rgb_pad, op_pad, h, w)
    bevel_guard = _detect_global_uniform_bevel(rgb_pad, op_pad, h, w) if not strong else np.zeros((h, w), dtype=bool)

    # Best candidate buffers across all axes and spans.
    best_score = np.zeros((h, w), dtype=np.float32)
    best_ok = np.zeros((h, w), dtype=bool)
    best_t = np.zeros((h, w), dtype=np.float32)
    best_a = np.zeros((h, w, 3), dtype=np.float32)
    best_b = np.zeros((h, w, 3), dtype=np.float32)
    best_a_u8 = np.zeros((h, w, 3), dtype=np.uint8)
    best_b_u8 = np.zeros((h, w, 3), dtype=np.uint8)
    best_dir = np.full((h, w), -1, dtype=np.int8)
    best_span = np.zeros((h, w, 2), dtype=np.int8)
    best_res = np.zeros((h, w), dtype=np.float32)
    best_contrast = np.zeros((h, w), dtype=np.float32)
    best_plat_solid = np.zeros((h, w), dtype=bool)

    ok_pad = np.zeros((h + 2 * _PAD, w + 2 * _PAD), dtype=bool)

    # Thresholds calibrated for crisp edge recovery without posterizing shading/gradients.
    c_hard = 20.0 if strong else 30.0
    c_perc_floor = 15.0 if strong else 20.0
    de_min = 5.0 if strong else 6.8
    t_lo = 0.11 if strong else 0.16
    t_hi = 1.0 - t_lo
    res_abs = 4.6 if strong else 3.2
    res_rel = 0.105 if strong else 0.072
    tol_abs = 7.0 if strong else 5.0
    tol_rel = 0.26 if strong else 0.20
    min_px_change = 4.0 if strong else 6.0

    # Exclude 1px border to keep geometry tightly anchored to observed image interior.
    interior = opaque & (~dither_guard) & (~bevel_guard)
    interior[:1] = False
    interior[-1:] = False
    interior[:, :1] = False
    interior[:, -1:] = False

    # Fast sparse 1D helper for L_inf distance on indexed subsets (huge speedup on 1024x576!).
    def norm1d(x: np.ndarray) -> np.ndarray:
        return np.maximum(np.maximum(np.abs(x[:, 0]), np.abs(x[:, 1])), np.abs(x[:, 2]))

    def lum1d(x: np.ndarray) -> np.ndarray:
        return x[:, 0] * 0.2126 + x[:, 1] * 0.7152 + x[:, 2] * 0.0722

    # Local 4-neighbor minimum variation measures whether endpoints A and B are pure plateaus
    # versus still sitting inside a 2px blur ramp.
    min_nbr_diff = np.full((h, w), 255.0, dtype=np.float32)
    for oy, ox in _ORTHO:
        min_nbr_diff = np.minimum(min_nbr_diff, _norm_inf(rgb - _view(rgb_pad, oy, ox, h, w)))
    min_nbr_pad = np.pad(min_nbr_diff, ((_PAD, _PAD), (_PAD, _PAD)), mode='edge')

    for dir_i, (dy, dx) in enumerate(_AXES):
        primary_t, secondary_t = _tangent_offsets(dy, dx)
        (pt0, pt1) = primary_t

        for s_a, s_b in _SPANS:
            ay, ax = -dy * s_a, -dx * s_a
            by, bx = dy * s_b, dx * s_b
            a_col = _view(rgb_pad, ay, ax, h, w)
            b_col = _view(rgb_pad, by, bx, h, w)
            a_op = _view(op_pad, ay, ax, h, w)
            b_op = _view(op_pad, by, bx, h, w)

            vec = b_col - a_col
            contrast = _norm_inf(vec)
            # Early cheap bound: only compute OKLab delta-E where contrast >= c_perc_floor.
            cand_c = interior & a_op & b_op & (contrast >= c_perc_floor)
            if not cand_c.any():
                continue
            ys_c, xs_c = np.nonzero(cand_c)
            c_v = contrast[ys_c, xs_c]
            need_de = c_v < c_hard
            ok_c = ~need_de
            de_v = np.zeros(len(ys_c), dtype=np.float32)
            if need_de.any():
                yd, xd = ys_c[need_de], xs_c[need_de]
                d_lab = lab_pad[yd + _PAD + by, xd + _PAD + bx] - lab_pad[yd + _PAD + ay, xd + _PAD + ax]
                de_sub = np.sqrt((d_lab * d_lab).sum(-1))
                de_v[need_de] = de_sub
                ok_c[need_de] = de_sub >= de_min
            if not ok_c.any():
                continue

            ys = ys_c[ok_c]
            xs = xs_c[ok_c]
            de_s = de_v[ok_c]
            # Fill de_s for high-contrast pixels lazily via scaled contrast only when scoring (if needed).
            a_s = a_col[ys, xs]
            b_s = b_col[ys, xs]
            c_s = rgb[ys, xs]
            vec_s = vec[ys, xs]
            con_s = c_v[ok_c]

            den_s = np.maximum((vec_s * vec_s).sum(-1), 1e-6)
            t_s = ((c_s - a_s) * vec_s).sum(-1) / den_s
            t_ok = (t_s > t_lo) & (t_s < t_hi)
            if not t_ok.any():
                continue
            ys, xs, a_s, b_s, c_s, vec_s, con_s, den_s, t_s, de_s = (
                ys[t_ok], xs[t_ok], a_s[t_ok], b_s[t_ok], c_s[t_ok],
                vec_s[t_ok], con_s[t_ok], den_s[t_ok], t_s[t_ok], de_s[t_ok],
            )

            # sRGB collinearity residual (sparse 1D!).
            res_s = norm1d(c_s - (a_s + t_s[:, None] * vec_s))
            res_tol_s = np.maximum(res_abs, con_s * res_rel)
            res_ok = res_s <= res_tol_s
            used_lin = np.zeros(len(ys), dtype=bool)

            # Linear-RGB collinearity check ONLY for high-contrast pairs where sRGB & linear diverge.
            lin_check = (~res_ok) & (con_s >= 48.0)
            if lin_check.any():
                ly, lx = ys[lin_check], xs[lin_check]
                al = lin_pad[ly + _PAD + ay, lx + _PAD + ax]
                bl = lin_pad[ly + _PAD + by, lx + _PAD + bx]
                cl = lin[ly, lx]
                vl = bl - al
                denl = np.maximum((vl * vl).sum(-1), 1e-8)
                tl = ((cl - al) * vl).sum(-1) / denl
                mid_srgb = 0.5 * (a_s[lin_check] + b_s[lin_check])
                mid_lin_srgb = _lin_to_srgb_255(0.5 * (al + bl))
                diverges = norm1d(mid_lin_srgb - mid_srgb) >= 8.0
                pred_srgb = _lin_to_srgb_255(al + tl[:, None] * vl)
                res_lin = norm1d(c_s[lin_check] - pred_srgb)
                lin_tol = np.maximum(3.5, con_s[lin_check] * (0.085 if strong else 0.065))
                lin_hit = diverges & (tl > t_lo) & (tl < t_hi) & (res_lin <= lin_tol)
                if lin_hit.any():
                    li = np.nonzero(lin_check)[0][lin_hit]
                    res_ok[li] = True
                    used_lin[li] = True
                    res_s[li] = res_lin[lin_hit]
                    t_s[li] = tl[lin_hit]

            if not res_ok.any():
                continue
            ys, xs, a_s, b_s, c_s, vec_s, con_s, den_s, t_s, res_s, res_tol_s, used_lin, de_s = (
                ys[res_ok], xs[res_ok], a_s[res_ok], b_s[res_ok], c_s[res_ok],
                vec_s[res_ok], con_s[res_ok], den_s[res_ok], t_s[res_ok],
                res_s[res_ok], res_tol_s[res_ok], used_lin[res_ok], de_s[res_ok],
            )

            # Tighter residual multiplier on wider 2px spans to avoid bridging mottled cast shadows
            # (e.g. roof eaves onto textured plaster walls).
            mid_res_mult = 1.22 if strong else 1.05
            mono_ok = np.ones(len(ys), dtype=bool)
            if s_a == 2:
                ma = rgb_pad[ys + _PAD - dy, xs + _PAD - dx]
                ta = ((ma - a_s) * vec_s).sum(-1) / den_s
                ra_mid = norm1d(ma - (a_s + ta[:, None] * vec_s))
                m_a = (ta >= -0.06) & (ta <= t_s + 0.06) & (ta < 0.52) & (ra_mid <= res_tol_s * mid_res_mult)
                lin_ma = used_lin & (~m_a)
                if lin_ma.any():
                    ly, lx = ys[lin_ma], xs[lin_ma]
                    al = lin_pad[ly + _PAD + ay, lx + _PAD + ax]
                    bl = lin_pad[ly + _PAD + by, lx + _PAD + bx]
                    ml = lin_pad[ly + _PAD - dy, lx + _PAD - dx]
                    vl = bl - al
                    tla = ((ml - al) * vl).sum(-1) / np.maximum((vl * vl).sum(-1), 1e-8)
                    rma = norm1d(ma[lin_ma] - _lin_to_srgb_255(al + tla[:, None] * vl))
                    hit_ma = (tla >= -0.06) & (tla <= t_s[lin_ma] + 0.06) & (tla < 0.52) & (rma <= res_tol_s[lin_ma] * mid_res_mult)
                    m_a[np.nonzero(lin_ma)[0][hit_ma]] = True
                m_a &= norm1d(ma - a_s) <= con_s * 0.58
                mono_ok &= m_a
            if s_b == 2:
                mb = rgb_pad[ys + _PAD + dy, xs + _PAD + dx]
                tb = ((mb - a_s) * vec_s).sum(-1) / den_s
                rb_mid = norm1d(mb - (a_s + tb[:, None] * vec_s))
                m_b = (tb <= 1.06) & (tb >= t_s - 0.06) & (tb > 0.48) & (rb_mid <= res_tol_s * mid_res_mult)
                lin_mb = used_lin & (~m_b)
                if lin_mb.any():
                    ly, lx = ys[lin_mb], xs[lin_mb]
                    al = lin_pad[ly + _PAD + ay, lx + _PAD + ax]
                    bl = lin_pad[ly + _PAD + by, lx + _PAD + bx]
                    ml = lin_pad[ly + _PAD + dy, lx + _PAD + dx]
                    vl = bl - al
                    tlb = ((ml - al) * vl).sum(-1) / np.maximum((vl * vl).sum(-1), 1e-8)
                    rmb = norm1d(mb[lin_mb] - _lin_to_srgb_255(al + tlb[:, None] * vl))
                    hit_mb = (tlb <= 1.06) & (tlb >= t_s[lin_mb] - 0.06) & (tlb > 0.48) & (rmb <= res_tol_s[lin_mb] * mid_res_mult)
                    m_b[np.nonzero(lin_mb)[0][hit_mb]] = True
                m_b &= norm1d(mb - b_s) <= con_s * 0.58
                mono_ok &= m_b

            if not mono_ok.any():
                continue
            ys, xs, a_s, b_s, c_s, vec_s, con_s, den_s, t_s, res_s, de_s = (
                ys[mono_ok], xs[mono_ok], a_s[mono_ok], b_s[mono_ok], c_s[mono_ok],
                vec_s[mono_ok], con_s[mono_ok], den_s[mono_ok], t_s[mono_ok], res_s[mono_ok], de_s[mono_ok],
            )

            # Endpoint support (sparse 1D!).
            is_wide = (s_a == 2) or (s_b == 2)
            tol_s = np.maximum(tol_abs, con_s * tol_rel)
            # Wider 2px spans demand cleaner flat plateaus so textured shadows don't turn into jagged teeth.
            solid_tol = tol_s * (0.78 if is_wide else 1.0)
            a_back = rgb_pad[ys + _PAD + ay - dy, xs + _PAD + ax - dx]
            b_back = rgb_pad[ys + _PAD + by + dy, xs + _PAD + bx + dx]
            ra_back = norm1d(a_s - a_back)
            rb_back = norm1d(b_s - b_back)
            a_back_op = op_pad[ys + _PAD + ay - dy, xs + _PAD + ax - dx]
            b_back_op = op_pad[ys + _PAD + by + dy, xs + _PAD + bx + dx]

            ta0 = norm1d(a_s - rgb_pad[ys + _PAD + ay + pt0[0], xs + _PAD + ax + pt0[1]])
            ta1 = norm1d(a_s - rgb_pad[ys + _PAD + ay + pt1[0], xs + _PAD + ax + pt1[1]])
            tb0 = norm1d(b_s - rgb_pad[ys + _PAD + by + pt0[0], xs + _PAD + bx + pt0[1]])
            tb1 = norm1d(b_s - rgb_pad[ys + _PAD + by + pt1[0], xs + _PAD + bx + pt1[1]])
            ta_min = np.minimum(ta0, ta1)
            tb_min = np.minimum(tb0, tb1)

            a_sec_ok = np.zeros(len(ys), dtype=np.uint8)
            b_sec_ok = np.zeros(len(ys), dtype=np.uint8)
            for sty, stx in secondary_t:
                a_sec_ok += (norm1d(a_s - rgb_pad[ys + _PAD + ay + sty, xs + _PAD + ax + stx]) <= solid_tol).astype(np.uint8)
                b_sec_ok += (norm1d(b_s - rgb_pad[ys + _PAD + by + sty, xs + _PAD + bx + stx]) <= solid_tol).astype(np.uint8)
            a_tan_cnt = (ta0 <= solid_tol).astype(np.uint8) + (ta1 <= solid_tol).astype(np.uint8)
            b_tan_cnt = (tb0 <= solid_tol).astype(np.uint8) + (tb1 <= solid_tol).astype(np.uint8)

            a_solid = (ra_back <= solid_tol) & a_back_op & ((ta_min <= solid_tol) | (a_sec_ok >= 1))
            b_solid = (rb_back <= solid_tol) & b_back_op & ((tb_min <= solid_tol) | (b_sec_ok >= 1))
            # On wide spans, also reject wild tangent oscillation on textured walls (e.g. eave shadows).
            if is_wide and not strong:
                a_solid &= (np.minimum(ta0, ta1) <= solid_tol * 0.85) | (a_sec_ok >= 2)
                b_solid &= (np.minimum(tb0, tb1) <= solid_tol * 0.85) | (b_sec_ok >= 2)

            # Thin 1-2px outline/ridge mode: strongly protects dark ink outlines while avoiding
            # choppy expansion of thin bright stone moldings / gold lace highlights!
            lum_a = lum1d(a_s)
            lum_b = lum1d(b_s)
            a_extremum = (((a_s - a_back) * vec_s).sum(-1) <= 0.0) & (ra_back >= con_s * 0.14)
            b_extremum = (((b_s - b_back) * vec_s).sum(-1) >= 0.0) & (rb_back >= con_s * 0.14)
            thin_tol = np.maximum(tol_abs * 0.80, con_s * (0.18 if strong else 0.14))
            a_thin_cont = ((ta0 <= thin_tol) & (ta1 <= thin_tol)) | ((a_tan_cnt >= 1) & (a_sec_ok >= (1 if strong else 2)))
            b_thin_cont = ((tb0 <= thin_tol) & (tb1 <= thin_tol)) | ((b_tan_cnt >= 1) & (b_sec_ok >= (1 if strong else 2)))
            a_thin_c = con_s >= np.where(lum_a <= lum_b, 38.0 if strong else 46.0, 66.0)
            b_thin_c = con_s >= np.where(lum_b <= lum_a, 38.0 if strong else 46.0, 66.0)
            a_thin = a_extremum & a_thin_cont & a_thin_c & (res_s <= np.minimum(3.2 if strong else 2.6, con_s * (0.075 if strong else 0.055)))
            b_thin = b_extremum & b_thin_cont & b_thin_c & (res_s <= np.minimum(3.2 if strong else 2.6, con_s * (0.075 if strong else 0.055)))
            if not strong:
                # In conservative mode, thin highlights stay intact; only dark ink outlines trigger thin mode.
                a_thin &= lum_a < lum_b
                b_thin &= lum_b < lum_a

            a_ok = a_solid | a_thin
            b_ok = b_solid | b_thin
            both_thin = (~a_solid) & (~b_solid)
            sup_ok = a_ok & b_ok & ((~both_thin) if not strong else ((~both_thin) | (con_s >= 64.0)))
            if not sup_ok.any():
                continue

            ys, xs, a_s, b_s, c_s, vec_s, con_s, den_s, t_s, res_s, de_s = (
                ys[sup_ok], xs[sup_ok], a_s[sup_ok], b_s[sup_ok], c_s[sup_ok],
                vec_s[sup_ok], con_s[sup_ok], den_s[sup_ok], t_s[sup_ok], res_s[sup_ok], de_s[sup_ok],
            )
            ra_back, rb_back = ra_back[sup_ok], rb_back[sup_ok]
            a_solid, b_solid = a_solid[sup_ok], b_solid[sup_ok]
            a_back, b_back = a_back[sup_ok], b_back[sup_ok]

            # Sparse sustained-ramp rejection (exact same 7-point math, 15x faster!).
            inv_den = 1.0 / den_s
            a1 = rgb_pad[ys + _PAD + ay - dy, xs + _PAD + ax - dx]
            a2 = rgb_pad[ys + _PAD + ay - 2 * dy, xs + _PAD + ax - 2 * dx]
            b1 = rgb_pad[ys + _PAD + by + dy, xs + _PAD + bx + dx]
            b2 = rgb_pad[ys + _PAD + by + 2 * dy, xs + _PAD + bx + 2 * dx]
            da1 = ((a_s - a1) * vec_s).sum(-1) * inv_den
            da2 = ((a1 - a2) * vec_s).sum(-1) * inv_den
            db1 = ((b1 - b_s) * vec_s).sum(-1) * inv_den
            db2 = ((b2 - b1) * vec_s).sum(-1) * inv_den
            unit = 1.0 / float(s_a + s_b)
            min_outer = (0.22 if strong else 0.16) * unit
            both_keep_rising = (da1 >= min_outer * 2.1) & (db1 >= min_outer * 2.1)
            wide_ramp = (
                (da1 >= 0.08) & (db1 >= 0.08) & (da2 >= 0.05) & (db2 >= 0.05)
                & ((da1 + da2) >= (0.34 if strong else 0.26))
                & ((db1 + db2) >= (0.34 if strong else 0.26))
            )
            a3 = rgb_pad[ys + _PAD + ay - 3 * dy, xs + _PAD + ax - 3 * dx] if (s_a + 3) <= _PAD else a2
            b3 = rgb_pad[ys + _PAD + by + 3 * dy, xs + _PAD + bx + 3 * dx] if (s_b + 3) <= _PAD else b2
            da3 = ((a2 - a3) * vec_s).sum(-1) * inv_den
            db3 = ((b3 - b2) * vec_s).sum(-1) * inv_den
            slope_a_ok = (da1 > 0.10) & (da2 > 0.08) & (np.abs(da1 - da2) <= 0.60 * np.maximum(da1, da2))
            slope_b_ok = (db1 > 0.10) & (db2 > 0.08) & (np.abs(db1 - db2) <= 0.60 * np.maximum(db1, db2))
            three_a = slope_a_ok & (da3 > 0.06) & (np.abs(da2 - da3) <= 0.65 * np.maximum(da2, da3))
            three_b = slope_b_ok & (db3 > 0.06) & (np.abs(db2 - db3) <= 0.65 * np.maximum(db2, db3))
            one_side_ramp = (slope_a_ok & (db1 > 0.05)) | (slope_b_ok & (da1 > 0.05)) | three_a | three_b
            not_noise = (np.minimum(np.abs(da1), np.abs(db1)) * con_s >= 2.2) | ((da1 + da2) * con_s >= 5.0) | ((db1 + db2) * con_s >= 5.0)
            c_mid_a = ((c_s - a_s) * vec_s).sum(-1) * inv_den
            c_mid_b = ((b_s - c_s) * vec_s).sum(-1) * inv_den
            ramp = not_noise & (da1 >= -0.02) & (db1 >= -0.02) & (c_mid_a >= -0.05) & (c_mid_b >= -0.05) & (
                ((da1 > 0.0) & (db1 > 0.0) & (both_keep_rising | wide_ramp))
                | one_side_ramp
                | ((con_s <= 48.0) & (da1 >= 0.22) & (db1 >= 0.22) & (np.maximum(norm1d(a1 - a_s), 1e-3) > 2.5) & (np.maximum(norm1d(b1 - b_s), 1e-3) > 2.5))
            )
            keep_r = ~ramp
            if not keep_r.any():
                continue

            ys, xs, a_s, b_s, con_s, t_s, res_s, de_s = (
                ys[keep_r], xs[keep_r], a_s[keep_r], b_s[keep_r], con_s[keep_r], t_s[keep_r], res_s[keep_r], de_s[keep_r],
            )
            ra_back, rb_back = ra_back[keep_r], rb_back[keep_r]
            a_solid, b_solid = a_solid[keep_r], b_solid[keep_r]

            # Symmetric tangent connectivity bonus via sparse ok_pad lookup.
            ok_pad[_PAD:_PAD + h, _PAD:_PAD + w] = False
            ok_pad[ys + _PAD, xs + _PAD] = True
            p_conn = np.zeros(len(ys), dtype=bool)
            for ty, tx in primary_t:
                p_conn |= ok_pad[ys + _PAD + ty, xs + _PAD + tx]
            s_conn = p_conn.copy()
            for ty, tx in secondary_t:
                s_conn |= ok_pad[ys + _PAD + ty, xs + _PAD + tx]

            # Scoring: favor pure flat endpoints, perceptual contrast, low residual, tangent support.
            a_flat = np.minimum(ra_back, min_nbr_pad[ys + _PAD + ay, xs + _PAD + ax])
            b_flat = np.minimum(rb_back, min_nbr_pad[ys + _PAD + by, xs + _PAD + bx])
            purity = 1.0 / (1.0 + 1.8 * ((a_flat + b_flat) / np.maximum(con_s, 1.0)))
            span_len = 0.5 * float(s_a + s_b)
            span_pen = span_len ** (0.35 if (s_a + s_b) <= 3 else 0.50)
            eff_contrast = np.maximum(con_s, de_s * 3.8)
            conn_mult = np.where(p_conn, 1.28, np.where(s_conn, 1.15, 0.85))
            solid_mult = np.where(a_solid & b_solid, 1.12, 1.0)
            sc = ((eff_contrast / (res_s + 2.8)) * purity * conn_mult * solid_mult / span_pen).astype(np.float32)

            if (s_a, s_b) == (1, 1):
                a_sloping = (ra_back > np.maximum(6.0, con_s * 0.25)) & a_solid
                b_sloping = (rb_back > np.maximum(6.0, con_s * 0.25)) & b_solid
                sc = np.where(a_sloping | b_sloping, sc * 0.62, sc)

            take = sc > best_score[ys, xs]
            if take.any():
                ty, tx = ys[take], xs[take]
                best_score[ty, tx] = sc[take]
                best_ok[ty, tx] = True
                best_t[ty, tx] = t_s[take]
                best_a[ty, tx] = a_s[take]
                best_b[ty, tx] = b_s[take]
                best_a_u8[ty, tx] = u8_pad[ty + _PAD + ay, tx + _PAD + ax]
                best_b_u8[ty, tx] = u8_pad[ty + _PAD + by, tx + _PAD + bx]
                best_dir[ty, tx] = dir_i
                best_span[ty, tx, 0] = s_a
                best_span[ty, tx, 1] = s_b
                best_res[ty, tx] = res_s[take]
                best_contrast[ty, tx] = con_s[take]
                best_plat_solid[ty, tx] = a_solid[take] & b_solid[take]

    # --- Cross-axis compatible connectivity & island rejection ---
    # Fixes shattering along curved arches and 2:1 diagonal staircases where adjacent edge pixels
    # win on different normal directions!
    if best_ok.any():
        comp_sizes = _component_bucket_8(best_ok)
        # Count compatible-color 8-neighbors (same or swapped A/B pair within tolerance).
        compat_cnt = np.zeros((h, w), dtype=np.uint8)
        best_ok_pad = np.pad(best_ok, ((_PAD, _PAD), (_PAD, _PAD)), mode='constant', constant_values=False)
        best_a_pad = np.pad(best_a, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
        best_b_pad = np.pad(best_b, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
        tol_pair = np.maximum(22.0, best_contrast * 0.46)
        ys, xs = np.nonzero(best_ok)
        ap = best_a[ys, xs]
        bp = best_b[ys, xs]
        tp = tol_pair[ys, xs]
        cnt = np.zeros(len(ys), dtype=np.uint8)
        for oy, ox in _EIGHT:
            ny = ys + _PAD + oy
            nx = xs + _PAD + ox
            nm = best_ok_pad[ny, nx]
            if not nm.any():
                continue
            aq = best_a_pad[ny, nx]
            bq = best_b_pad[ny, nx]
            same = (_norm_inf(ap - aq) <= tp) & (_norm_inf(bp - bq) <= tp)
            swap = (_norm_inf(ap - bq) <= tp) & (_norm_inf(bp - aq) <= tp)
            cnt += (nm & (same | swap)).astype(np.uint8)
        compat_cnt[ys, xs] = cnt

        if not strong:
            # Conservative: require genuine edge continuation (2+ compatible edge neighbors or solid 3+ run)
            keep = best_ok & ((compat_cnt >= 1) | ((comp_sizes >= 3) & best_plat_solid & (best_contrast >= 48.0)))
            tiny_weak = (comp_sizes == 2) & (best_contrast < 44.0) & (best_res > 2.0)
            keep &= ~tiny_weak
            # Reject barely-connected tiny low-contrast specks inside noisy textured surfaces.
            weak_edge = (compat_cnt == 1) & (best_contrast < 36.0) & (best_res > 2.2)
            keep &= ~weak_edge
        else:
            # Strong: reject lone isolated noise dots (size == 1) unless unmistakably high-contrast,
            # clean residual, and solidly backed on both plateaus (e.g. a real 1px corner notch).
            lone_ok = (
                best_plat_solid
                & (best_contrast >= 44.0)
                & (best_res <= 2.4)
                & (best_t >= 0.18)
                & (best_t <= 0.82)
            )
            keep = best_ok & ((compat_cnt >= 1) | (comp_sizes >= 3) | lone_ok)
        best_ok = keep

        # Optional deliberate manual-AA corner guard (1-2 px short tapering midtone tucked strictly inside an H/V step corner).
        if protect_manual_aa and best_ok.any():
            aa_guard = np.zeros((h, w), dtype=bool)
            ok_pad_g = np.pad(best_ok, ((1, 1), (1, 1)), mode='constant', constant_values=False)
            rgb_pad_g = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode='edge')
            gy_i, gx_i = np.nonzero(best_ok)
            for y, x in zip(gy_i.tolist(), gx_i.tolist()):
                if int(comp_sizes[y, x]) > 2 or float(best_res[y, x]) > 4.5:
                    continue
                if not (0.20 <= float(best_t[y, x]) <= 0.80):
                    continue
                ca = best_a[y, x]
                cb = best_b[y, x]
                tol_c = max(14.0, float(best_contrast[y, x]) * 0.30)

                def near_c(ny, nx, col):
                    return float(np.max(np.abs(rgb_pad_g[ny + 1, nx + 1] - col))) <= tol_c

                # Check 4 concave corner quadrants: A along one orthogonal arm, B along the perpendicular arm,
                # and the neighboring straight arm cells are CLEAN (not part of a continuous blur halo!).
                corner_hit = False
                for sy_s in (-1, 1):
                    for sx_s in (-1, 1):
                        # Arms inside corner: (y + sy_s, x) == A and (y, x + sx_s) == B (or swapped)
                        # Opposite outer diagonal (y - sy_s, x - sx_s) belongs to background/foreground plateau, not blended halo.
                        a_v = near_c(y + sy_s, x, ca) and near_c(y, x + sx_s, cb)
                        b_v = near_c(y + sy_s, x, cb) and near_c(y, x + sx_s, ca)
                        if (a_v or b_v):
                            clean_arms = (not ok_pad_g[y + sy_s + 1, x + 1]) and (not ok_pad_g[y + 1, x + sx_s + 1])
                            clean_opp = (not ok_pad_g[y - sy_s + 1, x + 1]) or (not ok_pad_g[y + 1, x - sx_s + 1])
                            if clean_arms and clean_opp:
                                corner_hit = True
                                break
                    if corner_hit:
                        break
                if corner_hit:
                    aa_guard[y, x] = True
            manual_aa_protected = int(aa_guard.sum())
            best_ok &= ~aa_guard
        else:
            manual_aa_protected = 0
    else:
        manual_aa_protected = 0

    # --- Spatial Decision Field: Tangent Consensus + Monotonicity + Staircase/Orphan Cleanup ---
    choice_b = best_t >= 0.5
    stair_adj = 0
    orphan_adj = 0

    if best_ok.any():
        v = best_t.copy()
        ok_pad = np.pad(best_ok, ((_PAD, _PAD), (_PAD, _PAD)), mode='constant', constant_values=False)
        a_pad = np.pad(best_a, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
        b_pad = np.pad(best_b, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
        ys, xs = np.nonzero(best_ok)
        ap = best_a[ys, xs]
        bp = best_b[ys, xs]
        t0 = best_t[ys, xs]
        dir_p = best_dir[ys, xs]
        tol_pair = np.maximum(20.0, best_contrast[ys, xs] * 0.42)

        # Precompute compatible neighbors for sparse vectorized relaxation over candidate pixels only.
        # Each entry gives (neighbor_v_aligned, weight) accumulated across 8 neighbors.
        v_pad = np.pad(v, ((_PAD, _PAD), (_PAD, _PAD)), mode='edge')
        for _it in range(2):
            num = np.zeros(len(ys), dtype=np.float32)
            wsum = np.zeros(len(ys), dtype=np.float32)
            for oy, ox in _EIGHT:
                ny = ys + _PAD + oy
                nx = xs + _PAD + ox
                nm = ok_pad[ny, nx]
                if not nm.any():
                    continue
                aq = a_pad[ny, nx]
                bq = b_pad[ny, nx]
                vq = v_pad[ny, nx]
                same = (_norm_inf(ap - aq) <= tol_pair) & (_norm_inf(bp - bq) <= tol_pair)
                swap = (_norm_inf(ap - bq) <= tol_pair) & (_norm_inf(bp - aq) <= tol_pair)
                use = nm & (same | swap)
                if not use.any():
                    continue
                v_aligned = np.where(swap, 1.0 - vq, vq)
                # Weight tangent-aligned neighbors higher than normal-aligned neighbors.
                # For dir_i, dot(offset, normal) == 0 is exact tangent.
                wt = np.full(len(ys), 0.35, dtype=np.float32)
                for di, (ndy, ndx) in enumerate(_AXES):
                    dot = abs(oy * ndy + ox * ndx)
                    if dot == 0:
                        wt = np.where(dir_p == di, 1.0, wt)
                    elif dot == 1 and (oy == 0 or ox == 0):
                        wt = np.where((dir_p == di) & (abs(ndy) + abs(ndx) == 2), 0.72, wt)
                wt = np.where(use, wt, 0.0)
                num += wt * v_aligned
                wsum += wt
            has_nbr = wsum > 0.0
            nbr_mean = np.where(has_nbr, num / np.maximum(wsum, 1e-6), t0)
            # Stronger pull near t=0.5 (ambiguous pixels), gentle anchor for decisive pixels.
            ambiguity = np.clip(1.0 - 2.0 * np.abs(t0 - 0.5) / 0.36, 0.0, 1.0)
            alpha_pull = (0.34 if strong else 0.28) * ambiguity
            new_v = np.where(has_nbr, (1.0 - alpha_pull) * t0 + alpha_pull * nbr_mean, t0)
            v[ys, xs] = new_v
            v_pad[_PAD:_PAD + h, _PAD:_PAD + w] = v

        choice_b = best_ok & (v >= 0.5)

        # Build tentative RGB image (using ONLY original A/B observed colors!).
        work = rgb.copy()
        work[best_ok] = np.where(choice_b[best_ok, None], best_b[best_ok], best_a[best_ok])

        # Normal-direction monotonicity guard: along the same edge pair (A->B), never emit
        # a zebra inversion where inner pixel p snaps to B while p + d snaps to A!
        work_pad = np.pad(work, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
        cb_pad = np.pad(choice_b, ((_PAD, _PAD), (_PAD, _PAD)), mode='constant', constant_values=False)
        for di, (dy, dx) in enumerate(_AXES):
            sel = best_ok & (best_dir == di) & choice_b
            if not sel.any():
                continue
            # Check p + (dy, dx): if also compatible candidate same-polarity and snapped to A
            ny_ok = _view(ok_pad, dy, dx, h, w)
            ny_b = _view(cb_pad, dy, dx, h, w)
            same, _ = _pair_close(best_a, best_b, _view(a_pad, dy, dx, h, w), _view(b_pad, dy, dx, h, w), 24.0)
            inv = sel & ny_ok & same & (~ny_b)
            if inv.any():
                # Resolve to whichever side matches the combined pair bias.
                t_here = best_t[inv]
                t_next = _view(v_pad, dy, dx, h, w)[inv]
                # Keep split monotonic: flip `here` to A if `here` is less strongly B than `next` is A.
                flip_here = (t_here - 0.5) <= (0.5 - t_next)
                iy, ix = np.nonzero(inv)
                choice_b[iy[flip_here], ix[flip_here]] = False
                # For remaining inverted pairs, flip `next` to B.
                ny_f = iy[~flip_here] + dy
                nx_f = ix[~flip_here] + dx
                choice_b[ny_f, nx_f] = True

        # Update tentative RGB after monotonicity enforcement.
        work = rgb.copy()
        work[best_ok] = np.where(choice_b[best_ok, None], best_b[best_ok], best_a[best_ok])

        # --- Orphan-pixel & Redundant L-corner Staircase Cleanup (strictly on ambiguous candidates!) ---
        # CRITICAL: never flip pixels whose raw color strongly favors one plateau (e.g. t=0.28 on a
        # genuine circle curve or 2:1 diagonal step!). Only resolve genuinely ambiguous near-50% pixels.
        bias_max_orphan = 0.21 if strong else 0.16   # t in [0.29..0.71] / [0.34..0.66]
        bias_max_corner = 0.105 if strong else 0.075  # t in [0.395..0.605] / [0.425..0.575]
        cur_bias = np.abs(best_t[ys, xs] - 0.5)
        keep_idx = np.nonzero(cur_bias <= bias_max_orphan)[0]
        if len(keep_idx):
            order = keep_idx[np.argsort(cur_bias[keep_idx], kind='stable')]
            work_l = work.tolist()
            a_l = best_a[ys, xs].tolist()
            b_l = best_b[ys, xs].tolist()
            cb_l = choice_b[ys, xs].tolist()
            ys_l = ys.tolist()
            xs_l = xs.tolist()
            bias_l = cur_bias.tolist()
            con_l = best_contrast[ys, xs].tolist()
            flipped = set()
            for idx in order.tolist():
                y = ys_l[idx]
                x = xs_l[idx]
                b_val = bias_l[idx]
                cur_is_b = cb_l[idx]
                c_cur = b_l[idx] if cur_is_b else a_l[idx]
                c_alt = a_l[idx] if cur_is_b else b_l[idx]
                thr = con_l[idx] * 0.42
                if thr < 14.0:
                    thr = 14.0
                if (
                    (y - 1, x) in flipped or (y + 1, x) in flipped or (y, x - 1) in flipped or (y, x + 1) in flipped
                    or (y - 1, x - 1) in flipped or (y - 1, x + 1) in flipped or (y + 1, x - 1) in flipped or (y + 1, x + 1) in flipped
                ):
                    continue
                cr, cg, cb = c_cur
                ar, ag, ab = c_alt

                def cls(ny: int, nx: int) -> int:
                    if ny < 0 or ny >= h or nx < 0 or nx >= w:
                        return 0
                    pr, pg, pb = work_l[ny][nx]
                    dc = max(abs(pr - cr), abs(pg - cg), abs(pb - cb))
                    da = max(abs(pr - ar), abs(pg - ag), abs(pb - ab))
                    if dc <= thr and dc < da:
                        return 1
                    if da <= thr and da < dc:
                        return -1
                    return 0

                o0, o1, o2, o3 = cls(y, x + 1), cls(y, x - 1), cls(y + 1, x), cls(y - 1, x)
                n_cur = (o0 == 1) + (o1 == 1) + (o2 == 1) + (o3 == 1)
                n_alt = (o0 == -1) + (o1 == -1) + (o2 == -1) + (o3 == -1)
                if n_cur == 0 and n_alt >= 3:
                    d0, d1, d2, d3 = cls(y - 1, x - 1), cls(y + 1, x + 1), cls(y - 1, x + 1), cls(y + 1, x - 1)
                    d_cur_pairs = (d0 == 1 and d1 == 1) or (d2 == 1 and d3 == 1)
                    d_cur_cnt = (d0 == 1) + (d1 == 1) + (d2 == 1) + (d3 == 1)
                    if not d_cur_pairs and d_cur_cnt <= 1:
                        choice_b[y, x] = not cur_is_b
                        work_l[y][x] = c_alt
                        flipped.add((y, x))
                        orphan_adj += 1
                        continue

                if b_val <= bias_max_corner and n_cur == 2 and n_alt >= 2:
                    matched_l = False
                    for ly in (-1, 1):
                        for lx in (-1, 1):
                            if (
                                cls(y + ly, x) == 1
                                and cls(y, x + lx) == 1
                                and cls(y + ly, x + lx) == 1
                                and cls(y - ly, x) == -1
                                and cls(y, x - lx) == -1
                                and cls(y - ly, x - lx) == -1
                            ):
                                cont = (
                                    (cls(y - ly, x + lx) == -1 and cls(y + ly, x + 2 * lx) == 1)
                                    or (cls(y + ly, x - lx) == -1 and cls(y + 2 * ly, x + lx) == 1)
                                )
                                if cont:
                                    matched_l = True
                                    break
                        if matched_l:
                            break
                    if matched_l:
                        choice_b[y, x] = not cur_is_b
                        work_l[y][x] = c_alt
                        flipped.add((y, x))
                        stair_adj += 1

    out = raw.copy()
    midtone_protected = 0
    if best_ok.any():
        chosen_u8 = np.where(choice_b[..., None], best_b_u8, best_a_u8)
        # Skip tiny imperceptible nudges that churn subtle shading without visual edge cleanup.
        delta_ok = _norm_inf(chosen_u8.astype(np.float32) - rgb) >= min_px_change
        best_ok &= delta_ok
        protect = _midtone_contour_guard(raw, chosen_u8, best_a_u8, best_b_u8, best_t,
                                         choice_b, best_ok, strong=strong)
        midtone_protected = int(protect.sum())
        best_ok &= ~protect
        out[best_ok, :3] = chosen_u8[best_ok]

    # Strict invariants: alpha & non-opaque untouched, zero invented colors.
    if not np.array_equal(raw[..., 3], out[..., 3]):
        raise AssertionError('Deblend must preserve alpha')
    return dict(
        out=out,
        raw=raw,
        mask=best_ok,
        score=np.where(best_ok, best_score, 0.0).astype(np.float32),
        t=best_t,
        choice_b=choice_b,
        a_u8=best_a_u8,
        b_u8=best_b_u8,
        dir_idx=best_dir,
        stair_adj=stair_adj,
        orphan_adj=orphan_adj,
        manual_aa_protected=manual_aa_protected,
        midtone_protected=midtone_protected,
    )


def snap_edges(im, profile='conservative', *, protect_manual_aa=False):
    """Apply selective native-pixel edge deblending to a single image.

    Returns (pil_image, changed_mask, score_map) for compatibility with existing callers.
    """
    info = _analyze_frame(im, profile, protect_manual_aa=protect_manual_aa)
    return Image.fromarray(info['out']), info['mask'], info['score']


def _block_match_pair(rgb_src: np.ndarray, op_src: np.ndarray, rgb_ref: np.ndarray, op_ref: np.ndarray,
                      mask_src: np.ndarray, *, radius: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bidirectional-verified 3x3 block match (forward + reverse A<->B consistency) for masked pixels only.

    Returns (dy, dx, valid) mapping masked pixel (y, x) in src to (y + dy, x + dx) in ref.
    Strict photometric, patch-gradient, center-pixel, and reverse-lookup checks prevent ghosting/freezing glints.
    """
    h, w = op_src.shape
    ys, xs = np.nonzero(mask_src)
    best_cost = np.full(len(ys), np.inf, dtype=np.float32)
    best_dy = np.zeros(len(ys), dtype=np.int16)
    best_dx = np.zeros(len(ys), dtype=np.int16)
    if not len(ys):
        return np.zeros((h, w), np.int16), np.zeros((h, w), np.int16), np.zeros((h, w), bool)

    # Pad once for fast 3x3 patch SSD/L_inf.
    ps = np.pad(rgb_src, ((1, 1), (1, 1), (0, 0)), mode='edge')
    pr = np.pad(rgb_ref, ((radius + 1, radius + 1), (radius + 1, radius + 1), (0, 0)), mode='edge')
    opr = np.pad(op_ref, ((radius + 1, radius + 1), (radius + 1, radius + 1)), mode='constant', constant_values=False)

    # Extract 3x3 patch center stats for src (n, 9, 3).
    src_patches = np.stack([ps[ys + 1 + oy, xs + 1 + ox] for oy in (-1, 0, 1) for ox in (-1, 0, 1)], axis=1)
    pad_off = radius + 1
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue  # stationary pixels already handled by phase 1/2
            ry = ys + pad_off + dy
            rx = xs + pad_off + dx
            ok_c = opr[ry, rx]
            if not ok_c.any():
                continue
            ref_patches = np.stack([pr[ry + oy, rx + ox] for oy in (-1, 0, 1) for ox in (-1, 0, 1)], axis=1)
            diff = np.max(np.abs(src_patches - ref_patches), axis=-1)
            mean_d = diff.mean(axis=1)
            max_d = diff.max(axis=1)
            cost = mean_d + 0.35 * (abs(dy) + abs(dx))
            hit = ok_c & (mean_d <= 8.5) & (max_d <= 18.0) & (cost < best_cost)
            if hit.any():
                best_cost[hit] = cost[hit]
                best_dy[hit] = dy
                best_dx[hit] = dx

    valid = np.isfinite(best_cost)
    # Verify patch contrast & tight center match (rejects flat drift and preserves 1-frame glints!).
    if valid.any():
        vy = ys[valid] + best_dy[valid]
        vx = xs[valid] + best_dx[valid]
        bdy = best_dy[valid]
        bdx = best_dx[valid]
        # Require at least one strong gradient inside the 3x3 patch so we don't slide along flat regions.
        vp = src_patches[valid]
        rng = np.max(vp.max(axis=1) - vp.min(axis=1), axis=-1)
        valid_ids = np.nonzero(valid)[0]
        flat = rng < 24.0
        valid[valid_ids[flat]] = False
        # Also verify center pixel diff is tight (preserves 1-frame glints!).
        keep_ids = valid_ids[~flat]
        c_diff = np.max(np.abs(rgb_src[ys[keep_ids], xs[keep_ids]] -
                               rgb_ref[vy[~flat], vx[~flat]]), axis=-1)
        valid[keep_ids[c_diff > 9.0]] = False

        # True reverse lookup consistency check (B -> A must map back within <= 1 px of origin!).
        rev_ids = np.nonzero(valid)[0]
        if len(rev_ids):
            ry_f = ys[rev_ids] + best_dy[rev_ids]
            rx_f = xs[rev_ids] + best_dx[rev_ids]
            r_src_p = np.pad(rgb_src, ((radius + 1, radius + 1), (radius + 1, radius + 1), (0, 0)), mode='edge')
            r_op_s = np.pad(op_src, ((radius + 1, radius + 1), (radius + 1, radius + 1)), mode='constant', constant_values=False)
            ref_center_patches = np.stack(
                [pr[ry_f + pad_off + oy, rx_f + pad_off + ox] for oy in (-1, 0, 1) for ox in (-1, 0, 1)], axis=1
            )
            rb_cost = np.full(len(rev_ids), np.inf, dtype=np.float32)
            rb_dy = np.zeros(len(rev_ids), dtype=np.int16)
            rb_dx = np.zeros(len(rev_ids), dtype=np.int16)
            for bdy in range(-radius, radius + 1):
                for bdx in range(-radius, radius + 1):
                    sy_b = ry_f + pad_off + bdy
                    sx_b = rx_f + pad_off + bdx
                    ok_s = r_op_s[sy_b, sx_b]
                    if not ok_s.any():
                        continue
                    s_patches = np.stack(
                        [r_src_p[sy_b + oy, sx_b + ox] for oy in (-1, 0, 1) for ox in (-1, 0, 1)], axis=1
                    )
                    md = np.max(np.abs(ref_center_patches - s_patches), axis=-1).mean(axis=1)
                    rc = md + 0.35 * (abs(bdy) + abs(bdx))
                    hit_r = ok_s & (rc < rb_cost)
                    if hit_r.any():
                        rb_cost[hit_r] = rc[hit_r]
                        rb_dy[hit_r] = bdy
                        rb_dx[hit_r] = bdx
            back_y = ry_f + rb_dy
            back_x = rx_f + rb_dx
            inconsistent = (~np.isfinite(rb_cost)) | (np.abs(back_y - ys[rev_ids]) > 1) | (np.abs(back_x - xs[rev_ids]) > 1)
            valid[rev_ids[inconsistent]] = False

    dy_map = np.zeros((h, w), dtype=np.int16)
    dx_map = np.zeros((h, w), dtype=np.int16)
    v_map = np.zeros((h, w), dtype=bool)
    dy_map[ys, xs] = best_dy
    dx_map[ys, xs] = best_dx
    v_map[ys, xs] = valid
    return dy_map, dx_map, v_map


def _stabilize_temporal(infos: list[dict], profile: str, *, loop: bool = False, motion_comp: bool = False) -> int:
    """Prevent flicker and snap-popping on stationary (or opt-in motion-compensated) boundaries."""
    n = len(infos)
    if n < 2:
        return 0
    h, w = infos[0]['raw'].shape[:2]
    if any(inf['raw'].shape[:2] != (h, w) for inf in infos):
        return 0

    strong = profile == 'strong'
    raws = [inf['raw'] for inf in infos]
    rgbs = [r[..., :3].astype(np.float32) for r in raws]
    ops = [r[..., 3] == 255 for r in raws]

    def box_mean_diff(rgb_a: np.ndarray, rgb_b: np.ndarray) -> np.ndarray:
        d = _norm_inf(rgb_a - rgb_b)
        dp = np.pad(d, ((1, 1), (1, 1)), mode='edge')
        s = np.zeros((h, w), dtype=np.float32)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                s += dp[1 + oy:1 + oy + h, 1 + ox:1 + ox + w]
        return s / 9.0

    px_thr = 9.0
    patch_thr = 10.0
    pair_thr = 24.0
    t_flicker_pad = 0.28 if strong else 0.24

    same_prev = [None] * n
    for i in range(1, n):
        pd = _norm_inf(rgbs[i] - rgbs[i - 1])
        md = box_mean_diff(rgbs[i], rgbs[i - 1])
        op_ok = ops[i] & ops[i - 1] & (raws[i][..., 3] == raws[i - 1][..., 3])
        same_prev[i] = op_ok & (pd <= px_thr) & (md <= patch_thr)

    stabilized = 0
    rgb_pads = [np.pad(rgbs[i], ((2, 2), (2, 2), (0, 0)), mode='edge') for i in range(n)]
    u8_pads = [np.pad(raws[i][..., :3], ((2, 2), (2, 2), (0, 0)), mode='edge') for i in range(n)]
    op_pads = [np.pad(ops[i], ((2, 2), (2, 2)), mode='constant', constant_values=False) for i in range(n)]

    def nearest_observed_in_frame(f_idx: int, fy: np.ndarray, fx: np.ndarray, target: np.ndarray, max_d: float):
        best_d = np.full(len(fy), np.inf, dtype=np.float32)
        best_c = raws[f_idx][fy, fx, :3].copy()
        rp = rgb_pads[f_idx]
        up = u8_pads[f_idx]
        opp = op_pads[f_idx]
        for oy in range(-2, 3):
            for ox in range(-2, 3):
                if oy == 0 and ox == 0:
                    continue
                ny = fy + 2 + oy
                nx = fx + 2 + ox
                valid = opp[ny, nx]
                d = _norm_inf(rp[ny, nx] - target)
                take = valid & (d < best_d)
                if take.any():
                    best_d[take] = d[take]
                    best_c[take] = up[ny, nx][take]
        return best_c, best_d <= max_d

    any_mask = np.zeros((h, w), dtype=bool)
    for inf in infos:
        any_mask |= inf['mask']
    ys, xs = np.nonzero(any_mask)
    if not len(ys):
        return 0

    m = len(ys)
    rgb_s = np.stack([rgbs[i][ys, xs] for i in range(n)], axis=0)
    op_s = np.stack([ops[i][ys, xs] for i in range(n)], axis=0)
    mask_s = np.stack([infos[i]['mask'][ys, xs] for i in range(n)], axis=0)
    a_s = np.stack([infos[i]['a_u8'][ys, xs].astype(np.float32) for i in range(n)], axis=0)
    b_s = np.stack([infos[i]['b_u8'][ys, xs].astype(np.float32) for i in range(n)], axis=0)
    cb_s = np.stack([infos[i]['choice_b'][ys, xs] for i in range(n)], axis=0)
    t_s = np.stack([infos[i]['t'][ys, xs] for i in range(n)], axis=0)
    prev_ok_s = np.zeros((n, m), dtype=bool)
    for i in range(1, n):
        prev_ok_s[i] = same_prev[i][ys, xs]

    active = prev_ok_s.any(axis=0)
    active_ids = np.nonzero(active)[0]
    fills_per_frame: list[tuple[list[int], list[int], list[np.ndarray]]] = [([], [], []) for _ in range(n)]

    for k in active_ids:
        y = int(ys[k])
        x = int(xs[k])
        i = 0
        while i < n:
            if not op_s[i, k]:
                i += 1
                continue
            seg = [i]
            anc_rgb = rgb_s[i, k]
            j = i + 1
            while j < n:
                if not (op_s[j, k] and prev_ok_s[j, k]):
                    break
                if float(np.max(np.abs(rgb_s[j, k] - anc_rgb))) > px_thr:
                    break
                seg.append(j)
                j += 1
            if len(seg) >= 2:
                masked_f = [f for f in seg if mask_s[f, k]]
                if masked_f:
                    if len(seg) >= 3 and len(masked_f) < len(seg):
                        frac = len(masked_f) / len(seg)
                        if frac < 0.45:
                            for f in masked_f:
                                infos[f]['out'][y, x, :3] = infos[f]['raw'][y, x, :3]
                                infos[f]['mask'][y, x] = False
                                infos[f]['score'][y, x] = 0.0
                                mask_s[f, k] = False
                                stabilized += 1
                            masked_f = []
                        elif frac >= 0.55:
                            chosen_cols = [b_s[f, k] if cb_s[f, k] else a_s[f, k] for f in masked_f]
                            med_col = np.median(np.stack(chosen_cols, axis=0), axis=0)
                            if all(float(np.max(np.abs(cc - med_col))) <= pair_thr for cc in chosen_cols):
                                for f in seg:
                                    if not mask_s[f, k]:
                                        fills_per_frame[f][0].append(y)
                                        fills_per_frame[f][1].append(x)
                                        fills_per_frame[f][2].append(med_col)
                    if len(masked_f) >= 2:
                        ref_f = masked_f[0]
                        anc_a = a_s[ref_f, k]
                        anc_b = b_s[ref_f, k]
                        compat_f, seg_side, seg_t = [], [], []
                        for f in masked_f:
                            af, bf = a_s[f, k], b_s[f, k]
                            same_p = (np.max(np.abs(af - anc_a)) <= pair_thr) and (np.max(np.abs(bf - anc_b)) <= pair_thr)
                            swap_p = (np.max(np.abs(af - anc_b)) <= pair_thr) and (np.max(np.abs(bf - anc_a)) <= pair_thr)
                            if not (same_p or swap_p):
                                continue
                            aligned_cb = (not cb_s[f, k]) if swap_p else bool(cb_s[f, k])
                            aligned_t = (1.0 - float(t_s[f, k])) if swap_p else float(t_s[f, k])
                            compat_f.append((f, swap_p))
                            seg_side.append(1 if aligned_cb else 0)
                            seg_t.append(aligned_t)
                        if len(compat_f) >= 2 and (min(seg_side) != max(seg_side)):
                            if all(abs(tv - 0.5) <= t_flicker_pad for tv in seg_t):
                                ones = sum(seg_side)
                                zeros = len(seg_side) - ones
                                target_side = 1 if ones > zeros else (0 if zeros > ones else seg_side[0])
                                for (f, swap_p), cur_s in zip(compat_f, seg_side):
                                    if cur_s == target_side:
                                        continue
                                    want_b = (target_side == 0) if swap_p else (target_side == 1)
                                    chosen_col = infos[f]['b_u8'][y, x] if want_b else infos[f]['a_u8'][y, x]
                                    infos[f]['choice_b'][y, x] = want_b
                                    infos[f]['out'][y, x, :3] = chosen_col
                                    stabilized += 1
            i = j

    for f in range(n):
        fys, fxs, targets = fills_per_frame[f]
        if not fys:
            continue
        fy_arr = np.asarray(fys, dtype=np.int32)
        fx_arr = np.asarray(fxs, dtype=np.int32)
        tgt_arr = np.asarray(targets, dtype=np.float32)
        best_c, ok_fill = nearest_observed_in_frame(f, fy_arr, fx_arr, tgt_arr, pair_thr)
        if ok_fill.any():
            yy, xx = fy_arr[ok_fill], fx_arr[ok_fill]
            infos[f]['out'][yy, xx, :3] = best_c[ok_fill]
            infos[f]['mask'][yy, xx] = True
            stabilized += int(ok_fill.sum())

    # Optional cyclic loop seam check (frame n-1 <-> frame 0) when explicitly looping.
    if loop and n >= 3:
        pd_l = _norm_inf(rgbs[n - 1] - rgbs[0])
        md_l = box_mean_diff(rgbs[n - 1], rgbs[0])
        stat_l = ops[n - 1] & ops[0] & (pd_l <= px_thr) & (md_l <= patch_thr)
        # Align frame n-1's ambiguous choice to frame 0 (anchor of the cycle) if both masked & near 0.5.
        seam = stat_l & infos[0]['mask'] & infos[n - 1]['mask']
        if seam.any():
            sy, sx = np.nonzero(seam)
            for y, x in zip(sy.tolist(), sx.tolist()):
                a0, b0 = infos[0]['a_u8'][y, x].astype(np.float32), infos[0]['b_u8'][y, x].astype(np.float32)
                an, bn = infos[n - 1]['a_u8'][y, x].astype(np.float32), infos[n - 1]['b_u8'][y, x].astype(np.float32)
                same_p = (np.max(np.abs(an - a0)) <= pair_thr) and (np.max(np.abs(bn - b0)) <= pair_thr)
                swap_p = (np.max(np.abs(an - b0)) <= pair_thr) and (np.max(np.abs(bn - a0)) <= pair_thr)
                if not (same_p or swap_p):
                    continue
                t0 = float(infos[0]['t'][y, x])
                tn = (1.0 - float(infos[n - 1]['t'][y, x])) if swap_p else float(infos[n - 1]['t'][y, x])
                cb0 = bool(infos[0]['choice_b'][y, x])
                cbn_al = (not infos[n - 1]['choice_b'][y, x]) if swap_p else bool(infos[n - 1]['choice_b'][y, x])
                if cb0 != cbn_al and abs(t0 - 0.5) <= t_flicker_pad and abs(tn - 0.5) <= t_flicker_pad:
                    want_b = (not cb0) if swap_p else cb0
                    infos[n - 1]['choice_b'][y, x] = want_b
                    infos[n - 1]['out'][y, x, :3] = infos[n - 1]['b_u8'][y, x] if want_b else infos[n - 1]['a_u8'][y, x]
                    stabilized += 1

    # Opt-in motion-compensated stabilization for moving hair / head-bob (strictly gated!).
    if motion_comp and n >= 3:
        for i in range(n):
            if not loop and (i == 0 or i == n - 1):
                continue
            ip = (i - 1) % n
            inxt = (i + 1) % n
            # Run only on pixels where stationary check failed (moving edge neighborhood).
            mov_cand = infos[i]['mask'].copy()
            if i > 0:
                mov_cand &= ~same_prev[i]
            if not mov_cand.any():
                continue
            dyp, dxp, vp = _block_match_pair(rgbs[i], ops[i], rgbs[ip], ops[ip], mov_cand, radius=3)
            dyn, dxn, vn = _block_match_pair(rgbs[i], ops[i], rgbs[inxt], ops[inxt], mov_cand, radius=3)
            both = mov_cand & vp & vn
            if not both.any():
                continue
            by, bx = np.nonzero(both)
            for y, x in zip(by.tolist(), bx.tolist()):
                yp, xp = int(y + dyp[y, x]), int(x + dxp[y, x])
                yn, xn = int(y + dyn[y, x]), int(x + dxn[y, x])
                if not (infos[ip]['mask'][yp, xp] and infos[inxt]['mask'][yn, xn]):
                    continue
                cp = (infos[ip]['b_u8'][yp, xp] if infos[ip]['choice_b'][yp, xp] else infos[ip]['a_u8'][yp, xp]).astype(np.float32)
                cn = (infos[inxt]['b_u8'][yn, xn] if infos[inxt]['choice_b'][yn, xn] else infos[inxt]['a_u8'][yn, xn]).astype(np.float32)
                if float(np.max(np.abs(cp - cn))) > pair_thr:
                    continue
                ti = float(infos[i]['t'][y, x])
                if abs(ti - 0.5) > t_flicker_pad:
                    continue
                ci = (infos[i]['b_u8'][y, x] if infos[i]['choice_b'][y, x] else infos[i]['a_u8'][y, x]).astype(np.float32)
                ai_c = infos[i]['a_u8'][y, x].astype(np.float32)
                bi_c = infos[i]['b_u8'][y, x].astype(np.float32)
                target = 0.5 * (cp + cn)
                if float(np.max(np.abs(ci - target))) <= pair_thr:
                    continue
                da = float(np.max(np.abs(ai_c - target)))
                db = float(np.max(np.abs(bi_c - target)))
                if min(da, db) <= pair_thr:
                    want_b = db < da
                    infos[i]['choice_b'][y, x] = want_b
                    infos[i]['out'][y, x, :3] = infos[i]['b_u8'][y, x] if want_b else infos[i]['a_u8'][y, x]
                    stabilized += 1
    return stabilized


def deblend_frames(frames, profile, *, loop: bool = False, motion_comp: bool = False, protect_manual_aa: bool = False):
    """Apply native-pixel Deblend to one or more frames with stationary temporal stabilization."""
    infos = [_analyze_frame(frame, profile, protect_manual_aa=protect_manual_aa) for frame in frames]
    temporal_edits = _stabilize_temporal(infos, profile, loop=loop, motion_comp=motion_comp) if len(infos) >= 2 else 0

    outputs, stats = [], []
    temporal_vetoes = 0
    for info in infos:
        before = info['raw']
        after = info['out']
        if temporal_edits:
            # Consensus changes the endpoint choice; it must satisfy the same source guard.
            protect = _midtone_contour_guard(
                before, after[..., :3], info['a_u8'], info['b_u8'], info['t'],
                info['choice_b'], info['mask'], strong=(profile == 'strong'))
            if protect.any():
                after[protect] = before[protect]
                info['midtone_protected'] = info.get('midtone_protected', 0) + int(protect.sum())
                temporal_vetoes += int(protect.sum())
        changed = np.any(before[..., :3] != after[..., :3], axis=-1)
        opaque = int(np.count_nonzero(before[..., 3] == 255))
        count = int(changed.sum())
        if not np.array_equal(before[..., 3], after[..., 3]):
            raise AssertionError('Deblend must preserve alpha')
        if np.any(changed & (before[..., 3] != 255)):
            raise AssertionError('Deblend must preserve non-opaque pixels')
        outputs.append(Image.fromarray(after))
        stats.append({
            'changed_pixels': count,
            'opaque_pixels': opaque,
            'changed_opaque_percent': round(100 * count / max(1, opaque), 4),
            'staircase_adjusted': int(info['stair_adj']),
            'orphan_adjusted': int(info['orphan_adj']),
            'manual_aa_protected': int(info.get('manual_aa_protected', 0)),
            'midtone_protected': int(info.get('midtone_protected', 0)),
        })
    warnings = []
    for i, s in enumerate(stats, 1):
        if s['changed_opaque_percent'] > 15.0:
            warnings.append({'frame': i, 'code': 'high_change_ratio',
                             'percent': s['changed_opaque_percent']})
    result_meta = {
        'profile': profile,
        'changed': sum(s['changed_pixels'] for s in stats),
        'temporal_stabilized': max(0, int(temporal_edits) - temporal_vetoes),
        'frames': stats,
        'alpha_unchanged': True,
    }
    if warnings:
        result_meta['warnings'] = warnings
    return outputs, result_meta
