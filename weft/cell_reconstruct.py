"""Experimental PSF-aware inverse cell reconstruction & confidence arbitration.

Models the high-resolution RAW as a piecewise-constant native pixel grid degraded by
a local blurring PSF + additive/JPEG noise. For every cell, strictly selects an
OBSERVED RAW pixel RGB (zero invented colors, lossless on exact integer grids):
  - `psf_core`: flatness-weighted interior medoid avoiding blurred seams and JPEG ringing.
  - `inverse_arb`: arbitrates between exact/flat core, salient compact 1px/subcell features
    (catchlights, dark ink strokes), and bimodal seam cells with mild 4-neighbor tie-breaking.

Batched NumPy vectorization groups cells by (ph, pw) shape so even 1024x576 scenes finish
in ~1-2s instead of tens of seconds.

Also emits a diagnostic RGB confidence map:
  - Green  : exact lossless or clean unimodal flat cell
  - Cyan   : salient 1px/subcell detail preserved
  - Yellow : bimodal mixed seam cell with clear winner
  - Red    : ambiguous near-50/50 seam cell
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
from weft.grade import area_alpha


def estimate_degradation(raw_rgba: np.ndarray, target_size, offset=(0.0, 0.0), *, alpha_guard=False) -> dict:
    """Estimate intra-cell noise floor and seam blur tail directly from RAW + grid."""
    w, h = int(target_size[0]), int(target_size[1])
    H, W = raw_rgba.shape[:2]
    sx, sy = W / w, H / h
    dx, dy = float(offset[0]), float(offset[1])
    if min(sx, sy) < 3.0:
        return dict(sigma_noise=2.0, blur_tail=0.0, pitch=[round(sx, 3), round(sy, 3)], reliable=False)
    rgb = raw_rgba[..., :3].astype(np.float32)
    op = raw_rgba[..., 3] == 255
    cx = np.clip(np.floor((np.arange(w) + 0.5) * sx + dx).astype(int), 0, W - 2)
    cy = np.clip(np.floor((np.arange(h) + 0.5) * sy + dy).astype(int), 0, H - 2)
    op_c = op[cy[:, None], cx] & op[cy[:, None], cx + 1] & op[cy[:, None] + 1, cx]
    if not op_c.any():
        return dict(sigma_noise=2.0, blur_tail=0.0, pitch=[round(sx, 3), round(sy, 3)], reliable=False)
    dx_c = np.max(np.abs(rgb[cy[:, None], cx] - rgb[cy[:, None], cx + 1]), axis=-1)
    dy_c = np.max(np.abs(rgb[cy[:, None], cx] - rgb[cy[:, None] + 1, cx]), axis=-1)
    g_c = np.maximum(dx_c, dy_c)[op_c]
    flat_half = g_c[g_c <= np.percentile(g_c, 60)] if len(g_c) else np.array([1.0])
    sigma_noise = float(np.clip(np.median(flat_half) if len(flat_half) else 1.0, 0.5, 16.0))

    bx = np.clip(np.floor(np.arange(1, w) * sx + dx).astype(int), 1, W - 3)
    seam_j = np.max(np.abs(rgb[cy[:, None], bx] - rgb[cy[:, None], bx - 1]), axis=-1)
    near_j = np.max(np.abs(rgb[cy[:, None], bx + 1] - rgb[cy[:, None], bx]), axis=-1)
    hi = (seam_j > 38.0) & op[cy[:, None], bx]
    if alpha_guard:
        # Both gradients must be measured between visible texels, not hidden RGB.
        hi &= (raw_rgba[cy[:, None], bx - 1, 3] > 0) & (raw_rgba[cy[:, None], bx + 1, 3] > 0)
    blur_tail = float(np.clip(np.median(near_j[hi] / np.maximum(seam_j[hi], 1.0)), 0.0, 1.0)) if hi.any() else 0.0
    return dict(
        sigma_noise=round(sigma_noise, 2),
        blur_tail=round(blur_tail, 3),
        pitch=[round(sx, 3), round(sy, 3)],
        reliable=bool(len(g_c) >= 64),
    )


def _cell_bounds(u: int, s: float, off: float, limit: int) -> tuple[int, int]:
    lo = u * s + off
    hi = (u + 1) * s + off
    start = max(0, math.ceil(lo - 0.5))
    end = min(limit, math.floor(hi - 0.5) + 1)
    if end <= start:
        c = min(limit - 1, max(0, math.floor((u + 0.5) * s + off)))
        return c, c + 1
    return start, end


def _solve_opaque_batch(
    rgb_b: np.ndarray,      # (B, M, 3) uint8
    g_b: np.ndarray,        # (B, M) float32
    fw_b: np.ndarray,       # (B, M) float32
    r2_b: np.ndarray,       # (B, M) float32
    ph: int,
    pw: int,
    *,
    use_arb: bool,
    flat_thr: float,
    tau_g: float,
    sigma_n: float,
    min_detail_px: int,
):
    """Vectorized solver for a batch of fully-opaque cells with shared (ph, pw) shape."""
    B, M, _ = rgb_b.shape
    out_rgb = np.empty((B, 3), dtype=np.uint8)
    out_cls = np.zeros(B, dtype=np.uint8)
    out_alt = np.zeros((B, 3), dtype=np.uint8)
    out_prob = np.ones(B, dtype=np.float32)

    if M == 1:
        out_rgb[:] = rgb_b[:, 0]
        return out_rgb, out_cls, out_alt, out_prob

    p_min = rgb_b.min(axis=1)
    p_max = rgb_b.max(axis=1)
    span = np.max(p_max.astype(np.int16) - p_min.astype(np.int16), axis=1)
    exact_m = span == 0
    if exact_m.any():
        out_rgb[exact_m] = rgb_b[exact_m, 0]
    act = np.nonzero(~exact_m)[0]
    if not len(act):
        return out_rgb, out_cls, out_alt, out_prob

    rgb_a = rgb_b[act]
    pf = rgb_a.astype(np.float32)
    gf = g_b[act]
    fw = fw_b[act]
    r2 = r2_b[act]
    span_a = span[act]

    cw = np.exp(-2.4 * r2)
    w_tot = fw * cw
    w_sum = w_tot.sum(axis=1, keepdims=True)
    bad_w = w_sum <= 1e-8
    if bad_w.any():
        w_tot = np.where(bad_w, cw, w_tot)
        w_sum = np.where(bad_w, cw.sum(axis=1, keepdims=True), w_sum)
    wn = w_tot / np.maximum(w_sum, 1e-8)

    # Local flat/psf_core pick helper
    def pick_flat_core(sub_idx: np.ndarray, mixed_mode: bool):
        pfs = pf[sub_idx]
        wns = wn[sub_idx]
        gfs = gf[sub_idx]
        cws = cw[sub_idx]
        wm = (pfs * wns[..., None]).sum(axis=1, keepdims=True)
        dist = np.max(np.abs(pfs - wm), axis=-1)
        if mixed_mode:
            score = dist + 1.25 * gfs - 2.0 * cws
        else:
            score = dist + 0.35 * gfs - 1.5 * cws
        pick = score.argmin(axis=1)
        return rgb_a[sub_idx, pick]

    if not use_arb:
        is_flat = span_a <= flat_thr
        f_idx = np.nonzero(is_flat)[0]
        m_idx = np.nonzero(~is_flat)[0]
        if len(f_idx):
            g_ids = act[f_idx]
            out_rgb[g_ids] = pick_flat_core(f_idx, False)
            out_cls[g_ids] = 1
        if len(m_idx):
            g_ids = act[m_idx]
            out_rgb[g_ids] = pick_flat_core(m_idx, True)
            out_cls[g_ids] = 3
        return out_rgb, out_cls, out_alt, out_prob

    # `inverse_arb`: flat cells vs high-span 2-cluster candidates
    is_flat = span_a <= flat_thr
    f_idx = np.nonzero(is_flat)[0]
    if len(f_idx):
        g_ids = act[f_idx]
        out_rgb[g_ids] = pick_flat_core(f_idx, False)
        out_cls[g_ids] = 1

    h_idx = np.nonzero(~is_flat)[0]
    if not len(h_idx):
        return out_rgb, out_cls, out_alt, out_prob

    pf_h = pf[h_idx]
    rgb_h = rgb_a[h_idx]
    gf_h = gf[h_idx]
    cw_h = cw[h_idx]
    wt_h = w_tot[h_idx]
    r2_h = r2[h_idx]
    K = len(h_idx)

    # 2-cluster split along highest-variance RGB channel (4 iterations)
    ax = pf_h.var(axis=1).argmax(axis=1)
    vals = pf_h[np.arange(K), :, ax]
    c0 = vals.min(axis=1)
    c1 = vals.max(axis=1)
    for _ in range(4):
        mid = 0.5 * (c0 + c1)
        m1 = vals > mid[:, None]
        n1 = m1.sum(axis=1)
        n0 = M - n1
        ok = (n1 > 0) & (n0 > 0)
        if not ok.any():
            break
        s1 = (vals * m1).sum(axis=1)
        s0 = (vals * (~m1)).sum(axis=1)
        c1 = np.where(ok, s1 / np.maximum(n1, 1), c1)
        c0 = np.where(ok, s0 / np.maximum(n0, 1), c0)
    mid = 0.5 * (c0 + c1)
    m1 = vals > mid[:, None]
    m0 = ~m1
    n1 = m1.sum(axis=1)
    n0 = M - n1
    valid_split = (n1 > 0) & (n0 > 0)

    mean0 = (pf_h * m0[..., None]).sum(axis=1) / np.maximum(n0[:, None], 1)
    mean1 = (pf_h * m1[..., None]).sum(axis=1) / np.maximum(n1[:, None], 1)
    sep = np.max(np.abs(mean1 - mean0), axis=1)
    sep_thr = max(16.0, flat_thr)
    bimodal = valid_split & (sep >= sep_thr)

    # Non-bimodal -> flat_core fallback
    nb_local = np.nonzero(~bimodal)[0]
    if len(nb_local):
        sub_h = h_idx[nb_local]
        wm = (pf[sub_h] * wn[sub_h][..., None]).sum(axis=1, keepdims=True)
        sc = np.max(np.abs(pf[sub_h] - wm), axis=-1) + 0.6 * gf[sub_h] - 1.5 * cw[sub_h]
        g_ids = act[sub_h]
        out_rgb[g_ids] = rgb_a[sub_h, sc.argmin(axis=1)]
        out_cls[g_ids] = 1

    bi_local = np.nonzero(bimodal)[0]
    if not len(bi_local):
        return out_rgb, out_cls, out_alt, out_prob

    pf_b = pf_h[bi_local]
    rgb_bi = rgb_h[bi_local]
    gf_b = gf_h[bi_local]
    cw_b = cw_h[bi_local]
    wt_b = wt_h[bi_local]
    r2_b2 = r2_h[bi_local]
    m0_b = m0[bi_local]
    m1_b = m1[bi_local]
    n0_b = n0[bi_local]
    n1_b = n1[bi_local]
    mean0_b = mean0[bi_local]
    mean1_b = mean1[bi_local]
    sep_b = sep[bi_local]
    g_bi = act[h_idx[bi_local]]
    NB = len(bi_local)
    arange_nb = np.arange(NB)

    # Purest observed representative for each cluster
    d0 = np.max(np.abs(pf_b - mean0_b[:, None, :]), axis=-1) + 0.9 * gf_b
    d0 = np.where(m0_b, d0, 1e9)
    p0_idx = d0.argmin(axis=1)
    rep0 = rgb_bi[arange_nb, p0_idx]
    g0 = gf_b[arange_nb, p0_idx]
    cmax0 = np.where(m0_b, cw_b, 0.0).max(axis=1)
    wt0 = (wt_b * m0_b).sum(axis=1)

    d1 = np.max(np.abs(pf_b - mean1_b[:, None, :]), axis=-1) + 0.9 * gf_b
    d1 = np.where(m1_b, d1, 1e9)
    p1_idx = d1.argmin(axis=1)
    rep1 = rgb_bi[arange_nb, p1_idx]
    g1 = gf_b[arange_nb, p1_idx]
    cmax1 = np.where(m1_b, cw_b, 0.0).max(axis=1)
    wt1 = (wt_b * m1_b).sum(axis=1)

    # Minority cluster properties
    wt_sum = np.maximum(wt0 + wt1, 1e-8)
    w_share1 = wt1 / wt_sum
    min_is_1 = n1_b < n0_b
    minor_mask = np.where(min_is_1[:, None], m1_b, m0_b)
    minor_n = np.where(min_is_1, n1_b, n0_b)
    minor_rep = np.where(min_is_1[:, None], rep1, rep0)
    minor_g = np.where(min_is_1, g1, g0)
    minor_cmax = np.where(min_is_1, cmax1, cmax0)
    minor_share = np.where(min_is_1, w_share1, 1.0 - w_share1)
    cw_sum = np.maximum(cw_b.sum(axis=1), 1e-8)
    minor_c_share = (cw_b * minor_mask).sum(axis=1) / cw_sum
    minor_in_core = (minor_mask & (r2_b2 <= 0.20)).any(axis=1)

    # Compact minority RGB std (per channel max) without allocating huge copies
    m_cnt = np.maximum(minor_n[:, None], 1).astype(np.float32)
    m_mean = (pf_b * minor_mask[..., None]).sum(axis=1) / m_cnt
    m_var = (((pf_b - m_mean[:, None, :]) ** 2) * minor_mask[..., None]).sum(axis=1) / m_cnt
    minor_spread = np.sqrt(np.maximum(m_var.max(axis=1), 0.0))

    crisp_detail = (
        (sep_b >= 58.0)
        & (minor_n >= min_detail_px)
        & minor_in_core
        & (minor_share >= 0.14)
        & (minor_share < 0.48)
        & (minor_g <= tau_g * 1.45)
        & (minor_cmax >= 0.55)
        & (minor_spread <= max(10.0, 2.2 * sigma_n))
    )
    interior_peak = np.zeros(NB, dtype=bool)
    if ph >= 4 and pw >= 4:
        m2d = minor_mask.reshape(NB, ph, pw)
        edge_clear = ~(m2d[:, 0, :].any(axis=1) | m2d[:, -1, :].any(axis=1) | m2d[:, :, 0].any(axis=1) | m2d[:, :, -1].any(axis=1))
        interior_peak = (
            (~crisp_detail)
            & (sep_b >= 58.0)
            & (minor_n >= max(2, min_detail_px))
            & minor_in_core
            & (minor_c_share >= 0.10)
            & (minor_c_share < 0.48)
            & (minor_cmax >= 0.72)
            & edge_clear
            & (minor_spread <= max(36.0, 2.8 * sigma_n))
        )

    is_detail = crisp_detail | interior_peak
    if crisp_detail.any():
        idx_c = g_bi[crisp_detail]
        out_rgb[idx_c] = minor_rep[crisp_detail]
        out_cls[idx_c] = 2
        out_prob[idx_c] = 0.85
    if interior_peak.any():
        ip_loc = np.nonzero(interior_peak)[0]
        maj_mean = np.where(min_is_1[ip_loc, None], mean0_b[ip_loc], mean1_b[ip_loc])
        d_maj = np.max(np.abs(pf_b[ip_loc] - maj_mean[:, None, :]), axis=-1)
        d_maj = np.where(minor_mask[ip_loc], d_maj, -1.0)
        far_idx = d_maj.argmax(axis=1)
        idx_p = g_bi[ip_loc]
        out_rgb[idx_p] = rgb_bi[ip_loc, far_idx]
        out_cls[idx_p] = 2
        out_prob[idx_p] = 0.85

    seam_loc = np.nonzero(~is_detail)[0]
    if len(seam_loc):
        ws = w_share1[seam_loc]
        win1 = ws >= 0.5
        prob = np.where(win1, ws, 1.0 - ws)
        idx_s = g_bi[seam_loc]
        out_rgb[idx_s] = np.where(win1[:, None], rep1[seam_loc], rep0[seam_loc])
        out_alt[idx_s] = np.where(win1[:, None], rep0[seam_loc], rep1[seam_loc])
        out_prob[idx_s] = prob
        out_cls[idx_s] = np.where(prob < 0.62, 4, 3)

    return out_rgb, out_cls, out_alt, out_prob


def _solve_cell_scalar(patch_a, grad_p, fw_p, r2_p, *, use_arb, flat_thr, tau_g, sigma_n, min_detail_px):
    """Exact scalar fallback for rare partially-transparent cells (pa.min() < 255)."""
    pa = patch_a[..., 3]
    vis = pa == 255 if (pa == 255).any() else (pa >= int(pa.max()))
    rgb_flat = patch_a[..., :3][vis]
    g_flat = grad_p[vis]
    fw_flat = fw_p[vis]
    r2_flat = r2_p[vis]
    n_px = len(rgb_flat)
    if n_px == 1:
        return rgb_flat[0], 0, (0, 0, 0), 1.0
    span = int(np.max(rgb_flat.max(axis=0).astype(np.int16) - rgb_flat.min(axis=0).astype(np.int16)))
    if span == 0:
        return rgb_flat[0], 0, (0, 0, 0), 1.0
    cw = np.exp(-2.4 * r2_flat)
    w_tot = fw_flat * cw
    w_sum = float(w_tot.sum())
    if w_sum <= 1e-8:
        w_tot = cw
        w_sum = float(cw.sum())
    wn = w_tot / w_sum
    pf = rgb_flat.astype(np.float32)
    if span <= flat_thr or not use_arb:
        wm = (pf * wn[:, None]).sum(axis=0)
        dist = np.max(np.abs(pf - wm), axis=-1)
        if span <= flat_thr:
            return rgb_flat[int((dist + 0.35 * g_flat - 1.5 * cw).argmin())], 1, (0, 0, 0), 1.0
        return rgb_flat[int((dist + 1.25 * g_flat - 2.0 * cw).argmin())], 3, (0, 0, 0), 1.0
    ax = int(pf.var(axis=0).argmax())
    vals = pf[:, ax]
    c0, c1 = float(vals.min()), float(vals.max())
    for _ in range(4):
        mid = 0.5 * (c0 + c1)
        m1 = vals > mid
        n1 = int(m1.sum())
        if n1 == 0 or n1 == n_px:
            break
        c1, c0 = float(vals[m1].mean()), float(vals[~m1].mean())
    mid = 0.5 * (c0 + c1)
    m1 = vals > mid
    n1 = int(m1.sum())
    n0 = n_px - n1
    if n1 == 0 or n0 == 0:
        wm = (pf * wn[:, None]).sum(axis=0)
        return rgb_flat[int((np.max(np.abs(pf - wm), axis=-1) + 0.6 * g_flat - 1.5 * cw).argmin())], 1, (0, 0, 0), 1.0
    m0 = ~m1
    mean0, mean1 = pf[m0].mean(axis=0), pf[m1].mean(axis=0)
    sep = float(np.max(np.abs(mean1 - mean0)))
    if sep < max(16.0, flat_thr):
        wm = (pf * wn[:, None]).sum(axis=0)
        return rgb_flat[int((np.max(np.abs(pf - wm), axis=-1) + 0.6 * g_flat - 1.5 * cw).argmin())], 1, (0, 0, 0), 1.0
    i0 = np.nonzero(m0)[0]
    i1 = np.nonzero(m1)[0]
    p0 = i0[int((np.max(np.abs(pf[i0] - mean0), axis=-1) + 0.9 * g_flat[i0]).argmin())]
    p1 = i1[int((np.max(np.abs(pf[i1] - mean1), axis=-1) + 0.9 * g_flat[i1]).argmin())]
    rep0, rep1 = rgb_flat[p0], rgb_flat[p1]
    wt0, wt1 = float(w_tot[m0].sum()), float(w_tot[m1].sum())
    ws = wt1 / max(wt0 + wt1, 1e-8)
    minor_mask = m1 if n1 < n0 else m0
    minor_n = min(n0, n1)
    minor_rep = rep1 if n1 < n0 else rep0
    minor_g = float(g_flat[p1] if n1 < n0 else g_flat[p0])
    minor_cmax = float(cw[minor_mask].max())
    minor_share = ws if n1 < n0 else (1.0 - ws)
    if (
        sep >= 58.0
        and minor_n >= min_detail_px
        and bool((r2_flat[minor_mask] <= 0.20).any())
        and 0.14 <= minor_share < 0.48
        and minor_g <= tau_g * 1.45
        and minor_cmax >= 0.55
        and float(np.max(pf[minor_mask].std(axis=0))) <= max(10.0, 2.2 * sigma_n)
    ):
        return minor_rep, 2, (0, 0, 0), 0.85
    if ws >= 0.5:
        return rep1, (4 if ws < 0.62 else 3), rep0, ws
    return rep0, (4 if (1.0 - ws) < 0.62 else 3), rep1, 1.0 - ws


def reconstruct_cells(
    im: Image.Image,
    target_size,
    *,
    offset=(0.0, 0.0),
    alpha_mode: str = 'preserve',
    method: str = 'inverse_arb',
    return_confidence_map: bool = False,
    alpha_guard: bool = False,
):
    """Reconstruct native pixel grid using PSF-aware observed-color likelihood arbitration.

    Returns (pil_image, stats_dict) or (pil_image, stats_dict, confidence_map_pil).
    """
    if method not in ('psf_core', 'inverse_arb'):
        raise ValueError(f'Unknown reconstruction method: {method}')
    if alpha_guard and method != 'psf_core':
        raise ValueError('alpha_guard requires psf_core')
    raw = np.asarray(im.convert('RGBA'), dtype=np.uint8)
    H, W = raw.shape[:2]
    w, h = int(target_size[0]), int(target_size[1])
    dx, dy = float(offset[0]), float(offset[1])
    sx, sy = W / w, H / h

    shield = bool(alpha_guard and np.any(raw[..., 3] == 0))
    guard_report = {'alpha_guard': {'active': True, 'fractional_support_cells': 0}} if shield else {}

    # Lossless exact fast-path: NN is mathematically optimal.
    if dx == 0.0 and dy == 0.0 and W % w == 0 and H % h == 0:
        native = raw[::H // h, ::W // w]
        tiles = raw.reshape(h, H // h, w, W // w, 4)
        anchor = native[:, None, :, None]
        exact = bool(np.all(tiles == anchor))
        visible_exact = False
        if shield and not exact:
            # An artist may intentionally store colors under alpha zero. Keep
            # the normal anchor byte, but don't let invisible variation defeat
            # exactness of the entire visible sprite.
            transparent = (tiles[..., 3] == 0) & (anchor[..., 3] == 0)
            visible_exact = bool(np.all(transparent | np.all(tiles == anchor, axis=-1)))
        if exact or visible_exact:
            out = native.copy()
            if alpha_mode in ('area', 'center'):
                out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
                out[out[..., 3] == 0] = 0
            stats = dict(method=method, status='exact_lossless' if exact else 'exact_visible', cells=w * h, counts=dict(exact=w * h), **guard_report)
            if return_confidence_map:
                cmap = np.full((h, w, 3), (42, 200, 118), dtype=np.uint8)
                return Image.fromarray(out), stats, Image.fromarray(cmap)
            return Image.fromarray(out), stats

    deg = estimate_degradation(raw, (w, h), offset=(dx, dy), alpha_guard=shield)
    sigma_n = deg['sigma_noise']
    blur_tail = deg['blur_tail']
    tau_g = max(4.0, 2.6 * sigma_n)
    flat_thr = max(8.0, 3.2 * sigma_n)

    # Local 4-neighbor gradient magnitude (RGB L_inf) flags PSF-blurred seams & ringing spikes.
    rf = raw[..., :3].astype(np.float32)
    rp = np.pad(rf, ((1, 1), (1, 1), (0, 0)), mode='edge')
    if shield:
        # A zero-alpha neighbor supplies no color, but its coverage boundary
        # is real. Score that edge by the observed alpha change only: a black
        # outline at full opacity has just as real a silhouette as a white one.
        # Do not invent a foreground color or choose a display background.
        valid = raw[..., 3] > 0
        ap = np.pad(raw[..., 3], 1, mode='edge')
        grad = np.zeros(valid.shape, np.float32)
        for iy, ix in ((1, 0), (1, 2), (0, 1), (2, 1)):
            nbr = np.s_[iy:iy + H, ix:ix + W]
            d = np.max(np.abs(rf - rp[nbr]), axis=-1)
            adjoining_clear = (ap[nbr] == 0) & valid
            np.copyto(d, raw[..., 3], where=adjoining_clear)
            np.maximum(grad, d, out=grad, where=valid)
    else:
        grad = np.maximum(
            np.maximum(
                np.max(np.abs(rf - rp[1:-1, :-2]), axis=-1),
                np.max(np.abs(rf - rp[1:-1, 2:]), axis=-1),
            ),
            np.maximum(
                np.max(np.abs(rf - rp[:-2, 1:-1]), axis=-1),
                np.max(np.abs(rf - rp[2:, 1:-1]), axis=-1),
            ),
        )

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 3] = area_alpha(raw[..., 3], (w, h), offset=(dx, dy))

    cls_map = np.zeros((h, w), dtype=np.uint8)
    alt_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    win_prob = np.ones((h, w), dtype=np.float32)

    grad_exp = 2.0 + 1.5 * min(1.0, blur_tail / 0.5)
    flat_w_img = (1.0 / (1.0 + np.power(grad / tau_g, grad_exp))).astype(np.float32)
    use_arb = method == 'inverse_arb'
    min_detail_px = 2 if min(sx, sy) >= 4.0 else 1

    # Group rows and columns by patch extent (ph, pw) for fast batched NumPy execution!
    y_groups: dict[int, list[tuple[int, int]]] = {}
    for v in range(h):
        y0, y1 = _cell_bounds(v, sy, dy, H)
        y_groups.setdefault(y1 - y0, []).append((v, y0))
    x_groups: dict[int, list[tuple[int, int]]] = {}
    for u in range(w):
        x0, x1 = _cell_bounds(u, sx, dx, W)
        x_groups.setdefault(x1 - x0, []).append((u, x0))

    raw_has_alpha = bool(raw[..., 3].min() < 255)
    raw_rgb = raw[..., :3]
    raw_a = raw[..., 3]

    for ph, y_list in y_groups.items():
        vs = np.array([t[0] for t in y_list], dtype=np.int32)
        y0s = np.array([t[1] for t in y_list], dtype=np.int32)
        oy = np.arange(ph, dtype=np.int32)
        yt = y0s[:, None] + oy[None, :]  # (ny, ph)
        cy = (vs.astype(np.float32) + 0.5) * sy + dy
        dy2 = ((yt.astype(np.float32) + 0.5 - cy[:, None]) / max(sy, 1e-6)) ** 2  # (ny, ph)

        for pw, x_list in x_groups.items():
            us = np.array([t[0] for t in x_list], dtype=np.int32)
            x0s = np.array([t[1] for t in x_list], dtype=np.int32)
            ox = np.arange(pw, dtype=np.int32)
            xt = x0s[:, None] + ox[None, :]  # (nx, pw)
            cx = (us.astype(np.float32) + 0.5) * sx + dx
            dx2 = ((xt.astype(np.float32) + 0.5 - cx[:, None]) / max(sx, 1e-6)) ** 2  # (nx, pw)

            iy, ix = np.nonzero(out[vs[:, None], us, 3] > 0)
            if not len(iy):
                continue
            M = ph * pw
            batch = max(1, 32768 // max(1, M))
            for start in range(0, len(iy), batch):
                j = iy[start:start + batch]
                k = ix[start:start + batch]
                gv = vs[j]
                gu = us[k]
                yy = yt[j][:, :, None]
                xx = xt[k][:, None, :]
                r2_b = (dy2[j][:, :, None] + dx2[k][:, None, :]).reshape(len(j), M)

                if raw_has_alpha:
                    pa_b = raw_a[yy, xx]
                    is_op = pa_b.reshape(len(j), M).min(axis=1) == 255
                else:
                    is_op = None

                if is_op is None or is_op.all():
                    rgb_b = raw_rgb[yy, xx].reshape(len(j), M, 3)
                    g_b = grad[yy, xx].reshape(len(j), M)
                    fw_b = flat_w_img[yy, xx].reshape(len(j), M)
                    o_rgb, o_cls, o_alt, o_prob = _solve_opaque_batch(
                        rgb_b, g_b, fw_b, r2_b, ph, pw,
                        use_arb=use_arb, flat_thr=flat_thr, tau_g=tau_g,
                        sigma_n=sigma_n, min_detail_px=min_detail_px,
                    )
                    out[gv, gu, :3] = o_rgb
                    cls_map[gv, gu] = o_cls
                    alt_rgb[gv, gu] = o_alt
                    win_prob[gv, gu] = o_prob
                else:
                    op_ids = np.nonzero(is_op)[0]
                    if len(op_ids):
                        yy_o, xx_o = yy[op_ids], xx[op_ids]
                        o_rgb, o_cls, o_alt, o_prob = _solve_opaque_batch(
                            raw_rgb[yy_o, xx_o].reshape(len(op_ids), M, 3),
                            grad[yy_o, xx_o].reshape(len(op_ids), M),
                            flat_w_img[yy_o, xx_o].reshape(len(op_ids), M),
                            r2_b[op_ids], ph, pw,
                            use_arb=use_arb, flat_thr=flat_thr, tau_g=tau_g,
                            sigma_n=sigma_n, min_detail_px=min_detail_px,
                        )
                        out[gv[op_ids], gu[op_ids], :3] = o_rgb
                        cls_map[gv[op_ids], gu[op_ids]] = o_cls
                        alt_rgb[gv[op_ids], gu[op_ids]] = o_alt
                        win_prob[gv[op_ids], gu[op_ids]] = o_prob
                    tr_ids = np.nonzero(~is_op)[0]
                    for ti in tr_ids.tolist():
                        v_i, u_i = int(gv[ti]), int(gu[ti])
                        y0_i, x0_i = int(y0s[j[ti]]), int(x0s[k[ti]])
                        if shield and not np.any(raw_a[y0_i:y0_i + ph, x0_i:x0_i + pw]):
                            # Fractional overlap can yield visible coverage even
                            # when no visible texel's *center* is in the cell.
                            # Use a contributing source texel, not hidden RGB.
                            left, top = u_i * sx + dx, v_i * sy + dy
                            right, bottom = left + sx, top + sy
                            xs = np.clip(np.arange(math.floor(left), math.ceil(right)), 0, W - 1)
                            ys = np.clip(np.arange(math.floor(top), math.ceil(bottom)), 0, H - 1)
                            xw = np.clip(np.minimum(right, xs+1) - np.maximum(left, xs), 0, 1)
                            yw = np.clip(np.minimum(bottom, ys+1) - np.maximum(top, ys), 0, 1)
                            weights = raw_a[np.ix_(ys, xs)] * yw[:, None] * xw[None, :]
                            if weights.max() > 0:
                                yi, xi = np.unravel_index(weights.argmax(), weights.shape)
                                out[v_i, u_i, :3] = raw_rgb[ys[yi], xs[xi]]
                                guard_report['alpha_guard']['fractional_support_cells'] += 1
                            continue
                        rgb_p, cls_p, alt_p, pr_p = _solve_cell_scalar(
                            raw[y0_i:y0_i + ph, x0_i:x0_i + pw],
                            grad[y0_i:y0_i + ph, x0_i:x0_i + pw],
                            flat_w_img[y0_i:y0_i + ph, x0_i:x0_i + pw],
                            r2_b[ti].reshape(ph, pw),
                            use_arb=use_arb, flat_thr=flat_thr, tau_g=tau_g,
                            sigma_n=sigma_n, min_detail_px=min_detail_px,
                        )
                        out[v_i, u_i, :3] = rgb_p
                        cls_map[v_i, u_i] = cls_p
                        alt_rgb[v_i, u_i] = alt_p
                        win_prob[v_i, u_i] = pr_p

    vis_m = out[..., 3] > 0
    counts = {
        'exact': int(((cls_map == 0) & vis_m).sum()),
        'flat_core': int(((cls_map == 1) & vis_m).sum()),
        'detail_1px': int(((cls_map == 2) & vis_m).sum()),
        'bimodal_clear': int(((cls_map == 3) & vis_m).sum()),
        'bimodal_ambig': int(((cls_map == 4) & vis_m).sum()),
        'tie_resolved': 0,
    }

    # One-pass spatial continuity tie-breaker strictly on ambiguous near-50/50 cells (cls == 4).
    if use_arb and counts['bimodal_ambig'] > 0:
        orig_out = out[..., :3].copy()
        ay, ax = np.nonzero(cls_map == 4)
        for y, x in zip(ay.tolist(), ax.tolist()):
            c_cur = orig_out[y, x].astype(np.float32)
            c_alt = alt_rgb[y, x].astype(np.float32)
            thr = max(14.0, float(np.max(np.abs(c_cur - c_alt))) * 0.40)
            n_cur = 0
            n_alt = 0
            for oy, ox in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = y + oy, x + ox
                if ny < 0 or ny >= h or nx < 0 or nx >= w or out[ny, nx, 3] == 0:
                    continue
                if cls_map[ny, nx] == 4:
                    continue
                nb = orig_out[ny, nx].astype(np.float32)
                dc = float(np.max(np.abs(nb - c_cur)))
                da = float(np.max(np.abs(nb - c_alt)))
                if dc <= thr and dc < da:
                    n_cur += 1
                elif da <= thr and da < dc:
                    n_alt += 1
            if n_cur == 0 and n_alt >= 3 and win_prob[y, x] <= 0.60:
                out[y, x, :3] = alt_rgb[y, x]
                counts['tie_resolved'] += 1

    if alpha_mode == 'area':
        keep = out[..., 3] >= 128
        out[keep, 3] = 255
        out[~keep] = 0
    elif alpha_mode == 'center':
        cx_i = np.clip(np.floor((np.arange(w) + 0.5) * sx + dx).astype(int), 0, W - 1)
        cy_i = np.clip(np.floor((np.arange(h) + 0.5) * sy + dy).astype(int), 0, H - 1)
        pick = raw[cy_i[:, None], cx_i]
        keep = pick[..., 3] >= 128
        was = out[..., 3] >= 128
        out[keep & ~was, :3] = pick[keep & ~was, :3]
        out[keep, 3] = 255
        out[~keep] = 0

    stats = dict(method=method, status='reconstructed', degradation=deg, cells=w * h, counts=counts, **guard_report)
    if not return_confidence_map:
        return Image.fromarray(out), stats

    palette = np.array([
        [42, 200, 118],   # 0: exact
        [80, 190, 120],   # 1: flat_core
        [52, 210, 240],   # 2: detail_1px
        [240, 205, 68],   # 3: bimodal_clear
        [240, 74, 88],    # 4: bimodal_ambig
    ], dtype=np.uint8)
    cmap = palette[cls_map]
    cmap[out[..., 3] == 0] = (24, 28, 36)
    return Image.fromarray(out), stats, Image.fromarray(cmap)
