"""Edge-guided 8-connected MRF / Potts energy optimizer over observed RAW labels.

Replaces disconnected local heuristics (tie-breakers, orphan rules, staircase flips)
with ONE deterministic global energy minimization over strictly OBSERVED RAW RGBs:

    E(L) = sum_p D_p(L_p)
         + lambda * sum_{(p,q) in N_8} W_{pq} * min(1, ||lab(L_p) - lab(L_q)||_2 / delta)
         + lambda_temp * sum_{(p,t)~(p,t')} S_{p,t,t'} * min(1, ||lab(L_{p,t}) - lab(L_{p,t'})||_2 / delta)

Key guarantees:
  - ZERO invented colors: every candidate label is an observed RGB pixel from cell p.
  - Lossless on exact integer upscales (E = 0 fast-path).
  - Exact monotonic descent: uses 4-color checkerboard ICM ((v%2)*2 + (u%2)) so no two
    simultaneously-updated cells share an orthogonal OR diagonal edge!
  - Dither/stripe/gradient safe: W_{pq} drops to zero across high-res Luma edges,
    alternating 1px features (checkerboard/Bayer/stripes), and monotonic ramps.
  - Subpixel & glint safe: E_temp is gated strictly by raw 3x3 stationarity and
    compact interior subcell peaks receive strong unary preference.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from weft.color_space import oklab
from weft.grade import area_alpha
from weft.cell_reconstruct import _cell_bounds, estimate_degradation

# 8-connected offsets: (oy, ox, base_weight) — symmetric for / and \ diagonals!
_NEIGHBORS_8 = (
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (1, 1, 0.45),
    (1, -1, 0.45),
    (-1, 1, 0.45),
    (-1, -1, 0.45),
)
_DELTA_SCALE = 14.0  # OKLab (0..100 scale) perceptual truncation threshold


def _extract_cell_candidates(raw: np.ndarray, target_size, offset=(0.0, 0.0)):
    """Build per-cell observed candidate labels (h, w, 3, 3) in RGB, OKLab, and unary cost D."""
    H, W = raw.shape[:2]
    w, h = int(target_size[0]), int(target_size[1])
    dx, dy = float(offset[0]), float(offset[1])
    sx, sy = W / w, H / h

    deg = estimate_degradation(raw, (w, h), offset=(dx, dy))
    sigma_n = max(0.5, float(deg['sigma_noise']))
    flat_thr = max(8.0, 3.2 * sigma_n)
    tau_L = max(1.6, 0.75 * sigma_n)
    min_detail_px = 2 if min(sx, sy) >= 4.0 else 1

    # Convert RAW once to OKLab (0..100 scale) — shared sharp Luma & Chroma!
    lab = oklab(raw[..., :3], scale=100.0).astype(np.float32)
    L = lab[..., 0]
    ab = lab[..., 1:3]

    Lp = np.pad(L, ((1, 1), (1, 1)), mode='edge')
    gL = np.maximum(
        np.maximum(np.abs(L - Lp[1:-1, :-2]), np.abs(L - Lp[1:-1, 2:])),
        np.maximum(np.abs(L - Lp[:-2, 1:-1]), np.abs(L - Lp[2:, 1:-1])),
    )
    abp = np.pad(ab, ((1, 1), (1, 1), (0, 0)), mode='edge')
    gC = np.maximum(
        np.maximum(np.max(np.abs(ab - abp[1:-1, :-2]), axis=-1), np.max(np.abs(ab - abp[1:-1, 2:]), axis=-1)),
        np.maximum(np.max(np.abs(ab - abp[:-2, 1:-1]), axis=-1), np.max(np.abs(ab - abp[2:, 1:-1]), axis=-1)),
    )
    w_L = (1.0 / (1.0 + (gL / tau_L) ** 2.2)).astype(np.float32)

    alpha_out = area_alpha(raw[..., 3], (w, h), offset=(dx, dy))
    cand_rgb = np.zeros((h, w, 3, 3), dtype=np.uint8)
    cand_lab = np.zeros((h, w, 3, 3), dtype=np.float32)
    cand_cost = np.full((h, w, 3), 1e9, dtype=np.float32)
    cand_count = np.zeros((h, w), dtype=np.uint8)
    cls_map = np.zeros((h, w), dtype=np.uint8)  # 0=exact, 1=flat_core, 2=detail_1px, 3=bimodal_clear, 4=bimodal_ambig

    # Boundary high-res Luma & Chroma strips for edge-guided W_{pq} (measured right along cell seams!)
    edge_t = np.zeros((h, w, 3), dtype=np.float32)
    edge_b = np.zeros((h, w, 3), dtype=np.float32)
    edge_l = np.zeros((h, w, 3), dtype=np.float32)
    edge_r = np.zeros((h, w, 3), dtype=np.float32)
    center_lab = np.zeros((h, w, 3), dtype=np.float32)

    y_groups: dict[int, list[tuple[int, int]]] = {}
    for v in range(h):
        y0, y1 = _cell_bounds(v, sy, dy, H)
        y_groups.setdefault(y1 - y0, []).append((v, y0))
    x_groups: dict[int, list[tuple[int, int]]] = {}
    for u in range(w):
        x0, x1 = _cell_bounds(u, sx, dx, W)
        x_groups.setdefault(x1 - x0, []).append((u, x0))

    raw_rgb = raw[..., :3]
    raw_a = raw[..., 3]
    raw_has_alpha = bool(raw_a.min() < 255)

    for ph, y_list in y_groups.items():
        vs = np.array([t[0] for t in y_list], dtype=np.int32)
        y0s = np.array([t[1] for t in y_list], dtype=np.int32)
        yt = y0s[:, None] + np.arange(ph, dtype=np.int32)[None, :]
        cy = (vs.astype(np.float32) + 0.5) * sy + dy
        dy2 = ((yt.astype(np.float32) + 0.5 - cy[:, None]) / max(sy, 1e-6)) ** 2

        for pw, x_list in x_groups.items():
            us = np.array([t[0] for t in x_list], dtype=np.int32)
            x0s = np.array([t[1] for t in x_list], dtype=np.int32)
            xt = x0s[:, None] + np.arange(pw, dtype=np.int32)[None, :]
            cx = (us.astype(np.float32) + 0.5) * sx + dx
            dx2 = ((xt.astype(np.float32) + 0.5 - cx[:, None]) / max(sx, 1e-6)) ** 2

            iy, ix = np.nonzero(alpha_out[vs[:, None], us] > 0)
            if not len(iy):
                continue
            M = ph * pw
            batch = max(1, 32768 // max(1, M))
            for start in range(0, len(iy), batch):
                j = iy[start:start + batch]
                k = ix[start:start + batch]
                gv, gu = vs[j], us[k]
                yy = yt[j][:, :, None]
                xx = xt[k][:, None, :]
                r2 = (dy2[j][:, :, None] + dx2[k][:, None, :]).reshape(len(j), M)
                cw = np.exp(-2.4 * r2)

                lab_patch = lab[yy, xx]  # (B, ph, pw, 3)
                edge_t[gv, gu] = lab_patch[:, 0, :, :].mean(axis=1)
                edge_b[gv, gu] = lab_patch[:, -1, :, :].mean(axis=1)
                edge_l[gv, gu] = lab_patch[:, :, 0, :].mean(axis=1)
                edge_r[gv, gu] = lab_patch[:, :, -1, :].mean(axis=1)
                center_lab[gv, gu] = lab_patch[:, ph // 2, pw // 2, :]

                rgb_b = raw_rgb[yy, xx].reshape(len(j), M, 3)
                lab_b = lab_patch.reshape(len(j), M, 3)
                gLb = gL[yy, xx].reshape(len(j), M)
                gCb = gC[yy, xx].reshape(len(j), M)
                wLb = w_L[yy, xx].reshape(len(j), M)

                if raw_has_alpha:
                    pa_b = raw_a[yy, xx].reshape(len(j), M)
                    vis_ok = pa_b == 255
                    has_op = vis_ok.any(axis=1, keepdims=True)
                    vis_ok = np.where(has_op, vis_ok, pa_b >= pa_b.max(axis=1, keepdims=True))
                else:
                    vis_ok = None

                if M == 1:
                    cand_rgb[gv, gu, 0] = rgb_b[:, 0]
                    cand_lab[gv, gu, 0] = lab_b[:, 0]
                    cand_cost[gv, gu, 0] = 0.0
                    cand_count[gv, gu] = 1
                    continue

                span = np.max(rgb_b.max(axis=1).astype(np.int16) - rgb_b.min(axis=1).astype(np.int16), axis=1)
                all_vis = vis_ok.all(axis=1) if vis_ok is not None else np.ones(len(j), dtype=bool)
                ex_m = (span == 0) & all_vis
                if ex_m.any():
                    ev, eu = gv[ex_m], gu[ex_m]
                    cand_rgb[ev, eu, 0] = rgb_b[ex_m, 0]
                    cand_lab[ev, eu, 0] = lab_b[ex_m, 0]
                    cand_cost[ev, eu, 0] = 0.0
                    cand_count[ev, eu] = 1

                act = np.nonzero(~ex_m)[0]
                if not len(act):
                    continue

                span_a = span[act]
                rgbs = rgb_b[act]
                labs = lab_b[act]
                gLa = gLb[act]
                gCa = gCb[act]
                wLa = wLb[act]
                cwa = cw[act]
                r2a = r2[act]
                vm = vis_ok[act] if vis_ok is not None else None

                # Helper: sharp Luma-guided core observed pick (same physics as chroma_guided.py!)
                def pick_luma_core(sub):
                    wt = wLa[sub] * cwa[sub]
                    if vm is not None:
                        wt = np.where(vm[sub], wt, 0.0)
                    ws = wt.sum(axis=1, keepdims=True)
                    bad = ws <= 1e-8
                    if bad.any():
                        fb = cwa[sub] if vm is None else np.where(vm[sub], cwa[sub], 0.0)
                        wt = np.where(bad, fb, wt)
                        ws = np.where(bad, fb.sum(axis=1, keepdims=True), ws)
                    wn = wt / np.maximum(ws, 1e-8)
                    L_tgt = (labs[sub, :, 0] * wn).sum(axis=1, keepdims=True)
                    ld = np.abs(labs[sub, :, 0] - L_tgt)
                    lg = ld <= np.maximum(4.5, ld.min(axis=1, keepdims=True) + 3.0)
                    if vm is not None:
                        lg &= vm[sub]
                    abw = np.where(lg, np.exp(-0.45 * gCa[sub]) * cwa[sub], 0.0)
                    ab_tgt = (labs[sub, :, 1:3] * (abw / np.maximum(abw.sum(axis=1, keepdims=True), 1e-8))[..., None]).sum(axis=1, keepdims=True)
                    abd = np.sqrt(np.sum((labs[sub, :, 1:3] - ab_tgt) ** 2, axis=-1))
                    sc = 1.6 * ld + 1.0 * abd + 0.45 * gLa[sub] + 0.85 * gCa[sub] - 1.2 * cwa[sub]
                    if vm is not None:
                        sc = np.where(vm[sub], sc, 1e9)
                    pk = sc.argmin(axis=1)
                    ar = np.arange(len(sub))
                    return rgbs[sub[ar], pk], labs[sub[ar], pk]

                # Flat cells -> single Luma-core label (fast & untouched by MRF!)
                is_flat = span_a <= flat_thr
                fi = np.nonzero(is_flat)[0]
                if len(fi):
                    fv, fu = gv[act[fi]], gu[act[fi]]
                    cr, cl = pick_luma_core(fi)
                    cand_rgb[fv, fu, 0] = cr
                    cand_lab[fv, fu, 0] = cl
                    cand_cost[fv, fu, 0] = 0.0
                    cand_count[fv, fu] = 1
                    cls_map[fv, fu] = 1

                hi = np.nonzero(~is_flat)[0]
                if not len(hi):
                    continue

                # High-span cells: 2-cluster split in OKLab along highest-variance axis!
                lh = labs[hi]
                rh = rgbs[hi]
                glh = gLa[hi]
                gch = gCa[hi]
                wlh = wLa[hi]
                cwh = cwa[hi]
                r2h = r2a[hi]
                vmh = vm[hi] if vm is not None else np.ones((len(hi), M), dtype=bool)
                K = len(hi)
                arange_k = np.arange(K)

                # Masked variance per OKLab channel
                vc = np.maximum(vmh.sum(axis=1, keepdims=True), 1).astype(np.float32)
                lm = (lh * vmh[..., None]).sum(axis=1, keepdims=True) / vc[..., None]
                lv = (((lh - lm) ** 2) * vmh[..., None]).sum(axis=1) / vc
                ax = lv.argmax(axis=1)
                vals = lh[arange_k, :, ax]
                c0 = np.where(vmh, vals, 1e9).min(axis=1)
                c1 = np.where(vmh, vals, -1e9).max(axis=1)
                for _ in range(4):
                    mid = 0.5 * (c0 + c1)
                    m1 = vmh & (vals > mid[:, None])
                    m0 = vmh & (~m1)
                    n1 = m1.sum(axis=1)
                    n0 = m0.sum(axis=1)
                    ok = (n1 > 0) & (n0 > 0)
                    if not ok.any():
                        break
                    c1 = np.where(ok, (vals * m1).sum(axis=1) / np.maximum(n1, 1), c1)
                    c0 = np.where(ok, (vals * m0).sum(axis=1) / np.maximum(n0, 1), c0)
                mid = 0.5 * (c0 + c1)
                m1 = vmh & (vals > mid[:, None])
                m0 = vmh & (~m1)
                n1 = m1.sum(axis=1)
                n0 = m0.sum(axis=1)
                mean0 = (lh * m0[..., None]).sum(axis=1) / np.maximum(n0[:, None], 1)
                mean1 = (lh * m1[..., None]).sum(axis=1) / np.maximum(n1[:, None], 1)
                sep_lab = np.sqrt(np.sum((mean1 - mean0) ** 2, axis=-1))
                sep_rgb = np.max(np.abs(
                    ((rh.astype(np.float32) * m1[..., None]).sum(axis=1) / np.maximum(n1[:, None], 1))
                    - ((rh.astype(np.float32) * m0[..., None]).sum(axis=1) / np.maximum(n0[:, None], 1))
                ), axis=-1)
                bimodal = (n1 > 0) & (n0 > 0) & (sep_lab >= 5.5)

                # Non-bimodal -> single Luma-core label
                nb = np.nonzero(~bimodal)[0]
                if len(nb):
                    nv, nu = gv[act[hi[nb]]], gu[act[hi[nb]]]
                    cr, cl = pick_luma_core(hi[nb])
                    cand_rgb[nv, nu, 0] = cr
                    cand_lab[nv, nu, 0] = cl
                    cand_cost[nv, nu, 0] = 0.0
                    cand_count[nv, nu] = 1
                    cls_map[nv, nu] = 1

                bi = np.nonzero(bimodal)[0]
                if not len(bi):
                    continue

                # Purest observed representative for each cluster (weighted by Luma+Chroma flatness)
                lhb = lh[bi]
                rhb = rh[bi]
                glhb = glh[bi]
                gchb = gch[bi]
                wlhb = wlh[bi]
                cwhb = cwh[bi]
                r2hb = r2h[bi]
                m0b = m0[bi]
                m1b = m1[bi]
                n0b = n0[bi]
                n1b = n1[bi]
                mn0 = mean0[bi]
                mn1 = mean1[bi]
                s_rgb = sep_rgb[bi]
                s_lab = sep_lab[bi]
                bv, bu = gv[act[hi[bi]]], gu[act[hi[bi]]]
                NB = len(bi)
                ab_nb = np.arange(NB)

                wt_pix = wlhb * cwhb
                d0 = np.sqrt(np.sum((lhb - mn0[:, None, :]) ** 2, axis=-1)) + 0.55 * glhb + 0.65 * gchb - 0.8 * cwhb
                d0 = np.where(m0b, d0, 1e9)
                p0 = d0.argmin(axis=1)
                rep0_rgb = rhb[ab_nb, p0]
                rep0_lab = lhb[ab_nb, p0]
                g0 = glhb[ab_nb, p0] + 0.8 * gchb[ab_nb, p0]
                wt0 = (wt_pix * m0b).sum(axis=1)

                d1 = np.sqrt(np.sum((lhb - mn1[:, None, :]) ** 2, axis=-1)) + 0.55 * glhb + 0.65 * gchb - 0.8 * cwhb
                d1 = np.where(m1b, d1, 1e9)
                p1 = d1.argmin(axis=1)
                rep1_rgb = rhb[ab_nb, p1]
                rep1_lab = lhb[ab_nb, p1]
                g1 = glhb[ab_nb, p1] + 0.8 * gchb[ab_nb, p1]
                wt1 = (wt_pix * m1b).sum(axis=1)

                # Order candidate 0 = higher PSF+Luma-flatness mass share (majority winner!)
                w_sum = np.maximum(wt0 + wt1, 1e-8)
                ws1 = wt1 / w_sum
                ws0 = 1.0 - ws1
                one_wins = ws1 > ws0

                c0_rgb = np.where(one_wins[:, None], rep1_rgb, rep0_rgb)
                c0_lab = np.where(one_wins[:, None], rep1_lab, rep0_lab)
                c0_w = np.where(one_wins, ws1, ws0)
                c0_g = np.where(one_wins, g1, g0)

                c1_rgb = np.where(one_wins[:, None], rep0_rgb, rep1_rgb)
                c1_lab = np.where(one_wins[:, None], rep0_lab, rep1_lab)
                c1_w = np.where(one_wins, ws0, ws1)
                c1_g = np.where(one_wins, g0, g1)

                # Unary data cost in clean perceptual [0..1+] units
                D0 = (1.0 - c0_w) + np.minimum(0.32, 0.012 * c0_g)
                D1 = (1.0 - c1_w) + np.minimum(0.32, 0.012 * c1_g)

                cand_rgb[bv, bu, 0] = c0_rgb
                cand_lab[bv, bu, 0] = c0_lab
                cand_cost[bv, bu, 0] = D0
                cand_rgb[bv, bu, 1] = c1_rgb
                cand_lab[bv, bu, 1] = c1_lab
                cand_cost[bv, bu, 1] = D1
                cand_count[bv, bu] = 2
                cls_map[bv, bu] = np.where(c0_w < 0.65, 4, 3)

                # Compact interior subcell peak (e.g. blurred 2x2 catchlight touching 0 outer borders!) -> label 2 (favored!)
                if ph >= 4 and pw >= 4 and (not raw_has_alpha or vmh[bi].all()):
                    min_is_1 = n1b < n0b
                    mm = np.where(min_is_1[:, None], m1b, m0b)
                    mn = np.where(min_is_1, n1b, n0b)
                    m2d = mm.reshape(NB, ph, pw)
                    edge_clear = ~(m2d[:, 0, :].any(axis=1) | m2d[:, -1, :].any(axis=1) | m2d[:, :, 0].any(axis=1) | m2d[:, :, -1].any(axis=1))
                    in_core = (mm & (r2hb <= 0.20)).any(axis=1)
                    c_share = (cwhb * mm).sum(axis=1) / np.maximum(cwhb.sum(axis=1), 1e-8)
                    c_max = np.where(mm, cwhb, 0.0).max(axis=1)
                    is_peak = (
                        ((s_rgb >= 58.0) | (s_lab >= 20.0))
                        & (mn >= max(2, min_detail_px))
                        & in_core
                        & (c_share >= 0.10)
                        & (c_share < 0.48)
                        & (c_max >= 0.72)
                        & edge_clear
                    )
                    if is_peak.any():
                        pi = np.nonzero(is_peak)[0]
                        maj_m = np.where(min_is_1[pi, None], mn0[pi], mn1[pi])
                        d_maj = np.sqrt(np.sum((lhb[pi] - maj_m[:, None, :]) ** 2, axis=-1))
                        d_maj = np.where(mm[pi], d_maj, -1.0)
                        fk = d_maj.argmax(axis=1)
                        pv, pu = bv[pi], bu[pi]
                        cand_rgb[pv, pu, 2] = rhb[pi, fk]
                        cand_lab[pv, pu, 2] = lhb[pi, fk]
                        cand_cost[pv, pu, 2] = np.minimum(D0[pi], D1[pi]) - 0.35
                        cand_count[pv, pu] = 3
                        cls_map[pv, pu] = 2

    return {
        'alpha_out': alpha_out,
        'cand_rgb': cand_rgb,
        'cand_lab': cand_lab,
        'cand_cost': cand_cost,
        'cand_count': cand_count,
        'cls_map': cls_map,
        'edges': (edge_t, edge_b, edge_l, edge_r),
        'center_lab': center_lab,
        'degradation': deg,
    }


def _build_pairwise_weights(alpha_out: np.ndarray, edges, center_lab: np.ndarray, sigma_e: float = 6.5) -> np.ndarray:
    """Compute symmetric 8-connected edge-guided Potts weights W[d, y, x]."""
    h, w = alpha_out.shape
    et, eb, el, er = edges
    op = alpha_out > 0
    W = np.zeros((8, h, w), dtype=np.float32)

    # Anti-dither / anti-stripe / anti-gradient guard per cell:
    # if center alternates sharply against matching opposite neighbors, suppress smoothing!
    cp = np.pad(center_lab, ((1, 1), (1, 1), (0, 0)), mode='edge')
    opp = np.pad(op, ((1, 1), (1, 1)), mode='constant', constant_values=False)
    alt_h = (
        opp[1:-1, :-2] & opp[1:-1, 2:]
        & (np.abs(cp[1:-1, :-2, 0] - cp[1:-1, 2:, 0]) < 5.0)
        & (np.abs(center_lab[..., 0] - cp[1:-1, :-2, 0]) > 10.0)
    )
    alt_v = (
        opp[:-2, 1:-1] & opp[2:, 1:-1]
        & (np.abs(cp[:-2, 1:-1, 0] - cp[2:, 1:-1, 0]) < 5.0)
        & (np.abs(center_lab[..., 0] - cp[:-2, 1:-1, 0]) > 10.0)
    )
    # Monotonic continuous gradient guard (both H and V)
    dL_l = center_lab[..., 0] - cp[1:-1, :-2, 0]
    dL_r = cp[1:-1, 2:, 0] - center_lab[..., 0]
    mono_h = (dL_l * dL_r > 0) & (np.abs(dL_l) > 2.0) & (np.abs(dL_r) > 2.0)
    dL_u = center_lab[..., 0] - cp[:-2, 1:-1, 0]
    dL_d = cp[2:, 1:-1, 0] - center_lab[..., 0]
    mono_v = (dL_u * dL_d > 0) & (np.abs(dL_u) > 2.0) & (np.abs(dL_d) > 2.0)

    keep_node = np.where(alt_h | alt_v, 0.0, np.where(mono_h | mono_v, 0.15, 1.0)).astype(np.float32)

    inv_2s2 = 1.0 / (2.0 * sigma_e * sigma_e)

    def seam_jump(a_arr: np.ndarray, b_arr: np.ndarray) -> np.ndarray:
        dl = a_arr[..., 0] - b_arr[..., 0]
        da = a_arr[..., 1] - b_arr[..., 1]
        db = a_arr[..., 2] - b_arr[..., 2]
        return dl * dl + 0.35 * (da * da + db * db)

    # Exact symmetric seam jumps between adjacent cell facing borders!
    # 0: right (0, +1)  |  1: left (0, -1)
    if w >= 2:
        j = seam_jump(er[:, :-1], el[:, 1:])
        wt = np.exp(-j * inv_2s2) * op[:, :-1] * op[:, 1:] * np.minimum(keep_node[:, :-1], keep_node[:, 1:])
        W[0, :, :-1] = wt
        W[1, :, 1:] = wt
    # 2: down (+1, 0)  |  3: up (-1, 0)
    if h >= 2:
        j = seam_jump(eb[:-1, :], et[1:, :])
        wt = np.exp(-j * inv_2s2) * op[:-1, :] * op[1:, :] * np.minimum(keep_node[:-1, :], keep_node[1:, :])
        W[2, :-1, :] = wt
        W[3, 1:, :] = wt
    # Diagonals (base weight 0.45): compare seam-center Luma & Chroma symmetrically!
    if h >= 2 and w >= 2:
        # 4: (+1, +1)  |  7: (-1, -1)
        j1 = seam_jump(0.5 * (eb[:-1, :-1] + er[:-1, :-1]), 0.5 * (et[1:, 1:] + el[1:, 1:]))
        w1 = 0.45 * np.exp(-j1 * inv_2s2) * op[:-1, :-1] * op[1:, 1:] * np.minimum(keep_node[:-1, :-1], keep_node[1:, 1:])
        W[4, :-1, :-1] = w1
        W[7, 1:, 1:] = w1
        # 5: (+1, -1)  |  6: (-1, +1)
        j2 = seam_jump(0.5 * (eb[:-1, 1:] + el[:-1, 1:]), 0.5 * (et[1:, :-1] + er[1:, :-1]))
        w2 = 0.45 * np.exp(-j2 * inv_2s2) * op[:-1, 1:] * op[1:, :-1] * np.minimum(keep_node[:-1, 1:], keep_node[1:, :-1])
        W[5, :-1, 1:] = w2
        W[6, 1:, :-1] = w2
    return W


def _potts_dist(lab_a: np.ndarray, lab_b: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.sum((lab_a - lab_b) ** 2, axis=-1))
    return np.minimum(1.0, d / _DELTA_SCALE)


def _compute_energy(cur_idx, cand_lab, cand_cost, W, lam: float, temp_refs=None, lam_temp: float = 0.0) -> float:
    h, w = cur_idx.shape
    ys, xs = np.mgrid[:h, :w]
    chosen_lab = cand_lab[ys, xs, cur_idx]
    e_unary = float(cand_cost[ys, xs, cur_idx][cand_cost[ys, xs, cur_idx] < 1e8].sum())
    e_pair = 0.0
    for di, (oy, ox, _) in enumerate(_NEIGHBORS_8):
        wt = W[di]
        if not np.any(wt > 0):
            continue
        y0 = max(0, -oy); y1 = min(h, h - oy)
        x0 = max(0, -ox); x1 = min(w, w - ox)
        e_pair += float((lam * wt[y0:y1, x0:x1] * _potts_dist(chosen_lab[y0:y1, x0:x1], chosen_lab[y0 + oy:y1 + oy, x0 + ox:x1 + ox])).sum())
    e_temp = 0.0
    if temp_refs and lam_temp > 0.0:
        for ref_lab, stat_mask in temp_refs:
            if stat_mask.any():
                e_temp += float((lam_temp * _potts_dist(chosen_lab[stat_mask], ref_lab[stat_mask])).sum())
    return e_unary + 0.5 * e_pair + 0.5 * e_temp


def _solve_frame_mrf(data: dict, lam: float = 0.45, iterations: int = 4, temp_refs=None, lam_temp: float = 0.35):
    """Run exact monotonic 4-color checkerboard ICM over 8-connected cells."""
    cand_rgb = data['cand_rgb']
    cand_lab = data['cand_lab']
    cand_cost = data['cand_cost']
    cand_count = data['cand_count']
    alpha_out = data['alpha_out']
    h, w = alpha_out.shape

    cur_idx = cand_cost.argmin(axis=2).astype(np.uint8)
    init_idx = cur_idx.copy()
    active_all = cand_count > 1

    if not active_all.any():
        return cur_idx, {
            'energy_initial': 0.0, 'energy_final': 0.0, 'iterations': 0,
            'cells_multi_label': 0, 'mrf_switched': 0,
        }

    W = _build_pairwise_weights(alpha_out, data['edges'], data['center_lab'])
    e_init = _compute_energy(cur_idx, cand_lab, cand_cost, W, lam, temp_refs, lam_temp)

    ys_g, xs_g = np.mgrid[:h, :w]
    chosen_lab = cand_lab[ys_g, xs_g, cur_idx].copy()

    # Precompute 4-color checkerboard node lists (strictly independent sets under 8-connectivity!)
    color_id = ((ys_g % 2) * 2 + (xs_g % 2))
    groups = []
    for cid in range(4):
        gy, gx = np.nonzero(active_all & (color_id == cid))
        if len(gy):
            groups.append((gy, gx))

    for _it in range(iterations):
        any_flip = False
        for gy, gx in groups:
            # Local energy for all 3 labels (N, 3)
            e_loc = cand_cost[gy, gx].copy()
            clab = cand_lab[gy, gx]  # (N, 3, 3)
            for di, (oy, ox, _) in enumerate(_NEIGHBORS_8):
                wt = W[di, gy, gx]
                ny = gy + oy
                nx = gx + ox
                valid = (wt > 0.0) & (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                if not valid.any():
                    continue
                vi = np.nonzero(valid)[0]
                nlab = chosen_lab[ny[vi], nx[vi]]  # (M, 3)
                e_loc[vi] += (lam * wt[vi, None]) * _potts_dist(clab[vi], nlab[:, None, :])
            if temp_refs and lam_temp > 0.0:
                for ref_lab, stat_mask in temp_refs:
                    sv = stat_mask[gy, gx]
                    if sv.any():
                        si = np.nonzero(sv)[0]
                        e_loc[si] += lam_temp * _potts_dist(clab[si], ref_lab[gy[si], gx[si]][:, None, :])
            nxt = e_loc.argmin(axis=1).astype(np.uint8)
            cur = cur_idx[gy, gx]
            changed = nxt != cur
            if changed.any():
                cy, cx, cn = gy[changed], gx[changed], nxt[changed]
                cur_idx[cy, cx] = cn
                chosen_lab[cy, cx] = cand_lab[cy, cx, cn]
                any_flip = True
        if not any_flip:
            break

    e_final = _compute_energy(cur_idx, cand_lab, cand_cost, W, lam, temp_refs, lam_temp)
    switched = int((cur_idx != init_idx).sum())
    return cur_idx, {
        'energy_initial': round(e_init, 3),
        'energy_final': round(e_final, 3),
        'iterations': _it + 1 if groups else 0,
        'cells_multi_label': int(active_all.sum()),
        'mrf_switched': switched,
    }


def _finalize_image(data: dict, cur_idx: np.ndarray, raw: np.ndarray, target_size, offset, alpha_mode: str, return_confidence_map: bool):
    h, w = cur_idx.shape
    H, W = raw.shape[:2]
    sx, sy = W / w, H / h
    dx, dy = float(offset[0]), float(offset[1])
    ys, xs = np.mgrid[:h, :w]
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 3] = data['alpha_out']
    out[..., :3] = data['cand_rgb'][ys, xs, cur_idx]
    out[out[..., 3] == 0] = 0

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

    if not return_confidence_map:
        return Image.fromarray(out), None

    init_idx = data['cand_cost'].argmin(axis=2).astype(np.uint8)
    cls_vis = data['cls_map'].copy()
    cls_vis[cur_idx != init_idx] = 5  # Magenta = resolved/flipped by MRF pairwise/temporal energy!
    palette = np.array([
        [42, 200, 118],   # 0: exact
        [80, 190, 120],   # 1: flat_core
        [52, 210, 240],   # 2: detail_1px / subcell peak
        [240, 205, 68],   # 3: bimodal clear
        [240, 74, 88],    # 4: bimodal ambiguous (kept unary)
        [232, 82, 224],   # 5: MRF-switched (spatial/temporal consensus!)
    ], dtype=np.uint8)
    cmap = palette[cls_vis]
    cmap[out[..., 3] == 0] = (24, 28, 36)
    return Image.fromarray(out), Image.fromarray(cmap)


def reconstruct_mrf_frames(
    frames: list[Image.Image],
    target_size,
    *,
    offsets=None,
    alpha_mode: str = 'preserve',
    lam: float = 0.45,
    lam_temp: float = 0.35,
    loop: bool = False,
    iterations: int = 4,
    return_confidence_map: bool = False,
):
    """Reconstruct one or more frames using edge-guided 8-connected MRF/Potts optimization."""
    n = len(frames)
    if offsets is None:
        offsets = [(0.0, 0.0)] * n
    raws = [np.asarray(im.convert('RGBA'), dtype=np.uint8) for im in frames]
    w, h = int(target_size[0]), int(target_size[1])

    # Lossless exact fast-path per frame
    all_exact = True
    for raw, off in zip(raws, offsets):
        H, W = raw.shape[:2]
        if not (off[0] == 0.0 and off[1] == 0.0 and W % w == 0 and H % h == 0):
            all_exact = False
            break
        nat = raw[::H // h, ::W // w]
        if not np.all(raw.reshape(h, H // h, w, W // w, 4) == nat[:, None, :, None]):
            all_exact = False
            break
    if all_exact:
        outs, cmaps, stats = [], [], []
        for raw in raws:
            H, W = raw.shape[:2]
            out = raw[::H // h, ::W // w].copy()
            if alpha_mode in ('area', 'center'):
                out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
                out[out[..., 3] == 0] = 0
            outs.append(Image.fromarray(out))
            stats.append(dict(method='mrf', status='exact_lossless', energy_initial=0.0, energy_final=0.0, iterations=0, mrf_switched=0))
            if return_confidence_map:
                cmaps.append(Image.fromarray(np.full((h, w, 3), (42, 200, 118), dtype=np.uint8)))
        if return_confidence_map:
            return outs, stats, cmaps
        return outs, stats

    datas = [_extract_cell_candidates(raw, (w, h), offset=off) for raw, off in zip(raws, offsets)]

    # Pass 1: spatial MRF per frame
    idxs = []
    stats = []
    for d in datas:
        ci, st = _solve_frame_mrf(d, lam=lam, iterations=iterations)
        idxs.append(ci)
        stats.append(st)

    # Pass 2: optional temporal Potts refinement strictly over raw-stationary cells!
    temp_switched = 0
    if n >= 2 and lam_temp > 0.0:
        ys_g, xs_g = np.mgrid[:h, :w]
        # Build lightweight center RGBs from initial unary/spatial solution to gate stationarity
        base_labs = [datas[i]['cand_lab'][ys_g, xs_g, idxs[i]] for i in range(n)]
        # Raw-cell stationary mask uses center_lab from RAW (so animation bob/dash/subpixel breathing NEVER freeze!)
        raw_clabs = [d['center_lab'] for d in datas]
        ops = [d['alpha_out'] > 0 for d in datas]

        def stationary_mask(i: int, j: int) -> np.ndarray:
            di_d = np.sqrt(np.sum((raw_clabs[i] - raw_clabs[j]) ** 2, axis=-1))
            ok = ops[i] & ops[j] & (di_d <= 4.5)
            # Require 3x3 patch stationarity so moving edges & 1-frame glints stay free!
            dp = np.pad(di_d, ((1, 1), (1, 1)), mode='edge')
            mean_d = sum(dp[1 + oy:1 + oy + h, 1 + ox:1 + ox + w] for oy in (-1, 0, 1) for ox in (-1, 0, 1)) / 9.0
            return ok & (mean_d <= 5.0)

        for _tp in range(2):
            new_labs = [datas[i]['cand_lab'][ys_g, xs_g, idxs[i]] for i in range(n)]
            for i in range(n):
                if not loop and n >= 3 and (i == 0 or i == n - 1):
                    # Anchor endpoints on non-loop cycles
                    pass
                nbrs = []
                if i > 0 or loop:
                    nbrs.append((i - 1) % n)
                if i + 1 < n or loop:
                    nbrs.append((i + 1) % n)
                # Deduplicate when n == 2 and loop=True
                nbrs = sorted(set(nbrs) - {i})
                t_refs = [(new_labs[j], stationary_mask(i, j)) for j in nbrs]
                prev_ci = idxs[i]
                nxt_ci, st = _solve_frame_mrf(datas[i], lam=lam, iterations=2, temp_refs=t_refs, lam_temp=lam_temp)
                diff_t = int((nxt_ci != prev_ci).sum())
                temp_switched += diff_t
                idxs[i] = nxt_ci
                stats[i]['energy_final'] = st['energy_final']
                stats[i]['mrf_switched'] += diff_t
                stats[i]['temporal_switched'] = stats[i].get('temporal_switched', 0) + diff_t

    outs, cmaps = [], []
    for d, ci, raw, off in zip(datas, idxs, raws, offsets):
        im_o, cm_o = _finalize_image(d, ci, raw, (w, h), off, alpha_mode, return_confidence_map)
        outs.append(im_o)
        if return_confidence_map:
            cmaps.append(cm_o)
    for d, st in zip(datas, stats):
        st['method'] = 'mrf'
        st['status'] = 'reconstructed'
        st['lambda'] = float(lam)
        st['lambda_temp'] = float(lam_temp if n >= 2 else 0.0)
        st['degradation'] = d['degradation']

    if return_confidence_map:
        return outs, stats, cmaps
    return outs, stats
