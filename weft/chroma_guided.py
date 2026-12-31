"""Joint Luma x Chroma guided cell reconstruction against JPEG 4:2:0 chroma bleed.

Physical model: JPEG 4:2:0 subsampling blurs chroma (Cb/Cr ~ OKLab a/b) across a wider
radius than luminance (Y ~ OKLab L). By computing edge/flatness weights strictly from
the sharp L channel, we locate the cleanest luma-core inside each cell, then pick the
OBSERVED RAW pixel whose L matches that core while maximizing chroma-neighbor flatness
(zero invented colors, lossless on exact integer grids!).
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
from weft.color_space import oklab
from weft.grade import area_alpha
from weft.cell_reconstruct import _cell_bounds, estimate_degradation


def reconstruct_luma_chroma(
    im: Image.Image,
    target_size,
    *,
    offset=(0.0, 0.0),
    alpha_mode: str = 'preserve',
    return_confidence_map: bool = False,
):
    """Reconstruct native grid using sharp OKLab Luma to guide Chroma selection."""
    raw = np.asarray(im.convert('RGBA'), dtype=np.uint8)
    H, W = raw.shape[:2]
    w, h = int(target_size[0]), int(target_size[1])
    dx, dy = float(offset[0]), float(offset[1])
    sx, sy = W / w, H / h

    # Lossless exact fast-path
    if dx == 0.0 and dy == 0.0 and W % w == 0 and H % h == 0:
        native = raw[::H // h, ::W // w]
        if np.all(raw.reshape(h, H // h, w, W // w, 4) == native[:, None, :, None]):
            out = native.copy()
            if alpha_mode in ('area', 'center'):
                out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
                out[out[..., 3] == 0] = 0
            stats = dict(method='luma_chroma', status='exact_lossless', cells=w * h, counts=dict(exact=w * h))
            if return_confidence_map:
                return Image.fromarray(out), stats, Image.fromarray(np.full((h, w, 3), (42, 200, 118), dtype=np.uint8))
            return Image.fromarray(out), stats

    deg = estimate_degradation(raw, (w, h), offset=(dx, dy))
    sigma_n = max(0.5, float(deg['sigma_noise']))

    # Convert RAW RGB once to OKLab (L: 0..100, a/b: ~-40..40)
    lab = oklab(raw[..., :3], scale=100.0).astype(np.float32)
    L = lab[..., 0]
    ab = lab[..., 1:3]

    # Sharp Luma gradient (NOT polluted by JPEG 4:2:0 chroma bleed!)
    Lp = np.pad(L, ((1, 1), (1, 1)), mode='edge')
    gL = np.maximum(
        np.maximum(np.abs(L - Lp[1:-1, :-2]), np.abs(L - Lp[1:-1, 2:])),
        np.maximum(np.abs(L - Lp[:-2, 1:-1]), np.abs(L - Lp[2:, 1:-1])),
    )
    # Chroma gradient (used to pick interior chroma uncontaminated by 4:2:0 neighbor spill)
    abp = np.pad(ab, ((1, 1), (1, 1), (0, 0)), mode='edge')
    gC = np.maximum(
        np.maximum(np.max(np.abs(ab - abp[1:-1, :-2]), axis=-1), np.max(np.abs(ab - abp[1:-1, 2:]), axis=-1)),
        np.maximum(np.max(np.abs(ab - abp[:-2, 1:-1]), axis=-1), np.max(np.abs(ab - abp[2:, 1:-1]), axis=-1)),
    )
    tau_L = max(1.6, 0.75 * sigma_n)
    w_L = (1.0 / (1.0 + (gL / tau_L) ** 2.2)).astype(np.float32)

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., 3] = area_alpha(raw[..., 3], (w, h), offset=(dx, dy))
    cls_map = np.zeros((h, w), dtype=np.uint8)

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
    counts = {'exact': 0, 'luma_core': 0, 'chroma_guided': 0}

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
            iy, ix = np.nonzero(out[vs[:, None], us, 3] > 0)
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
                cw = np.exp(-2.6 * r2)
                rgb_b = raw_rgb[yy, xx].reshape(len(j), M, 3)

                if raw_has_alpha:
                    pa_b = raw_a[yy, xx].reshape(len(j), M)
                    # Mask out invisible pixels cleanly
                    vis_ok = pa_b == 255
                    has_op = vis_ok.any(axis=1, keepdims=True)
                    vis_ok = np.where(has_op, vis_ok, pa_b >= pa_b.max(axis=1, keepdims=True))
                else:
                    vis_ok = None

                if M == 1:
                    out[gv, gu, :3] = rgb_b[:, 0]
                    counts['exact'] += len(j)
                    continue

                Lb = L[yy, xx].reshape(len(j), M)
                ab_b = ab[yy, xx].reshape(len(j), M, 2)
                gLb = gL[yy, xx].reshape(len(j), M)
                gCb = gC[yy, xx].reshape(len(j), M)
                wLb = w_L[yy, xx].reshape(len(j), M)

                # Step 1: exact uniform check
                span = np.max(rgb_b.max(axis=1).astype(np.int16) - rgb_b.min(axis=1).astype(np.int16), axis=1)
                ex_m = (span == 0) & (vis_ok.all(axis=1) if vis_ok is not None else True)
                if ex_m.any():
                    out[gv[ex_m], gu[ex_m], :3] = rgb_b[ex_m, 0]
                    counts['exact'] += int(ex_m.sum())
                act = np.nonzero(~ex_m)[0]
                if not len(act):
                    continue

                La = Lb[act]
                aba = ab_b[act]
                gLa = gLb[act]
                gCa = gCb[act]
                wLa = wLb[act]
                cwa = cw[act]
                rgbs = rgb_b[act]
                vm = vis_ok[act] if vis_ok is not None else None

                # Step 2: Weighted Luma core target (sharp L channel defines the true material!)
                wt = wLa * cwa
                if vm is not None:
                    wt = np.where(vm, wt, 0.0)
                wsum = wt.sum(axis=1, keepdims=True)
                bad = wsum <= 1e-8
                if bad.any():
                    fb = cwa if vm is None else np.where(vm, cwa, 0.0)
                    wt = np.where(bad, fb, wt)
                    wsum = np.where(bad, fb.sum(axis=1, keepdims=True), wsum)
                wn = wt / np.maximum(wsum, 1e-8)
                L_target = (La * wn).sum(axis=1, keepdims=True)

                # Step 3: Select pixels consistent with L_target (narrow Luma gate!)
                l_diff = np.abs(La - L_target)
                l_gate = l_diff <= np.maximum(4.5, np.min(l_diff, axis=1, keepdims=True) + 3.0)
                if vm is not None:
                    l_gate &= vm
                # Step 4: Among luma-compatible pixels, pick purest chroma (minimum chroma gradient + center bias)
                # Penalize steep gC (4:2:0 bleed) and large distance from chroma-flat center!
                ab_w = np.where(l_gate, np.exp(-0.45 * gCa) * cwa, 0.0)
                ab_sum = ab_w.sum(axis=1, keepdims=True)
                ab_wn = ab_w / np.maximum(ab_sum, 1e-8)
                ab_target = (aba * ab_wn[..., None]).sum(axis=1, keepdims=True)

                # Combined observed-color score: match L_target tightly, match pure ab_target, avoid edge bleed!
                ab_dist = np.sqrt(np.sum((aba - ab_target) ** 2, axis=-1))
                score = 1.6 * l_diff + 1.0 * ab_dist + 0.45 * gLa + 0.85 * gCa - 1.2 * cwa
                if vm is not None:
                    score = np.where(vm, score, 1e9)
                pick = score.argmin(axis=1)
                idx_a = np.arange(len(act))
                out[gv[act], gu[act], :3] = rgbs[idx_a, pick]
                # Classify chroma-guided rescue when cell had stronger chroma gradient than luma gradient
                rescued = gCa.max(axis=1) > (gLa.max(axis=1) * 0.75 + 2.5)
                cls_map[gv[act], gu[act]] = np.where(rescued, 3, 1)
                counts['chroma_guided'] += int(rescued.sum())
                counts['luma_core'] += int((~rescued).sum())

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

    stats = dict(method='luma_chroma', status='reconstructed', degradation=deg, cells=w * h, counts=counts)
    if not return_confidence_map:
        return Image.fromarray(out), stats
    palette = np.array([
        [42, 200, 118],   # 0: exact
        [80, 190, 120],   # 1: luma_core
        [52, 210, 240],   # 2: reserved
        [240, 205, 68],   # 3: chroma_guided (4:2:0 bleed suppressed)
    ], dtype=np.uint8)
    cmap = palette[cls_map]
    cmap[out[..., 3] == 0] = (24, 28, 36)
    return Image.fromarray(out), stats, Image.fromarray(cmap)
