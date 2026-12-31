"""Unified grid solver with robust exact detection, shear/warp audit, and confidence tiers.

Wraps the core FFT/phase primitives from `grid_recover` without breaking existing APIs.
"""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
from weft.grid_recover import bands, axis_score, exact_grid, rank_grid, _regional_axis


def exact_grid_robust(frames, bounds=(4, 1024), max_height=1024, *, outlier_ratio=0.008):
    """Detect exact integer upscale or noisy-exact upscale (tolerant to stray border/JPEG pixels).

    Returns a dict with `exact_lossless` (True if 100% uniform blocks, NN suffices!) and
    `outlier_edges` count, or None if not an integer enlargement.
    """
    strict = exact_grid(frames, bounds, max_height)
    if strict is not None:
        return dict(strict, exact_lossless=True, outlier_edges=0, method='exact_lossless')
    # Check candidate integer factors p in [2..16] via fraction of RGBA transitions landing on grid.
    W, H = frames[0].size
    if any(im.size != (W, H) for im in frames):
        return None
    sample = frames[:min(3, len(frames))]
    # Accumulate axis-transition masks (fast chunked scan).
    edges_x = np.zeros(W - 1, dtype=np.int32)
    edges_y = np.zeros(H - 1, dtype=np.int32)
    for im in sample:
        a = np.asarray(im if im.mode == 'RGBA' else im.convert('RGBA'))
        for start in range(0, H, 128):
            st = a[start:start + 129]
            edges_x += np.count_nonzero(np.any(st[:, 1:] != st[:, :-1], axis=2), axis=0)
            edges_y[start:start + 128] += np.count_nonzero(np.any(st[1:] != st[:-1], axis=2), axis=1)
    tot_x = int(edges_x.sum())
    tot_y = int(edges_y.sum())
    if tot_x < 12 or tot_y < 12:
        return None
    best = None
    max_p = min(16, W // max(4, bounds[0]), H // 4)
    for step in range(2, max_p + 1):
        if W % step or H % step:
            continue
        w, h = W // step, H // step
        if not (bounds[0] <= w <= bounds[1] and 4 <= h <= max_height):
            continue
        # Count transitions on multiples of `step` (index step-1, 2*step-1, ...)
        on_x = int(edges_x[step - 1::step].sum())
        on_y = int(edges_y[step - 1::step].sum())
        frac_x = on_x / tot_x
        frac_y = on_y / tot_y
        if frac_x >= 1.0 - outlier_ratio and frac_y >= 1.0 - outlier_ratio:
            cov_x = float(np.count_nonzero(edges_x[step - 1::step] > 0) / max(1, w - 1))
            cov_y = float(np.count_nonzero(edges_y[step - 1::step] > 0) / max(1, h - 1))
            if min(cov_x, cov_y) < 0.17:
                continue
            off_count = (tot_x - on_x) + (tot_y - on_y)
            cand = dict(
                size=[w, h],
                offset_px=[0.0, 0.0],
                pitch_px=[step, step],
                score=round(min(frac_x, frac_y), 5),
                axis_signal=[round(frac_x, 5), round(frac_y, 5)],
                coverage=[round(cov_x, 3), round(cov_y, 3)],
                exact=True,
                exact_lossless=False,
                outlier_edges=int(off_count),
                method='exact_noisy',
            )
            # Prefer coarser valid exact root (largest step) to avoid fake 2x subdivisions.
            if best is None or step > best['pitch_px'][0]:
                best = cand
    return best


def shear_audit(im: Image.Image, target_size) -> dict:
    """Measure X phase drift (top vs bottom half) and Y phase drift (left vs right half)."""
    w, h = int(target_size[0]), int(target_size[1])
    a = np.asarray(im if im.mode == 'RGBA' else im.convert('RGBA')).astype(np.float32)
    H, W = a.shape[:2]
    if min(w, h) < 8 or min(H / h, W / w) < 2.2:
        return dict(shear_x_px=0.0, shear_y_px=0.0, distortion_risk='unknown')

    def half_phase(strip, axis, cells):
        arr = strip.transpose(1, 0, 2) if axis == 0 else strip
        arr = arr.copy()
        arr[..., :3] *= arr[..., 3:] / 255.0
        d = np.clip(np.max(np.abs(np.diff(arr, axis=1)), axis=2) - 5.0, 0.0, 60.0).sum(axis=0)
        tot = float(d.sum())
        if tot < 100.0:
            return None
        x = np.arange(1, len(d) + 1)
        z = np.sum(d * np.exp(2j * np.pi * cells * x / (len(d) + 1))) / tot
        g = (len(d) + 1) / cells
        return float(np.angle(z) * g / (2.0 * np.pi)), float(abs(z))

    def circular_delta(p1, p2, pitch):
        d = p1 - p2
        return (d + 0.5 * pitch) % pitch - 0.5 * pitch

    px_t = half_phase(a[:H // 2], 1, w)
    px_b = half_phase(a[H // 2:], 1, w)
    py_l = half_phase(a[:, :W // 2], 0, h)
    py_r = half_phase(a[:, W // 2:], 0, h)
    sx, sy = W / w, H / h
    dx = abs(circular_delta(px_t[0], px_b[0], sx)) if (px_t and px_b and min(px_t[1], px_b[1]) >= 0.20) else 0.0
    dy = abs(circular_delta(py_l[0], py_r[0], sy)) if (py_l and py_r and min(py_l[1], py_r[1]) >= 0.20) else 0.0
    worst = max(dx / max(sx, 1.0), dy / max(sy, 1.0))
    risk = 'high' if worst >= 0.22 else ('moderate' if worst >= 0.10 else 'low')
    if not (px_t and px_b) and not (py_l and py_r):
        risk = 'low_signal'
    return dict(
        shear_x_px=round(dx, 3),
        shear_y_px=round(dy, 3),
        worst_cell_fraction=round(worst, 4),
        distortion_risk=risk,
    )


def solve_rectangular(frames, w_bounds, h_bounds) -> dict | None:
    """Search X and Y cell counts independently for cropped/padded or non-square pixel art."""
    W, H = frames[0].size
    pick = sorted(set(np.linspace(0, len(frames) - 1, min(6, len(frames)), dtype=int)))
    px = np.concatenate([bands(frames[i], 1) for i in pick])
    py = np.concatenate([bands(frames[i], 0) for i in pick])
    x_list = []
    for w in range(max(4, w_bounds[0]), min(int(W / 2.2), w_bounds[1]) + 1):
        cx, dx, kx = axis_score(px, w)
        x_list.append((cx * (0.5 + 0.5 * min(1.0, kx / 0.38)), w, cx, dx, kx))
    y_list = []
    for h in range(max(4, h_bounds[0]), min(int(H / 2.2), h_bounds[1]) + 1):
        cy, dy, ky = axis_score(py, h)
        y_list.append((cy * (0.5 + 0.5 * min(1.0, ky / 0.38)), h, cy, dy, ky))
    if not x_list or not y_list:
        return None
    x_list.sort(key=lambda t: (-t[0], t[1]))
    y_list.sort(key=lambda t: (-t[0], t[1]))
    bx = x_list[0]
    by = y_list[0]
    score = math.sqrt(max(0.0, bx[0] * by[0]))
    cand = dict(
        size=[bx[1], by[1]],
        offset_px=[round(bx[3], 4), round(by[3], 4)],
        pitch_px=[round(W / bx[1], 4), round(H / by[1], 4)],
        score=round(score, 5),
        axis_signal=[round(bx[2], 4), round(by[2], 4)],
        coverage=[round(bx[4], 3), round(by[4], 3)],
        rectangular=True,
    )
    alt_x = next((t[0] for t in x_list[1:] if t[1] % bx[1] != 0), 0.0)
    alt_y = next((t[0] for t in y_list[1:] if t[1] % by[1] != 0), 0.0)
    margin = min(bx[0] - alt_x, by[0] - alt_y)
    supported = (min(bx[2], by[2]) >= 0.32 and min(bx[4], by[4]) >= 0.27 and score >= 0.38 and margin >= 0.06)
    return dict(
        status='supported' if supported else 'ambiguous',
        method='rectangular',
        tested=len(x_list) + len(y_list),
        score_margin=round(margin, 5),
        chosen=cand,
        candidates=[cand],
    )


def classify_confidence(decision: dict) -> str:
    """Map solver output to a single calibrated confidence taxonomy."""
    c = decision.get('chosen') or {}
    if c.get('exact_lossless'):
        return 'exact_lossless'
    if c.get('exact'):
        return 'exact_noisy'
    sig = c.get('axis_signal') or [0.0, 0.0]
    score = float(decision.get('chosen', {}).get('score', 0.0))
    if decision.get('status') == 'supported':
        if decision.get('method') == 'regional':
            return 'regional_irregular'
        if min(sig) >= 0.60 and score >= 0.60:
            return 'periodic_strong'
        return 'periodic_moderate'
    if max(sig) < 0.14 and score < 0.16:
        return 'likely_painterly'
    return 'ambiguous'


def solve_grid(frames, bounds, *, extended_exact=False, adaptive=False, max_height=512,
               allow_rectangular=False, check_harmonics=False) -> dict:
    """Unified entry point returning `rank_grid`-compatible dict + calibrated `confidence` and `shear_audit`."""
    ex = exact_grid_robust(frames, (4, 1024) if extended_exact else bounds, 1024 if extended_exact else max_height)
    if ex and ex['exact_lossless'] and (not adaptive or min(ex['coverage']) > 0.55):
        res = dict(status='supported', method='exact_lossless', tested=1, score_margin=None, chosen=ex, candidates=[ex])
        res['confidence'] = 'exact_lossless'
        res['shear_audit'] = dict(shear_x_px=0.0, shear_y_px=0.0, worst_cell_fraction=0.0, distortion_risk='low')
        return res
    res = rank_grid(frames, bounds, extended_exact=extended_exact, adaptive=adaptive, max_height=max_height)
    if res.get('chosen', {}).get('exact'):
        res['chosen'].setdefault('exact_lossless', True)
        res['chosen'].setdefault('outlier_edges', 0)
    elif ex and not ex['exact_lossless'] and res['status'] == 'ambiguous':
        res = dict(status='supported', method='exact_noisy', tested=res['tested'] + 1,
                   score_margin=None, chosen=ex, candidates=[ex] + res.get('candidates', [])[:9])
    if allow_rectangular and res['status'] == 'ambiguous':
        rect = solve_rectangular(frames, bounds, (bounds[0], max_height))
        if rect and rect['status'] == 'supported':
            res = rect
    # Optional harmonic tie-breaking (2x vs 1x) using detail_rank only when closely rivaled.
    if check_harmonics and res['status'] == 'supported' and not res['chosen'].get('exact'):
        ch = res['chosen']
        w0, h0 = ch['size']
        rivals = [c for c in res.get('candidates', [])[1:6]
                  if c['score'] >= ch['score'] - 0.06 and ((c['size'][0] == w0 * 2) or (w0 == c['size'][0] * 2))]
        if rivals:
            from weft.detail_rank import rerank
            ranked = rerank(frames, dict(chosen=ch, candidates=[ch] + rivals))
            if ranked and ranked[0]['size'] != ch['size'] and ranked[0]['details_score'] > (
                next((r['details_score'] for r in ranked if r['size'] == ch['size']), 0.0) + 0.06
            ):
                res['harmonic_review'] = {'original': ch['size'], 'preferred': ranked[0]['size'], 'candidates': ranked[:4]}
    res['confidence'] = classify_confidence(res)
    res['shear_audit'] = shear_audit(frames[0], res['chosen']['size']) if res.get('chosen') else {}
    return res
