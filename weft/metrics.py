"""Quantitative quality, temporal flicker, baseline drift, and NN-comparison helpers."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def count_unique_opaque_rgb(frames) -> int:
    """Count distinct RGB colors among alpha==255 pixels across all frames."""
    chunks = []
    for im in frames:
        a = np.asarray(im.convert('RGBA'))
        op = a[..., 3] == 255
        if op.any():
            chunks.append(a[op, :3])
    if not chunks:
        return 0
    rgb = np.concatenate(chunks, axis=0)
    packed = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2]
    return int(len(np.unique(packed)))


def animation_metrics(frames, *, loop: bool = False) -> dict | None:
    """Compute stationary flicker flips and silhouette baseline/centroid drift."""
    if len(frames) < 2:
        return None
    arrs = [np.asarray(im.convert('RGBA')) for im in frames]
    h, w = arrs[0].shape[:2]
    if any(a.shape[:2] != (h, w) for a in arrs):
        return None
    n = len(arrs)
    pairs = [(i - 1, i) for i in range(1, n)]
    if loop and n >= 3:
        pairs.append((n - 1, 0))

    total_flips_18 = 0
    loop_seam_flips_18 = 0
    pair_mean_diffs = []
    for i, j in pairs:
        ai, aj = arrs[i], arrs[j]
        both_op = (ai[..., 3] == 255) & (aj[..., 3] == 255)
        if not both_op.any():
            pair_mean_diffs.append(0.0)
            continue
        diff = np.max(np.abs(ai[..., :3].astype(np.int16) - aj[..., :3].astype(np.int16)), axis=-1)
        flips = int((both_op & (diff >= 18)).sum())
        total_flips_18 += flips
        if i == n - 1 and j == 0:
            loop_seam_flips_18 = flips
        pair_mean_diffs.append(float(diff[both_op].mean()))

    # Stationary pixel flicker strictly over pixels whose 3x3 raw alpha is identical across cycle.
    last_y = []
    cx_list = []
    for a in arrs:
        vis = a[..., 3] >= 128
        ys, xs = np.nonzero(vis)
        if len(ys):
            last_y.append(int(ys.max()))
            cx_list.append(float(xs.mean()))
    baseline_drift_y = int(max(last_y) - min(last_y)) if len(last_y) >= 2 else 0
    centroid_drift_x = round(float(np.std(cx_list)), 3) if len(cx_list) >= 2 else 0.0
    return {
        'pairs_checked': len(pairs),
        'loop_checked': bool(loop and n >= 3),
        'rgb_flips_ge18': int(total_flips_18),
        'loop_seam_flips_ge18': int(loop_seam_flips_18),
        'mean_opaque_linf_diff': round(float(np.mean(pair_mean_diffs)), 3) if pair_mean_diffs else 0.0,
        'baseline_drift_y_px': baseline_drift_y,
        'centroid_drift_x_px': centroid_drift_x,
    }


def make_nn_comparison_sheet(nn_im: Image.Image, res_im: Image.Image, *, scale: int = 8, max_dim: int = 128) -> Image.Image:
    """Create a lossless nearest-neighbor side-by-side strip: NN | Result | DiffMask."""
    a_nn = np.asarray(nn_im.convert('RGBA'))
    a_res = np.asarray(res_im.convert('RGBA'))
    h, w = a_res.shape[:2]
    # Center-crop if huge so the study sheet stays crisp and readable.
    if w > max_dim or h > max_dim:
        cw = min(w, max_dim)
        ch = min(h, max_dim)
        # Focus on the region with the highest difference density!
        diff_map = np.any(a_nn != a_res, axis=-1).astype(np.float32)
        if diff_map.any():
            # Coarse integral search for densest cw x ch window
            integ = np.zeros((h + 1, w + 1), dtype=np.float32)
            integ[1:, 1:] = diff_map.cumsum(axis=0).cumsum(axis=1)
            win = integ[ch:, cw:] - integ[:-ch, cw:] - integ[ch:, :-cw] + integ[:-ch, :-cw]
            y0, x0 = np.unravel_index(int(win.argmax()), win.shape)
        else:
            y0, x0 = (h - ch) // 2, (w - cw) // 2
        box = (int(x0), int(y0), int(x0 + cw), int(y0 + ch))
    else:
        box = (0, 0, w, h)
    c_nn = a_nn[box[1]:box[3], box[0]:box[2]]
    c_res = a_res[box[1]:box[3], box[0]:box[2]]
    ch, cw = c_res.shape[:2]
    diff = np.any(c_nn != c_res, axis=-1)
    # Render over subtle dark checkerboard for transparency clarity.
    yy, xx = np.mgrid[:ch, :cw]
    bg = np.where((((yy // 4) + (xx // 4)) % 2)[..., None], [52, 58, 68], [36, 42, 50]).astype(np.float32)

    def comp(rgba):
        al = rgba[..., 3:4].astype(np.float32) / 255.0
        rgb = rgba[..., :3].astype(np.float32) * al + bg * (1.0 - al)
        return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)

    v_nn = comp(c_nn)
    v_res = comp(c_res)
    v_dif = v_res.copy()
    v_dif[diff] = np.clip(v_res[diff] * 0.25 + np.array([255, 64, 148]) * 0.75, 0, 255).astype(np.uint8)
    panels = [('Nearest Neighbor', v_nn), ('SpriteWeft Result', v_res), ('Diff Mask', v_dif)]
    gap, pad_top = 8, 26
    pw, ph = cw * scale, ch * scale
    canvas = Image.new('RGB', (3 * pw + 2 * gap, ph + pad_top), (18, 22, 30))
    dr = ImageDraw.Draw(canvas)
    for i, (lbl, arr) in enumerate(panels):
        tile = Image.fromarray(arr).resize((pw, ph), Image.Resampling.NEAREST)
        canvas.paste(tile, (i * (pw + gap), pad_top))
        dr.text((i * (pw + gap) + 6, 6), f'{lbl} ({scale*100}%) [{box[0]},{box[1]}..{box[2]},{box[3]}]', fill=(232, 238, 248))
    return canvas


def collect_warnings(meta: dict) -> list[dict]:
    """Generate structured machine-readable risk warnings from a conversion report."""
    warnings: list[dict] = []
    gs = meta.get('grid_search') or {}
    if gs.get('status') == 'ambiguous':
        warnings.append({'code': 'ambiguous_grid', 'message': 'Grid periodicity is ambiguous; review candidates before trusting output.'})
    if gs.get('confidence') == 'likely_painterly':
        warnings.append({'code': 'likely_painterly', 'message': 'Source shows weak grid periodicity; it may be painterly rather than grid-aligned pixel art.'})
    if gs.get('chosen', {}).get('exact_lossless'):
        warnings.append({'code': 'exact_grid_nn_sufficient', 'message': 'Exact integer upscale detected; Nearest Neighbor is already mathematically lossless.'})
    shear = gs.get('shear_audit') or {}
    if shear.get('distortion_risk') in ('moderate', 'high'):
        warnings.append({'code': 'shear_detected', 'distortion_risk': shear['distortion_risk'],
                         'message': 'Measurable phase shift across halves suggests rotation, shear, or local warp.'})
    wb = meta.get('white_background') or {}
    if wb.get('status') == 'removed':
        frames = meta.get('frames') or []
        slot = meta.get('slot_size') or [1, 1]
        total = max(1, slot[0] * slot[1] * len(frames))
        vis = sum(f.get('visible', 0) for f in frames)
        if frames and (1.0 - vis / total) > 0.94:
            warnings.append({'code': 'white_bg_large_removal', 'removed_fraction': round(1.0 - vis / total, 4),
                             'message': 'White background removal cleared over 94% of pixels; verify bright details were not erased.'})
    db = meta.get('deblend') or {}
    for w in db.get('warnings') or []:
        warnings.append({'code': w['code'], 'frame': w.get('frame'), 'percent': w.get('percent'),
                         'message': f"Deblend modified {w.get('percent')}% of opaque pixels; verify art is not overly flat or painterly."})
    if meta.get('source_duration_warning'):
        warnings.append({'code': 'zero_duration_frames', 'message': 'Input animation contained zero-duration frames; specify --frame-ms or --durations.'})
    mx = meta.get('mixel_audit') or gs.get('mixel_audit') or {}
    if mx.get('mixel_risk') in ('moderate', 'high'):
        warnings.append({'code': 'mixel_risk', 'mixel_risk': mx['mixel_risk'],
                         'flagged_tiles': len(mx.get('flagged_tiles', [])),
                         'message': 'Local tile periodicity diverges from global pitch (mixed-scale pixel blocks / mixels detected).'})
    pca = meta.get('pixel_craft_audit') or {}
    if isinstance(pca, dict) and pca.get('palette_bloat_ratio', 1.0) >= 8.0 and pca.get('unique_opaque_rgb', 0) >= 512:
        warnings.append({'code': 'palette_bloat_high', 'ratio': pca['palette_bloat_ratio'],
                         'unique_opaque_rgb': pca['unique_opaque_rgb'],
                         'message': 'High micro-shade color bloat detected (typical of AI/JPEG); consider --debloat soft.'})
    if meta.get('fake_checkerboard', {}).get('status') == 'removed':
        warnings.append({'code': 'fake_checkerboard_removed',
                         'message': 'Synthetic painted checkerboard background was removed; inspect borders at 800%.'})
    return warnings
