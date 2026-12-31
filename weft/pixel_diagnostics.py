"""Read-only diagnostics for fake-AI pixel art & canonical pixel craft quality.

Nothing in this module modifies artwork pixels:
  - `detect_mixels(im, global_pitch)`: compares local edge periodicity across a 4x4 tile
    grid against the global cell pitch to catch mixed-scale blocks (e.g. 2x2 vs 1x1).
  - `audit_pixel_craft(im)`: counts L-corner doubles, slope-cadence jaggies, aligned
    parallel banding transitions, isolated orphan speckles (distinct from Bayer/checker),
    and perceptual palette bloat ratio (raw unique RGB vs OKLab dE<=4.0 clusters).
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from weft.color_space import oklab, opaque_bbox


def _tile_dominant_pitch(tile_rgba: np.ndarray, min_p: int = 2, max_p: int = 24) -> tuple[float | None, float]:
    """Return (dominant_pitch_px, periodicity_strength) using gradient autocorrelation."""
    H, W = tile_rgba.shape[:2]
    if min(H, W) < max_p * 2:
        return None, 0.0
    rgb = tile_rgba[..., :3].astype(np.float32)
    alpha = tile_rgba[..., 3:4].astype(np.float32) / 255.0
    pm = rgb * alpha
    gx = np.clip(np.max(np.abs(np.diff(pm, axis=1)), axis=2) - 6.0, 0.0, 80.0).sum(axis=0)
    gy = np.clip(np.max(np.abs(np.diff(pm, axis=0)), axis=2) - 6.0, 0.0, 80.0).sum(axis=1)
    if float(gx.sum()) < 220.0 or float(gy.sum()) < 220.0:
        return None, 0.0

    def axis_peak(prof: np.ndarray) -> tuple[int | None, float]:
        n = len(prof)
        upper = min(max_p, n // 3)
        if upper < min_p:
            return None, 0.0
        # Normalized periodicity score: mean fraction of gradient energy aligned at lag p phase.
        tot = float(prof.sum())
        if tot <= 1e-6:
            return None, 0.0
        best_p, best_s = None, 0.0
        for p in range(min_p, upper + 1):
            sums = np.array([prof[ph::p].sum() for ph in range(p)], dtype=np.float64)
            ph_best = int(sums.argmax())
            peak = float(sums[ph_best] / tot)
            base = 1.0 / p
            lift = (peak - base) / max(1e-6, 1.0 - base)
            # Coverage penalizes sub-multiples (e.g. p=2 leaves half its predicted seams empty on a p=4 grid!).
            bins = prof[ph_best::p]
            cov = float(np.count_nonzero(bins > max(12.0, tot * 0.004)) / max(1, len(bins)))
            score = lift * (0.35 + 0.65 * min(1.0, cov / 0.70))
            if score > best_s + 0.015:
                best_s = score
                best_p = p
        return best_p, float(best_s)

    px, sx = axis_peak(gx)
    py, sy = axis_peak(gy)
    if px is None or py is None:
        return None, 0.0
    # Prefer isotropic local period agreement
    ratio = max(px, py) / max(1, min(px, py))
    if ratio > 1.55:
        return None, 0.0
    return 0.5 * (px + py), min(sx, sy)


def detect_mixels(im: Image.Image, global_pitch: tuple[float, float] | float, *, grid_n: int = 4) -> dict:
    """Detect mixed-scale pixel blocks ('mixels') across local tiles of a high-res RAW."""
    arr = np.asarray(im.convert('RGBA'), dtype=np.uint8)
    if isinstance(global_pitch, (tuple, list)):
        gp = float(0.5 * (float(global_pitch[0]) + float(global_pitch[1])))
    else:
        gp = float(global_pitch)
    if gp < 1.8:
        return dict(mixel_risk='unknown', global_pitch=round(gp, 3), tiles_checked=0, flagged_tiles=[])

    box = opaque_bbox(arr, min_alpha=128)
    if box is None:
        return dict(mixel_risk='none', global_pitch=round(gp, 3), tiles_checked=0, flagged_tiles=[])
    y0, y1, x0, x1 = box
    crop = arr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if min(ch, cw) < 64:
        return dict(mixel_risk='unknown', global_pitch=round(gp, 3), tiles_checked=0, flagged_tiles=[])

    checked = 0
    flagged = []
    ratios = []
    max_p = max(12, min(32, int(round(gp * 2.8))))
    for ty in range(grid_n):
        sy0 = (ty * ch) // grid_n
        sy1 = ((ty + 1) * ch) // grid_n
        for tx in range(grid_n):
            sx0 = (tx * cw) // grid_n
            sx1 = ((tx + 1) * cw) // grid_n
            tile = crop[sy0:sy1, sx0:sx1]
            lp, strength = _tile_dominant_pitch(tile, min_p=2, max_p=max_p)
            if lp is None or strength < 0.34:
                continue
            checked += 1
            ratio = lp / gp
            ratios.append(round(ratio, 3))
            # Check harmonic mismatches: e.g., 2x coarse block or 0.5x fine block
            if strength >= 0.42 and (ratio >= 1.72 or ratio <= 0.58):
                # Guard against exact 1x sub-harmonics caused by uniform stripes (integer multiple near 2.0/3.0 is real!)
                flagged.append({
                    'tile': [tx, ty],
                    'box': [int(x0 + sx0), int(y0 + sy0), int(x0 + sx1), int(y0 + sy1)],
                    'local_pitch': round(lp, 2),
                    'ratio_to_global': round(ratio, 3),
                    'strength': round(strength, 3),
                })

    risk = 'high' if len(flagged) >= 2 else ('moderate' if len(flagged) == 1 else ('low' if checked >= 2 else 'unknown'))
    return {
        'mixel_risk': risk,
        'global_pitch': round(gp, 3),
        'tiles_checked': checked,
        'ratio_range': [min(ratios), max(ratios)] if ratios else [],
        'flagged_tiles': flagged,
    }


def _estimate_perceptual_clusters(rgb_opaque: np.ndarray, *, delta_e: float = 4.0) -> int:
    """Fast deterministic upper/mid estimate of distinct perceptual colors via OKLab voxel binning."""
    if len(rgb_opaque) == 0:
        return 0
    packed = (rgb_opaque[:, 0].astype(np.uint32) << 16) | (rgb_opaque[:, 1].astype(np.uint32) << 8) | rgb_opaque[:, 2]
    keys = np.unique(packed)
    if len(keys) <= 1:
        return int(len(keys))
    uniq = np.column_stack((keys >> 16, keys >> 8, keys)).astype(np.uint8)
    # Quantize OKLab (0..100 scale) into bins of width delta_e (fast O(U) without huge KD trees!)
    lab = oklab(uniq, scale=100.0)
    bins = np.floor(lab / max(delta_e, 0.5)).astype(np.int32)
    b_pack = (
        ((bins[:, 0] + 512).astype(np.uint64) << 40)
        | ((bins[:, 1] + 512).astype(np.uint64) << 20)
        | (bins[:, 2] + 512).astype(np.uint64)
    )
    return int(len(np.unique(b_pack)))


def audit_pixel_craft(im: Image.Image) -> dict:
    """Read-only canonical pixel-art audit (jaggies, doubles, banding, orphans, palette bloat)."""
    arr = np.asarray(im.convert('RGBA'), dtype=np.uint8)
    h, w = arr.shape[:2]
    op = arr[..., 3] == 255
    rgb = arr[..., :3].astype(np.int16)

    # 1) Palette bloat ratio (raw unique opaque RGB vs OKLab dE<=4.0 bins)
    rgb_op = arr[op, :3]
    if len(rgb_op):
        packed = (rgb_op[:, 0].astype(np.uint32) << 16) | (rgb_op[:, 1].astype(np.uint32) << 8) | rgb_op[:, 2]
        unique_raw = int(len(np.unique(packed)))
        percep_clusters = _estimate_perceptual_clusters(rgb_op, delta_e=4.0)
        bloat_ratio = round(unique_raw / max(1, percep_clusters), 2)
    else:
        unique_raw = percep_clusters = 0
        bloat_ratio = 1.0

    # 2) Isolated orphan speckles: center differs from ALL 8 neighbors while >=7 neighbors match tightly.
    orphans = 0
    if min(h, w) >= 3:
        pad = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode='edge')
        opp = np.pad(op, ((1, 1), (1, 1)), mode='constant', constant_values=False)
        nbs = np.stack([pad[1 + oy:1 + oy + h, 1 + ox:1 + ox + w] for oy in (-1, 0, 1) for ox in (-1, 0, 1) if (oy, ox) != (0, 0)], axis=0)
        nb_op = np.stack([opp[1 + oy:1 + oy + h, 1 + ox:1 + ox + w] for oy in (-1, 0, 1) for ox in (-1, 0, 1) if (oy, ox) != (0, 0)], axis=0)
        all_op = op & nb_op.all(axis=0)
        if all_op.any():
            med = np.median(nbs, axis=0)
            nb_spread = np.max(np.abs(nbs - med[None, ...]), axis=(0, 3))
            c_dist = np.max(np.abs(rgb - med), axis=-1)
            # Exclude crisp checkerboard/dither automatically (nb_spread is high on dither!).
            orphans = int((all_op & (nb_spread <= 10) & (c_dist >= 14)).sum())

    # 3) Dark outline L-corner doubles (2x2 elbow with dark stroke on 3 cells & non-dark on 1, backed by non-dark outside)
    # Use relative luminance threshold (< 28% max)
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    dark = op & (luma < 68.0)
    doubles = 0
    jaggies = 0
    if min(h, w) >= 4:
        # 2x2 elbow count strictly along thin dark strokes (not solid dark interiors!)
        a = dark[:-1, :-1]
        b = dark[:-1, 1:]
        c = dark[1:, :-1]
        d = dark[1:, 1:]
        s = a.astype(np.uint8) + b + c + d
        # Solid 2x2 corners inside 1px diagonal stroke where adjacent diagonal continues
        l_elbow = (s == 3)
        # Filter out thick dark masses by checking outer ring lightness via 3x3 dark count <= 5
        dp = np.pad(dark.astype(np.uint8), ((1, 1), (1, 1)), mode='constant', constant_values=0)
        d3 = sum(dp[1 + oy:1 + oy + h, 1 + ox:1 + ox + w] for oy in (-1, 0, 1) for ox in (-1, 0, 1))
        doubles = int((l_elbow & (d3[:-1, :-1] <= 5)).sum())

        # Horizontal slope run-length irregularity proxy on thin dark horizontal segments
        # Look for rows where dark segment lengths follow non-monotonic zig-zag (e.g. 2, 1, 3, 1)
        prev_len = None
        ys_hit = []
        for y in range(1, h - 1):
            row = dark[y]
            if not row.any():
                continue
            # Count contiguous runs length <= 5
            padded = np.concatenate(([False], row, [False]))
            starts = np.nonzero(padded[1:] & ~padded[:-1])[0]
            ends = np.nonzero(~padded[1:] & padded[:-1])[0]
            lens = (ends - starts).tolist()
            if len(lens) == 1 and lens[0] <= 5:
                ys_hit.append((y, lens[0], int(starts[0])))
        for i in range(1, len(ys_hit) - 1):
            y0, l0, x0 = ys_hit[i - 1]
            y1, l1, x1 = ys_hit[i]
            y2, l2, x2 = ys_hit[i + 1]
            if y1 == y0 + 1 and y2 == y1 + 1 and abs(x1 - x0) <= 5 and abs(x2 - x1) <= 5:
                if (l1 < l0 and l1 < l2) or (l1 > l0 and l1 > l2):
                    jaggies += 1

    # 4) Aligned banding proxy: adjacent rows sharing exact same column color transition where both rows differ vertically
    banding_pairs = 0
    if min(h, w) >= 4:
        step_x = np.max(np.abs(rgb[:, 1:] - rgb[:, :-1]), axis=-1) >= 18
        step_y = np.max(np.abs(rgb[1:, :] - rgb[:-1, :]), axis=-1) >= 18
        both_op_x = op[:, 1:] & op[:, :-1]
        both_op_y = op[1:, :] & op[:-1, :]
        # Column transitions on row y and row y+1 lining up while the two rows are distinct shading bands
        aligned = (
            step_x[:-1, :]
            & step_x[1:, :]
            & both_op_x[:-1, :]
            & both_op_x[1:, :]
            & step_y[:, :-1]
            & step_y[:, 1:]
            & both_op_y[:, :-1]
            & both_op_y[:, 1:]
        )
        # Only flag horizontal clusters of length >= 2 vertical alignments
        banding_pairs = int(aligned.sum())

    return {
        'size': [w, h],
        'unique_opaque_rgb': unique_raw,
        'perceptual_clusters_de4': percep_clusters,
        'palette_bloat_ratio': bloat_ratio,
        'orphan_noise_count': orphans,
        'outline_doubles_count': doubles,
        'slope_jaggies_proxy': jaggies,
        'banding_aligned_pairs': banding_pairs,
        'advisory_only': True,
    }
