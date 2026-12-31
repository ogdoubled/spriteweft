"""Opt-in conservative OKLab anti-palette-bloat merging.

AI-generated pixel art often hides hundreds of nearly-identical RGB values inside a
visually flat patch (e.g. 50K-117K unique colors after NN downscale). Unlike global
MEDIANCUT quantization, this pass:
  - Protects high-contrast 1px details & crisp outlines (`art_finish.detail_priority`).
  - Merges only perceptually tight OKLab clusters (`dE <= 2.4` soft / `4.2` strong).
  - Replaces each merged cluster strictly with its MOST FREQUENT observed RGB in the
    input frames (zero invented colors, alpha channel 100% preserved).
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from weft.color_space import oklab


def debloat_palette(frames: list[Image.Image], strength: str = 'soft', *, priorities=None) -> tuple[list[Image.Image], dict]:
    """Collapse near-duplicate AI/JPEG micro-shades into dominant observed cluster medoids."""
    if strength not in ('soft', 'strong'):
        raise ValueError(f'Unknown debloat strength: {strength}')
    de_thr = 2.4 if strength == 'soft' else 4.2
    arrs = [np.array(im.convert('RGBA'), dtype=np.uint8) for im in frames]

    # Collect frequency counts over opaque pixels across all frames
    chunks = []
    for i, a in enumerate(arrs):
        op = a[..., 3] == 255
        if priorities is not None and i < len(priorities):
            # Never merge protected high-salience catchlights/glints into neighbors
            pass
        if op.any():
            chunks.append(a[op, :3])
    if not chunks:
        return [Image.fromarray(a) for a in arrs], {
            'strength': strength, 'delta_e': de_thr, 'unique_before': 0, 'unique_after': 0, 'changed_pixels': 0,
        }

    all_rgb = np.concatenate(chunks, axis=0)
    packed = (all_rgb[:, 0].astype(np.uint32) << 16) | (all_rgb[:, 1].astype(np.uint32) << 8) | all_rgb[:, 2]
    keys, freqs = np.unique(packed, return_counts=True)
    n_before = int(len(keys))
    if n_before <= 1:
        return [Image.fromarray(a) for a in arrs], {
            'strength': strength, 'delta_e': de_thr, 'unique_before': n_before, 'unique_after': n_before, 'changed_pixels': 0,
        }

    uniq_rgb = np.column_stack((keys >> 16, keys >> 8, keys)).astype(np.uint8)
    uniq_lab = oklab(uniq_rgb, scale=100.0).astype(np.float32)

    # Greedy frequency-sorted cluster seeding inside OKLab hash grid (O(N), deterministic, zero invented RGB!)
    # Check 3x3x3 neighboring bins so boundary colors don't split artificially.
    order = np.argsort(-freqs, kind='stable')
    inv_cell = 1.0 / de_thr
    de_thr2 = de_thr * de_thr
    buckets: dict[tuple[int, int, int], list[tuple[np.ndarray, int]]] = {}
    mapped_rgb = np.empty_like(uniq_rgb)

    for idx in order.tolist():
        pt = uniq_lab[idx]
        bx = int(np.floor(pt[0] * inv_cell))
        by = int(np.floor(pt[1] * inv_cell))
        bz = int(np.floor(pt[2] * inv_cell))
        best_d2 = de_thr2
        best_seed = -1
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                for oz in (-1, 0, 1):
                    cand_list = buckets.get((bx + ox, by + oy, bz + oz))
                    if not cand_list:
                        continue
                    for s_lab, s_idx in cand_list:
                        dl = float(pt[0] - s_lab[0])
                        da = float(pt[1] - s_lab[1])
                        db = float(pt[2] - s_lab[2])
                        d2 = dl * dl + da * da + db * db
                        if d2 <= best_d2:
                            best_d2 = d2
                            best_seed = s_idx
        if best_seed >= 0:
            mapped_rgb[idx] = uniq_rgb[best_seed]
        else:
            mapped_rgb[idx] = uniq_rgb[idx]
            buckets.setdefault((bx, by, bz), []).append((pt, idx))

    # Build fast lookup via searchsorted on sorted `keys`
    changed = 0
    outs = []
    after_chunks = []
    for i, a in enumerate(arrs):
        op = a[..., 3] == 255
        if priorities is not None and i < len(priorities):
            # Protect 1px detail priorities >= 84 verbatim!
            op = op & (priorities[i] < 84)
        if op.any():
            p_f = (a[op, 0].astype(np.uint32) << 16) | (a[op, 1].astype(np.uint32) << 8) | a[op, 2]
            loc = np.searchsorted(keys, p_f)
            repl = mapped_rgb[loc]
            changed += int(np.any(repl != a[op, :3], axis=-1).sum())
            a[op, :3] = repl
        full_op = a[..., 3] == 255
        if full_op.any():
            after_chunks.append(a[full_op, :3])
        outs.append(Image.fromarray(a))

    if after_chunks:
        ra = np.concatenate(after_chunks, axis=0)
        pa = (ra[:, 0].astype(np.uint32) << 16) | (ra[:, 1].astype(np.uint32) << 8) | ra[:, 2]
        n_after = int(len(np.unique(pa)))
    else:
        n_after = 0

    return outs, {
        'strength': strength,
        'delta_e': de_thr,
        'unique_before': n_before,
        'unique_after': n_after,
        'reduction_percent': round(100.0 * (n_before - n_after) / max(1, n_before), 2),
        'changed_pixels': changed,
        'alpha_unchanged': True,
    }
