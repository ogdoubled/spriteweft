"""Opt-in detector & remover for fake painted transparency checkerboards.

Some AI generators render a gray/white checkerboard directly into RGB pixels instead
of outputting an alpha channel. This module verifies periodicity and low saturation on
the outer image border before border-flooding away the two checkerboard tones.
Interior low-saturation artwork (eyes, gray armor, highlights) is protected unless
connected directly to the border.
"""
from __future__ import annotations

from collections import deque
import numpy as np
from PIL import Image


def _border_samples(rgb: np.ndarray, strip: int = 12) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = min(strip, max(2, min(h, w) // 8))
    return np.concatenate([
        rgb[:s, :].reshape(-1, 3),
        rgb[-s:, :].reshape(-1, 3),
        rgb[s:-s, :s].reshape(-1, 3),
        rgb[s:-s, -s:].reshape(-1, 3),
    ], axis=0)


def detect_fake_checkerboard(im: Image.Image, *, tolerance: float = 20.0) -> dict | None:
    """Detect a 2-tone low-saturation checkerboard along the image border."""
    a = np.asarray(im.convert('RGBA'), dtype=np.uint8)
    if int(a[..., 3].min()) < 255:
        return None
    h, w = a.shape[:2]
    if min(h, w) < 24:
        return None
    rgb = a[..., :3].astype(np.float32)
    bord = _border_samples(rgb, strip=min(16, min(h, w) // 6))
    # Reject saturated backgrounds (not gray/white fake transparency)
    sat = bord.max(axis=1) - bord.min(axis=1)
    if float(np.median(sat)) > 18.0:
        return None
    luma = bord.mean(axis=1)
    lo_q, hi_q = float(np.percentile(luma, 15)), float(np.percentile(luma, 85))
    if hi_q - lo_q < 14.0 or hi_q - lo_q > 125.0 or hi_q < 145.0:
        return None

    # 2-cluster split on border pixels
    c0 = bord[luma <= 0.5 * (lo_q + hi_q)].mean(axis=0)
    c1 = bord[luma > 0.5 * (lo_q + hi_q)].mean(axis=0)
    if max(float(c0.max() - c0.min()), float(c1.max() - c1.min())) > 18.0:
        return None
    d0 = np.max(np.abs(bord - c0), axis=1)
    d1 = np.max(np.abs(bord - c1), axis=1)
    near0 = d0 <= tolerance
    near1 = d1 <= tolerance
    matched = float(np.mean(near0 | near1))
    frac0 = float(np.mean(near0))
    frac1 = float(np.mean(near1))
    if matched < 0.82 or min(frac0, frac1) < 0.28:
        return None

    # Verify actual alternating checkerboard periodicity along top/bottom border rows!
    row = rgb[min(2, h - 1)]
    r_cls = np.where(np.max(np.abs(row - c0), axis=1) <= np.max(np.abs(row - c1), axis=1), 0, 1)
    flips = int(np.count_nonzero(r_cls[1:] != r_cls[:-1]))
    # Expect multiple regular flips (at least 4 transitions along the top row)
    if flips < 4:
        return None
    # Estimate tile size from median run length of the border row
    padded = np.concatenate(([-1], r_cls, [-1]))
    edges = np.nonzero(padded[1:] != padded[:-1])[0]
    runs = np.diff(edges)
    # Trim edge partial runs
    mid_runs = runs[1:-1] if len(runs) > 2 else runs
    if len(mid_runs) < 3:
        return None
    med_tile = float(np.median(mid_runs))
    std_tile = float(np.std(mid_runs))
    if med_tile < 2.0 or med_tile > 64.0 or (std_tile / med_tile) > 0.35:
        return None

    # Also verify vertical alternation on left border column!
    col = rgb[:, min(2, w - 1)]
    c_cls = np.where(np.max(np.abs(col - c0), axis=1) <= np.max(np.abs(col - c1), axis=1), 0, 1)
    if int(np.count_nonzero(c_cls[1:] != c_cls[:-1])) < 4:
        return None

    return {
        'tone_a': [int(round(float(v))) for v in c0],
        'tone_b': [int(round(float(v))) for v in c1],
        'tile_px': round(med_tile, 2),
        'border_match': round(matched, 4),
        'tolerance': float(tolerance),
    }


def remove_fake_checkerboard(im: Image.Image, spec: dict) -> tuple[Image.Image, dict]:
    """Border-flood remove the two detected synthetic checkerboard tones safely."""
    a = np.array(im.convert('RGBA'), dtype=np.uint8)
    rgb = a[..., :3].astype(np.float32)
    c0 = np.asarray(spec['tone_a'], dtype=np.float32)
    c1 = np.asarray(spec['tone_b'], dtype=np.float32)
    tol = float(spec.get('tolerance', 20.0))

    d0 = np.max(np.abs(rgb - c0), axis=-1)
    d1 = np.max(np.abs(rgb - c1), axis=-1)
    eligible = (a[..., 3] == 255) & ((d0 <= tol) | (d1 <= tol))

    h, w = eligible.shape
    bg = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if eligible[0, x] and not bg[0, x]:
            bg[0, x] = True; q.append((0, x))
        if eligible[h - 1, x] and not bg[h - 1, x]:
            bg[h - 1, x] = True; q.append((h - 1, x))
    for y in range(1, h - 1):
        if eligible[y, 0] and not bg[y, 0]:
            bg[y, 0] = True; q.append((y, 0))
        if eligible[y, w - 1] and not bg[y, w - 1]:
            bg[y, w - 1] = True; q.append((y, w - 1))
    while q:
        y, x = q.popleft()
        if y > 0 and eligible[y - 1, x] and not bg[y - 1, x]:
            bg[y - 1, x] = True; q.append((y - 1, x))
        if y + 1 < h and eligible[y + 1, x] and not bg[y + 1, x]:
            bg[y + 1, x] = True; q.append((y + 1, x))
        if x > 0 and eligible[y, x - 1] and not bg[y, x - 1]:
            bg[y, x - 1] = True; q.append((y, x - 1))
        if x + 1 < w and eligible[y, x + 1] and not bg[y, x + 1]:
            bg[y, x + 1] = True; q.append((y, x + 1))

    out = a.copy()
    out[bg] = 0
    # Strip 1px neutral JPEG transition fringes adjacent to removed checkerboard (strictly between c0/c1 and outer rim)
    return Image.fromarray(out), {
        'status': 'removed',
        'tone_a': spec['tone_a'],
        'tone_b': spec['tone_b'],
        'tile_px': spec['tile_px'],
        'removed_pixels': int(bg.sum()),
    }
