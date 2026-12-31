"""Opt-in generic solid/chroma-key background removal (border-flooded, spill-safe).

Unlike `white_bg.py`, supports any explicit RGB key color (e.g. #FF00FF, #00FF00)
or auto-detected uniform solid border color, without hardcoding white.
"""
from __future__ import annotations

from collections import deque
import numpy as np
from PIL import Image


def parse_key_color(spec: str):
    """Parse '#RRGGBB', 'RRGGBB', or 'auto-border'."""
    s = spec.strip().lower()
    if s == 'auto-border':
        return 'auto-border'
    hx = s.removeprefix('#')
    if len(hx) != 6:
        raise ValueError('Use #RRGGBB ou auto-border para --key-color.')
    try:
        return np.array([int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)], dtype=np.float32)
    except ValueError as exc:
        raise ValueError('Use #RRGGBB ou auto-border para --key-color.') from exc


def detect_border_key(image: Image.Image, *, tolerance: float = 18.0):
    """Return uniform border RGB if >=85% of outer border shares one solid opaque color."""
    a = np.asarray(image.convert('RGBA'))
    if int(a[..., 3].min()) < 255:
        return None
    h, w = a.shape[:2]
    if min(h, w) < 4:
        return None
    border = np.concatenate([a[0, :, :3], a[-1, :, :3], a[1:-1, 0, :3], a[1:-1, -1, :3]]).astype(np.float32)
    med = np.median(border, axis=0)
    frac = float(np.mean(np.max(np.abs(border - med), axis=-1) <= tolerance))
    if frac < 0.85:
        return None
    return med.astype(np.float32)


def _flood_from_border(eligible: np.ndarray) -> np.ndarray:
    h, w = eligible.shape
    out = np.zeros((h, w), dtype=bool)
    q = deque()
    for x in range(w):
        if eligible[0, x] and not out[0, x]:
            out[0, x] = True; q.append((0, x))
        if eligible[h - 1, x] and not out[h - 1, x]:
            out[h - 1, x] = True; q.append((h - 1, x))
    for y in range(1, h - 1):
        if eligible[y, 0] and not out[y, 0]:
            out[y, 0] = True; q.append((y, 0))
        if eligible[y, w - 1] and not out[y, w - 1]:
            out[y, w - 1] = True; q.append((y, w - 1))
    while q:
        y, x = q.popleft()
        if y > 0 and eligible[y - 1, x] and not out[y - 1, x]:
            out[y - 1, x] = True; q.append((y - 1, x))
        if y + 1 < h and eligible[y + 1, x] and not out[y + 1, x]:
            out[y + 1, x] = True; q.append((y + 1, x))
        if x > 0 and eligible[y, x - 1] and not out[y, x - 1]:
            out[y, x - 1] = True; q.append((y, x - 1))
        if x + 1 < w and eligible[y, x + 1] and not out[y, x + 1]:
            out[y, x + 1] = True; q.append((y, x + 1))
    return out


def remove_chroma_key(image: Image.Image, key_rgb: np.ndarray, *, tolerance: float = 24.0,
                      enclosed: bool = True, despike_fringe: bool = True) -> tuple[Image.Image, dict]:
    """Remove solid key background connected to border (+ optional enclosed pockets) and suppress edge spill."""
    a = np.array(image.convert('RGBA'), dtype=np.uint8)
    rgb = a[..., :3].astype(np.float32)
    key = np.asarray(key_rgb, dtype=np.float32)
    dist = np.max(np.abs(rgb - key), axis=-1)
    # Match near-key pixels (JPEG tolerant) that aren't already transparent.
    eligible = (a[..., 3] == 255) & (dist <= tolerance)
    bg = _flood_from_border(eligible)
    enclosed_px = 0
    if enclosed:
        # Remove interior key pockets strictly matching tighter tolerance so real tinted art stays safe.
        tight = (a[..., 3] == 255) & (dist <= min(tolerance * 0.72, 16.0)) & (~bg)
        enclosed_px = int(tight.sum())
        bg |= tight
    out = a.copy()
    out[bg] = 0

    fringe_unmixed = 0
    if despike_fringe and bg.any():
        # Strip 1px JPEG/AA spill along bg boundary: if neighbor pixel lies strictly between key and interior fg.
        h, w = bg.shape
        bg_pad = np.pad(bg, ((1, 1), (1, 1)), mode='constant', constant_values=False)
        near_bg = np.zeros((h, w), dtype=bool)
        for oy, ox in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            near_bg |= bg_pad[1 + oy:1 + oy + h, 1 + ox:1 + ox + w]
        rim = near_bg & (~bg) & (out[..., 3] == 255)
        if rim.any():
            # For each rim pixel, look 1-2 px away from bg for uncontaminated fg anchor.
            rgb_pad = np.pad(rgb, ((2, 2), (2, 2), (0, 0)), mode='edge')
            ok_pad = np.pad((~bg) & (~near_bg) & (out[..., 3] == 255), ((2, 2), (2, 2)), mode='constant', constant_values=False)
            ys, xs = np.nonzero(rim)
            for y, x in zip(ys.tolist(), xs.tolist()):
                p = rgb[y, x]
                # Find nearby pure foreground anchor.
                best_d = 1e9
                best_fg = None
                for oy in range(-2, 3):
                    for ox in range(-2, 3):
                        if not ok_pad[y + 2 + oy, x + 2 + ox]:
                            continue
                        fg = rgb_pad[y + 2 + oy, x + 2 + ox]
                        vec = fg - key
                        den = float(np.dot(vec, vec))
                        if den < 600.0:
                            continue
                        k = float(np.dot(p - key, vec) / den)
                        if 0.08 <= k <= 0.85:
                            res = float(np.max(np.abs(p - (key + k * vec))))
                            if res <= 12.0 and res < best_d:
                                best_d = res
                                best_fg = (k, fg)
                if best_fg is not None:
                    k, fg = best_fg
                    if k < 0.35:
                        out[y, x] = 0
                    else:
                        out[y, x, :3] = np.clip(np.rint(fg), 0, 255).astype(np.uint8)
                    fringe_unmixed += 1

    return Image.fromarray(out), {
        'status': 'removed',
        'key_rgb': [int(round(float(v))) for v in key],
        'tolerance': float(tolerance),
        'removed_pixels': int(bg.sum()),
        'enclosed_removed': enclosed_px,
        'fringe_unmixed': fringe_unmixed,
    }
