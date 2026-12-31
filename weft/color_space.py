"""Shared perceptual color space and opaque-bbox utilities (pure NumPy, zero SciPy)."""
from __future__ import annotations

import numpy as np

_SRGB_U8 = np.arange(256, dtype=np.float32) / 255.0
SRGB_TO_LIN_LUT = np.where(
    _SRGB_U8 <= 0.04045,
    _SRGB_U8 / 12.92,
    ((_SRGB_U8 + 0.055) / 1.055) ** 2.4,
).astype(np.float32)

_M1 = np.array([
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)
_M2 = np.array([
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
], dtype=np.float32)
_LUMA_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def srgb_to_lin(rgb) -> np.ndarray:
    """Convert sRGB [0..255] to linear RGB [0..1] (fast LUT for uint8)."""
    arr = np.asarray(rgb)
    if arr.dtype == np.uint8:
        return SRGB_TO_LIN_LUT[arr]
    x = np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def lin_to_srgb_255(lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0..1] to sRGB [0..255] float32."""
    x = np.maximum(lin, 0.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return (s * 255.0).astype(np.float32)


def oklab_from_lin(lin: np.ndarray) -> np.ndarray:
    """Convert linear RGB [0..1] to OKLab (L in 0..1)."""
    lms = np.asarray(lin, dtype=np.float32) @ _M1.T
    return (np.cbrt(np.maximum(lms, 0.0)) @ _M2.T).astype(np.float32)


def oklab(rgb, *, scale: float = 1.0) -> np.ndarray:
    """Convert sRGB [0..255] to OKLab, optionally scaled by `scale` (e.g. 100.0)."""
    res = oklab_from_lin(srgb_to_lin(rgb))
    return res * np.float32(scale) if scale != 1.0 else res


def luma709(rgb) -> np.ndarray:
    """Compute Rec.709 perceived luma in [0..255] float32."""
    return np.asarray(rgb[..., :3], dtype=np.float32) @ _LUMA_WEIGHTS


def opaque_bbox(alpha_or_rgba: np.ndarray, *, pad: int = 0, min_alpha: int = 1):
    """Return (y0, y1, x0, x1) bounding box of visible pixels (union if 3D/4D stack), or None."""
    arr = np.asarray(alpha_or_rgba)
    if arr.ndim == 4:
        mask = np.any(arr[..., 3] >= min_alpha, axis=0)
    elif arr.ndim == 3 and arr.shape[-1] == 4:
        mask = arr[..., 3] >= min_alpha
    elif arr.ndim == 3:
        mask = np.any(arr >= min_alpha, axis=0)
    else:
        mask = arr >= min_alpha
    if not mask.any():
        return None
    h, w = mask.shape
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    y0 = max(0, int(ys[0]) - pad)
    y1 = min(h, int(ys[-1]) + 1 + pad)
    x0 = max(0, int(xs[0]) - pad)
    x1 = min(w, int(xs[-1]) + 1 + pad)
    return y0, y1, x0, x1


def unique_oklab(rgb_u8: np.ndarray, *, scale: float = 100.0):
    """Compute OKLab on unique RGB colors only and return (unique_rgb, inv, unique_lab)."""
    flat = np.ascontiguousarray(rgb_u8.reshape(-1, 3), dtype=np.uint8)
    packed = (flat[:, 0].astype(np.uint32) << 16) | (flat[:, 1].astype(np.uint32) << 8) | flat[:, 2]
    keys, inv = np.unique(packed, return_inverse=True)
    unique_rgb = np.column_stack((keys >> 16, keys >> 8, keys)).astype(np.uint8)
    ulab = oklab(unique_rgb, scale=scale)
    return unique_rgb, inv.reshape(rgb_u8.shape[:-1]), ulab
