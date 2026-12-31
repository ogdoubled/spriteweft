"""Stabilize temporal color using nearby matching pixel neighborhoods.

Each accepted edit copies only RGB from an observed reference swatch.
Never resample, shift, or fill any output pixel.
"""
import numpy as np
from scipy.ndimage import uniform_filter
from weft.temporal_palette import lab
from weft.palette_guard import COLOR_SCALE


def _shift(a, dy, dx):
    return np.roll(a, (dy, dx), axis=(0, 1))


def _l2(a):
    return np.sqrt(np.sum(a*a, axis=-1))


def _patch(a):
    return uniform_filter(a, size=(5, 5, 1), mode='nearest')


def stabilize_materials(a, *, reference_index=0, radius=3):
    a = np.asarray(a, dtype=np.uint8)
    if len(a)<2:
        return a.copy(), {'pixels':0}
    if not 0 <= reference_index < len(a) or not 0 <= radius <= 6:
        raise ValueError('Invalid palette reference or search radius.')
    ref = a[reference_index]
    base = (lab(ref[..., :3]) * COLOR_SCALE).astype('float32')
    ref_mean = _patch(base)
    ref_rms = np.sqrt(np.maximum(0, _patch(base**2) - ref_mean**2))
    ref_opaque = uniform_filter((ref[...,3]==255).astype('float32'), 5, mode='nearest')>.999
    H,W=ref.shape[:2]
    yy,xx=np.indices((H,W))
    out=a.copy()
    changes=[]
    shifts=sorted(((dy,dx) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1)), key=lambda p:(abs(p[0])+abs(p[1]),p))
    for index, frame in enumerate(a):
        if index == reference_index:
            changes.append(0)
            continue
        src = (lab(frame[..., :3]) * COLOR_SCALE).astype('float32')
        mean = _patch(src)
        rms = np.sqrt(np.maximum(0, _patch(src**2) - mean**2))
        opaque = uniform_filter((frame[...,3]==255).astype('float32'), 5, mode='nearest')>.999
        best=np.full((H,W),np.inf,'float32')
        goal=frame[...,:3].copy()
        for dy,dx in shifts:
            palette_tone=_shift(base,dy,dx)
            mean_shift=_shift(ref_mean,dy,dx)
            drift=_l2(src-palette_tone)
            delta_mean=_l2(mean-mean_shift)
            patch_bias=src-palette_tone-(mean-mean_shift)
            # Texture mismatch after subtracting the local lighting/tone offset.
            patch_error=np.sqrt(np.maximum(0,_patch((src-palette_tone)**2).sum(-1)-delta_mean**2))
            texture_change=_l2(rms-_shift(ref_rms,dy,dx))
            comp=_l2(patch_bias)
            score=patch_error+.42*comp+.17*drift+.09*(abs(dx)+abs(dy))
            valid=(yy-dy>=2)&(yy-dy<H-2)&(xx-dx>=2)&(xx-dx<W-2)
            limit=np.where(rms[...,0]<1.55,4.8,2.7)
            good=(valid & opaque & _shift(ref_opaque,dy,dx) & (drift<=limit)
                  & (abs(src[...,0]-palette_tone[...,0])<=3.25)
                  & (patch_error<=2.05) & (comp<=1.8) & (texture_change<=1.75)
                  & (score<best))
            goal[good]=_shift(ref[...,:3],dy,dx)[good]
            best[good]=score[good]
        written=np.isfinite(best)&np.any(goal!=frame[...,:3],axis=-1)
        out[index, written,:3]=goal[written]
        changes.append(int(written.sum()))
    assert np.array_equal(a[...,3],out[...,3])
    return out, dict(pixels=sum(changes),changed_by_frame=changes,reference=reference_index,radius=radius)
