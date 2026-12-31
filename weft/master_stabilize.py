"""Master-referenced RGB stabilization of an aligned animation.

The first native frame is authoritative. All output coordinates and all alpha
values remain unchanged. Only observed colors in confident corresponding
opaque interior patches can be transferred from the master.
"""
import numpy as np
from scipy.ndimage import uniform_filter, maximum_filter
from weft.temporal_palette import lab
from weft.palette_guard import COLOR_SCALE
from weft.micrograin import denoise_grain
from weft.rgb_temporal import stabilize_rgb
from weft.color_space import opaque_bbox


def _norm(a):
    return np.sqrt(np.sum(a*a,axis=-1))


def stabilize_master(frames, *, master_index=0, radius_x=3, radius_y=7):
    a=np.asarray(frames,dtype=np.uint8)
    if a.ndim!=4 or a.shape[-1]!=4 or len(a)<2:
        raise ValueError('Master RGB requires at least two equal-size RGBA frames.')
    if not 0 <= master_index < len(a):
        raise ValueError('Master frame index out of range.')
    if not (0 <= radius_x <= 16 and 0 <= radius_y <= 16):
        raise ValueError('Search radius must be between 0 and 16.')
    if a.size//4>8_000_000:
        raise ValueError('Master RGB: animation exceeds 8 million native pixels.')
    grain,grain_meta=denoise_grain(a)
    base,temporal_meta=stabilize_rgb(grain,radius=2)
    h0,w0=a.shape[1:3]
    bb = opaque_bbox(base, pad=max(radius_x, radius_y) + 2, min_alpha=255)
    out=base.copy()
    out[master_index]=a[master_index]
    matched=[0]*len(a)
    if bb is not None:
        by0,by1,bx0,bx1=bb
        sub_b=base[:,by0:by1,bx0:bx1]
        sub_a=a[:,by0:by1,bx0:bx1]
        sub_out=out[:,by0:by1,bx0:bx1]
        v=(lab(sub_b[...,:3])*COLOR_SCALE).astype(np.float32)
        opaque=sub_b[...,3]==255
        safe=np.stack([~maximum_filter(~o,size=3) for o in opaque])
        h,w=opaque[0].shape
        yy,xx=np.indices((h,w))
        ref=(lab(sub_a[master_index,...,:3])*COLOR_SCALE).astype(np.float32)
        for i in range(len(a)):
            if i == master_index:
                continue
            current=v[i]
            best=np.full((h,w),np.inf)
            coords=np.zeros((h,w,2),np.int32)
            for dy in range(-radius_y,radius_y+1):
                for dx in range(-radius_x,radius_x+1):
                    other=np.roll(ref,(dy,dx),(0,1))
                    diff=current-other
                    sq=uniform_filter(diff*diff,size=(3,3,1),mode='nearest').sum(-1)
                    mean=uniform_filter(diff,size=(3,3,1),mode='nearest')
                    residual=np.sqrt(np.maximum(0,sq-np.sum(mean*mean,axis=-1)))
                    delta=_norm(diff)
                    dev=_norm(diff-mean)
                    score=residual+.34*delta+.09*(abs(dx)+abs(dy))
                    hit=safe[i]&np.roll(safe[master_index],(dy,dx),(0,1))
                    hit&=(yy-dy>=1)&(yy-dy<h-1)&(xx-dx>=1)&(xx-dx<w-1)
                    hit&=(residual<1.85)&(dev<1.5)&(delta<4.25)&(_norm(mean)<3.0)&(score<best)
                    best[hit]=score[hit]
                    coords[hit,0]=(yy-dy)[hit];coords[hit,1]=(xx-dx)[hit]
            hit=np.isfinite(best)
            sub_out[i,hit,:3]=sub_a[master_index,coords[hit,0],coords[hit,1],:3]
            matched[i]=int(hit.sum())
    opaque_all=a[...,3]==255
    if not np.array_equal(out[...,3],a[...,3]) or not np.array_equal(out[master_index],a[master_index]):
        raise AssertionError('Master RGB altered geometry or the original master.')
    # Pixels with partial alpha are not recolored.
    if not np.array_equal(out[~opaque_all],a[~opaque_all]):
        raise AssertionError('Master RGB altered non-opaque pixels.')
    changed=np.any(out!=a,axis=-1)
    colors=int(len(np.unique(out[opaque_all,:3],axis=0))) if opaque_all.any() else 0
    return out,dict(mode='master_rgb',master_frame=master_index+1,master_unchanged=True,
                    alpha_identical=True,changed_pixel_colors=int(changed.sum()),
                    changed_per_frame=[int(c.sum()) for c in changed],
                    master_matched_per_frame=matched,opaque_palette_colors=colors,
                    micrograin=grain_meta,local_temporal_rgb=temporal_meta,
                    palette_cap=None,search_radius_xy=[radius_x,radius_y])
