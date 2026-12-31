"""Light RGB micrograin cleanup, without a global palette size or blur."""
import numpy as np
from scipy.ndimage import uniform_filter, maximum_filter
from weft.temporal_palette import lab
from weft.palette_guard import COLOR_SCALE
from weft.color_space import opaque_bbox

def norm(d):return np.sqrt(np.sum(d*d,axis=-1))
def shift(d,y,x):return np.roll(d,(y,x),(0,1))

def denoise_grain(frames):
    a=np.asarray(frames,dtype=np.uint8)
    if a.ndim!=4 or a.shape[-1]!=4:
        raise ValueError('Esperava quadros RGBA.')
    bb = opaque_bbox(a, pad=3, min_alpha=255)
    if bb is None:
        return a.copy(),{'changed':0,'changed_per_frame':[0]*len(a),'palette_cap':None}
    y0,y1,x0,x1 = bb
    if (y1-y0)*(x1-x0) < 0.80 * a.shape[1] * a.shape[2]:
        sub_out, info = denoise_grain(a[:,y0:y1,x0:x1])
        out = a.copy()
        out[:,y0:y1,x0:x1] = sub_out
        return out, info
    opaque=a[...,3]==255
    labels=np.zeros(opaque.shape,np.int32)
    unique,inv,counts=np.unique(a[opaque,:3],axis=0,return_inverse=True,return_counts=True)
    if not len(unique):
        return a.copy(),{'changed':0}
    labels[opaque]=inv
    vlut=(lab(unique)*COLOR_SCALE).astype('float32')
    pop=np.log1p(counts)
    out=a.copy(); accepted=[]
    offsets=[(dy,dx) for dy in range(-2,3) for dx in range(-2,3)]
    nearest=[(0,1),(1,0),(0,-1),(-1,0)]
    for i in range(len(a)):
        v=vlut[labels[i]]
        lv=labels[i]
        valid=opaque[i]&(~maximum_filter(~opaque[i],size=5))
        valid[:2,:]=False;valid[-2:,:]=False;valid[:,:2]=False;valid[:,-2:]=False
        cross=[norm(v-shift(v,dy,dx)) for dy,dx in nearest]
        # Keep high-contrast marks, and avoid the neighborhoods of thin contours.
        within=np.maximum.reduce(cross)<=4.35
        medium=uniform_filter(v,size=(5,5,1),mode='nearest')
        high=norm(v-medium)
        gx=norm(shift(medium,0,2)-shift(medium,0,-2))
        gy=norm(shift(medium,2,0)-shift(medium,-2,0))
        # A structured gradient is not speckle.
        flat=(gx<2.0)&(gy<2.0)
        # Protect checkerboards and periodic dithering even when their colors are close.
        matches=[norm(v-shift(v,dy*2,dx*2))<.35 for dy,dx in nearest]
        alternating=np.logical_and.reduce(matches)&(np.minimum.reduce(cross)>.55)
        # Likewise preserve a thin line when its color recurs in both directions.
        diagonals=nearest+[(1,1),(1,-1),(-1,-1),(-1,1)]
        support=np.zeros_like(high)
        bilateral=np.zeros_like(valid)
        for dy,dx in diagonals:
            same=norm(v-shift(v,dy,dx))<=.22
            support+=same
            bilateral|=same&(norm(v-shift(v,-dy,-dx))<=.22)
        take=valid&within&flat&~alternating&~bilateral&(support<=3)&(high>=.33)
        best=high-.16*pop[lv]
        picked=lv.copy()
        for dy,dx in offsets:
            sl=shift(lv,dy,dx)
            q=vlut[sl]
            delta=norm(v-q)
            score=norm(q-medium)-.16*pop[sl]+.025*(abs(dx)+abs(dy))
            good=take&(delta<=2.5)&(score+.14<best)
            best[good]=score[good];picked[good]=sl[good]
        write=take&(picked!=lv)
        out[i,write,:3]=unique[picked[write]]
        accepted.append(int(write.sum()))
    assert np.array_equal(out[...,3],a[...,3])
    return out,{'changed':sum(accepted),'changed_per_frame':accepted,'palette_cap':None}
