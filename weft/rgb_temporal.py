"""Local temporal RGB repair, without palette extraction or remapping."""
import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from weft.temporal_palette import lab
from weft.palette_guard import COLOR_SCALE


def _norm(v):
    return np.sqrt(np.sum(v*v,axis=-1))


def _match(src, other, opaque, other_opaque, radius):
    h,w=opaque.shape
    yy,xx=np.indices((h,w))
    best=np.full((h,w),np.inf,dtype='float32')
    chosen=np.zeros_like(src)
    coords=np.zeros((h,w,2),dtype=np.int32)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            rolled=np.roll(other,(dy,dx),(0,1))
            d=src-rolled
            drift=_norm(d)
            center=uniform_filter(d,size=(3,3,1),mode='nearest')
            residual=np.sqrt(np.maximum(0,uniform_filter(d*d,size=(3,3,1),mode='nearest').sum(-1)-(center*center).sum(-1)))
            score=residual+.34*drift+.14*(abs(dx)+abs(dy))
            hit=opaque & np.roll(other_opaque,(dy,dx),(0,1)) & (residual<=1.6) & (_norm(d-center)<=1.15) & (drift<=4.1)
            hit &= (yy-dy>=1)&(yy-dy<h-1)&(xx-dx>=1)&(xx-dx<w-1)&(score<best)
            best[hit]=score[hit];chosen[hit]=rolled[hit]
            coords[hit,0]=(yy-dy)[hit];coords[hit,1]=(xx-dx)[hit]
    return chosen,coords,np.isfinite(best)


def stabilize_rgb(a, *, radius=0):
    if not 0<=radius<=3:
        raise ValueError('Raio de correspondência fora do intervalo.')
    a=np.asarray(a,np.uint8)
    if a.ndim!=4 or a.shape[-1]!=4 or len(a)<2:
        raise ValueError('São necessários dois ou mais quadros RGBA iguais.')
    opaque=a[...,3]==255
    v=(lab(a[...,:3])*COLOR_SCALE).astype('float32')
    out=a.copy()
    # Cycle-wide consensus: near-identical stationary samples, away from changing edges.
    span=_norm(np.ptp(v,axis=0))
    motion=(span>5.0)|np.any(opaque!=opaque[0],axis=0)
    quiet=(span<=2.65)&opaque.all(0)&~maximum_filter(motion,size=3)
    # Do not lock an intentional gradual highlight cycling through many levels.
    mean = np.median(v,axis=0)
    dist=_norm(v-mean)
    nearest=dist.argmin(0)
    votes=(dist<=.95).sum(0)
    if len(a)>2: quiet &= votes >= max(2,int(np.ceil(.55*len(a))))
    y,x=np.indices(span.shape)
    out[:,quiet,:3]=a[nearest,y,x][quiet,:3]
    edits_total=0
    # An isolated flash of *similar* color requires agreement before and after.
    if len(a)>=3:
        safe=np.stack([uniform_filter(o.astype('float32'),3,mode='nearest')>.999 for o in opaque])
        for i in range(len(a)):
            j,k=(i-1)%len(a),(i+1)%len(a)
            p,xy,ok=_match(v[i],v[j],safe[i],safe[j],radius)
            q,_,ok2=_match(v[i],v[k],safe[i],safe[k],radius)
            d0,d1=_norm(p-v[i]),_norm(q-v[i])
            same=_norm(p-q)
            hit=ok&ok2&~quiet&(same<=1.15)&(np.minimum(d0,d1)>same+.32)&(np.minimum(d0,d1)>=.7)
            # Preserve new spark, posed outline, shade crossing and alpha.
            # A local sign reversal guards against short, inconsistent substitutions.
            hit&=np.sum((p-v[i])*(q-v[i]),axis=-1)>0
            out[i,hit,:3]=a[j,xy[hit,0],xy[hit,1],:3]
            edits_total+=int(hit.sum())
    edit=np.any(out!=a,axis=-1)
    assert np.array_equal(out[...,3],a[...,3])
    return out, dict(mode='full_rgb',source_consensus_sites=int(quiet.sum()),transient_sites=edits_total,changed_pixel_colors=int(edit.sum()),matched_radius=radius)
