"""Selective tonal separation in native pixel clusters. No new RGB colors."""
import numpy as np
from PIL import Image
from weft.pixel_audit import exterior
from weft.shape_audit import surfaces, components, EIGHT

def contrast_clusters(im, strength='soft', palette=None):
    a=np.asarray(im.convert('RGBA'))
    out=a.copy()
    bg,mode=exterior(a)
    report={'profile':strength,'pixels':0,'clusters':0,
            'changed_xy':[],'added_colors':0}
    if bg is None:return Image.fromarray(out),report
    s=surfaces(a,bg,mode)
    if min(s.shape)<9:return Image.fromarray(out),report
    fg=(s==0)&(a[:,:,3]==255)
    safe=fg.copy()
    for dy,dx in EIGHT:safe&=np.roll(fg,(dy,dx),(0,1))
    safe[:3]=safe[-3:]=False
    safe[:,:3]=safe[:,-3:]=False
    rgb=a[:,:,:3].astype(float)
    luma=rgb@np.array([.2126,.7152,.0722])
    color=rgb-luma[:,:,None]
    proposed=np.zeros(s.shape,np.int8)
    picked=np.zeros(s.shape+(3,),np.uint8)
    lo=39 if strength=='soft' else 36
    lcap=14.5 if strength=='soft' else 22
    factor=.32 if strength=='soft' else .5
    safe&=(luma>=lo)&(luma<=225)
    available=set(map(tuple,palette)) if palette is not None else None
    for y,x in zip(*np.where(safe)):
        mid=luma[y,x]; cr=color[y,x]
        # Keep abrupt outlines, gleams and material seams in place.
        if any(abs(luma[y+dy,x+dx]-mid)>52 for dy,dx in EIGHT):continue
        cells=np.s_[y-3:y+4,x-3:x+4]
        band=luma[cells]-mid
        seam=np.max(np.abs(color[cells]-cr),axis=2)
        family=fg[cells] & (seam<=11)&(np.abs(band)<=50)
        similar=family&(np.abs(band)<=8.5)
        if similar.sum()<6 or similar[2:5,2:5].sum()<4:continue
        f=band[family]
        if len(f)<19:continue
        b0,b1=np.percentile(f,[18,82])
        if not 17<=b1-b0<=65:continue
        center=(b0+b1)*.5
        if abs(center)<2.5:continue
        direction=1 if center<0 else -1
        target=direction*min(lcap,max(4.0,abs(center)*factor+3.0))
        cands=(family & (band*direction>=3.6)&(band*direction<=lcap)&(luma[cells]>=lo)&(luma[cells]<=233))
        if not cands.any():continue
        yy,xx=np.where(cands)
        # Use an existing palette sample; keep high saturation accents
        # separate rather than combining colors across hue boundaries.
        ranks=abs(band[yy,xx]-target)+.4*seam[yy,xx]+.15*(abs(yy-3)+abs(xx-3))
        for i in np.argsort(ranks):
            q=tuple(map(int,a[y+yy[i]-3,x+xx[i]-3,:3]))
            if available is not None and q not in available:continue
            proposed[y,x]=direction
            picked[y,x]=q
            break
    for direction in (-1,1):
        for pts in components(proposed==direction):
            if len(pts)<3:continue
            y,x=pts.T
            out[y,x,:3]=picked[y,x]
            report['clusters']+=1
            report['changed_xy'].extend([int(u),int(v)] for v,u in pts)
    report['pixels']=len(report['changed_xy'])
    return Image.fromarray(out),report
