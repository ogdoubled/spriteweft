"""Local material boundaries: keep one line, remove admixture or short hanging ink."""
import numpy as np
from PIL import Image
from weft.pixel_audit import exterior
from weft.shape_audit import surfaces, FOUR, EIGHT
from weft.micro_audit import intact

def fit(p,a,b):
    v=b-a
    d=v@v
    if d<1:return 0,1e6
    k=float((p-a)@v/d)
    return k,float(np.max(abs(p-(a+k*v))))

def finish_seams(im):
    a=np.asarray(im.convert('RGBA')); out=a.copy(); h,w=a.shape[:2]
    bg,mode=exterior(a)
    labels={'internal_blend_xy':[],'shadow_spill_xy':[],'contour_nib_xy':[]}
    if bg is None:return Image.fromarray(out),labels
    s=surfaces(a,bg,mode)
    rgb=a[:,:,:3].astype(float); v=rgb.mean(2); ch=np.ptp(rgb,axis=2)
    F=(s==0)&(a[:,:,3]>=248)
    for y0,x0 in zip(*np.where(F & (v>=63)&(v<=151)&(ch>=22))):
        y,x=int(y0),int(x0)
        if not (4<=y<h-4 and 4<=x<w-4):continue
        P=rgb[y,x]
        for dy,dx in FOUR:
            def q(n,t=0):return (y+n*dy+t*dx,x+n*dx-t*dy)
            A,K,C,D=q(-2),q(-1),q(1),q(2)
            if not all(F[z] for z in (A,K,C,D)):continue
            if not (v[C]-v[K]>=90 and v[C]>=151 and v[K]<89 and v[A]<92):continue
            if min(ch[C],ch[D])<25 or max(abs(rgb[C]-rgb[D]))>35:continue
            if max(abs(rgb[A]-rgb[K]))<25 or abs(v[A]-v[K])>34:continue
            k,err=fit(P,rgb[K],rgb[C])
            if not .10<=k<=.47 or err>13:continue
            # Both materials must continue alongside the normal; preserve
            # isolated color accents and noisy corners.
            if sum(F[q(-2,t)] and max(abs(rgb[q(-2,t)]-rgb[A]))<=16 for t in (-2,-1,1,2))<3:continue
            if sum(F[q(1,t)] and max(abs(rgb[q(1,t)]-rgb[C]))<=34 for t in (-2,-1,1,2))<3:continue
            out[y,x]=a[C];labels['internal_blend_xy'].append([x,y]);break
    if mode!='flat-opaque':return Image.fromarray(out),labels
    for y0,x0 in zip(*np.where(((s==0)|(s==3)) & (v<71)&(ch<=14))):
        y,x=int(y0),int(x0)
        if not (4<=y<h-4 and 4<=x<w-4):continue
        for dy,dx in EIGHT:
            p=(y+dy,x+dx); pp=(y+2*dy,x+2*dx); ppp=(y+3*dy,x+3*dx)
            kpos=(y-dy,x-dx)
            if not (s[p]==s[pp]==s[ppp]==3 and F[kpos] and v[kpos]<46):continue
            neighbors=[(y+d,x+e) for d,e in EIGHT if F[y+d,x+e]]
            if len(neighbors)<1 or not intact(neighbors):continue
            tones=np.array([rgb[p],rgb[pp],rgb[ppp]])
            if np.max(np.ptp(tones,axis=0))>5:continue
            B=np.median(tones,axis=0)
            k,err=fit(rgb[y,x],B,rgb[kpos])
            if .12<=k<=.50 and err<=3.2:
                out[y,x]=a[p];labels['shadow_spill_xy'].append([x,y]);break
    # At a fold, a one-cell ink-only appendage can hang past the trace
    # with the same matte on both flanks. Keep coherent thin stitches.
    for y0,x0 in zip(*np.where(F & (v<=36)&(ch<=24))):
        y,x=int(y0),int(x0)
        if not (4<=y<h-4 and 4<=x<w-4):continue
        for dy,dx in FOUR:
            def q(n,t=0):return (y+n*dy+t*dx,x+n*dx-t*dy)
            target=q(1)
            m=s[target]
            if m not in (1,2) or any(s[q(1,t)]!=m for t in [-1,0,1]):continue
            if any(s[q(0,t)]!=m for t in (-1,1)):continue
            if not F[q(-1)] or v[q(-1)]>43:continue
            shoulders=[t for t in (-1,1) if F[q(-1,t)]]
            if len(shoulders)!=1 or v[q(-1,shoulders[0])]<39:continue
            if not F[q(-2,shoulders[0])] or v[q(-2,shoulders[0])]<70:continue
            out[y,x]=a[target];labels['contour_nib_xy'].append([x,y]);break
    return Image.fromarray(out),labels
