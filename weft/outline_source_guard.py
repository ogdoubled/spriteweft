"""Protect source-supported rim ink even when adjacent output cells are faint."""
from itertools import combinations
import numpy as np
from PIL import Image
from weft.shape_audit import EIGHT
from weft.restore_trace import trace_components
from weft.pixel_audit import exterior

def retain_thin_rim(initial, cleaned, plan):
    a=np.asarray(initial.convert('RGBA'))
    b=np.array(cleaned.convert('RGBA'))
    if plan is None:return Image.fromarray(b),[]
    ref,mask,xs,ys,cov,cut,_=plan
    origin=a[:,:,:3].astype(np.float32); finish=b[:,:,:3].astype(np.float32)
    rim=(finish.mean(2)<cut)&(b[:,:,3]>=220)
    matte,mode=exterior(b)
    if matte is None:return Image.fromarray(b),[]
    if mode=='flat-opaque':
        base=np.median(finish[matte],axis=0)
        plain=np.max(abs(finish-base),axis=2)<=15
    else:plain=b[:,:,3]<20
    before=(origin.mean(2)<cut)&(a[:,:,3]>=220)
    h,w=rim.shape
    chosen=[]
    options=(~rim)&before&plain&(cov>=.25)
    for y0,x0 in zip(*np.where(options)):
        y,x=int(y0),int(x0)
        if not 2<=y<h-2 or not 2<=x<w-2:continue
        # Palette/color from the edge already present in the first output.
        c=origin[y,x]
        x0,x1=xs[x-1],xs[x+2];y0,y1=ys[y-1],ys[y+2]
        patch=ref[y0:y1,x0:x1]
        M=mask[y0:y1,x0:x1]&(np.max(abs(patch[:,:,:3].astype(np.float32)-c),axis=2)<=36)
        U,V=np.mgrid[y0:y1,x0:x1]
        R=np.searchsorted(ys,U,side='right')-1-y
        C=np.searchsorted(xs,V,side='right')-1-x
        center=(R==0)&(C==0)
        good=False
        for connected in trace_components(M):
            j,i=connected.T
            if int(center[j,i].sum())<max(4,round(center.sum()*.21)):continue
            regions=[]
            for dy,dx in EIGHT:
                if int(np.count_nonzero((R[j,i]==dy)&(C[j,i]==dx)))>=3:
                    regions.append((dy,dx))
            for (i,j),(k,l) in combinations(regions,2):
                if i*k+j*l>0 or max(abs(i-k),abs(j-l))<2:continue
                # Require an observed native edge at one of the two ends.
                # A second faint anchor can be present only in source.
                if not (rim[y+i,x+j] or rim[y+k,x+l] or options[y+i,x+j] or options[y+k,x+l]):continue
                # Avoid reintroducing a second line parallel to an intact one.
                bypass=any(rim[y+u,x+v]
                           and (u,v) not in ((i,j),(k,l))
                           and max(abs(u-i),abs(v-j))<=1
                           and max(abs(u-k),abs(v-l))<=1 for u,v in EIGHT)
                if bypass:continue
                good=True;break
            if good:break
        if good:chosen.append((y,x))
    for y,x in chosen:b[y,x]=a[y,x]
    return Image.fromarray(b),[[x,y] for y,x in chosen]
