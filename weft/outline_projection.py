"""Project narrow source ink onto fixed logical cells before pixel cleanup."""
from itertools import combinations
import numpy as np
from PIL import Image,ImageFilter
from weft.pixel_audit import exterior
from weft.restore_trace import trace_components
from weft.shape_audit import EIGHT,FOUR

def ink_plan(guide, size, offset):
    a=np.asarray(guide.convert('RGBA'))
    H,W=a.shape[:2]
    w,h=size;sx,sy=W/w,H/h;dx,dy=offset
    if min(sx,sy)<2.25 or max(sx,sy)>25:return None
    matte,mode=exterior(a)
    if matte is None:return None
    rgb=a[:,:,:3].astype(np.float32)
    v=rgb.mean(2)
    if mode=='flat-opaque':
        mv=float(np.median(v[matte]))
        if mv<124:return None
        cutoff=min(112,mv-64)
    else:cutoff=111
    radius=max(2,round(max(sx,sy)*.52))
    near=np.asarray(Image.fromarray(matte.astype(np.uint8)*255).filter(ImageFilter.MaxFilter(radius*2+1)))>0
    dark=near&(v<cutoff)&(a[:,:,3]>=220)&~matte
    xs=np.clip(np.ceil(np.arange(w+1)*sx+dx-.5).astype(int),0,W)
    ys=np.clip(np.ceil(np.arange(h+1)*sy+dy-.5).astype(int),0,H)
    ii=np.pad(dark.astype(np.int32).cumsum(0).cumsum(1),((1,0),(1,0)))
    total=ii[ys[1:,None],xs[None,1:]]-ii[ys[:-1,None],xs[None,1:]]-ii[ys[1:,None],xs[None,:-1]]+ii[ys[:-1,None],xs[None,:-1]]
    cells=np.diff(ys)[:,None]*np.diff(xs)[None,:]
    cov=total/np.maximum(cells,1)
    return a,dark,xs,ys,cov,cutoff,mode

def matte_color(guide):
    swatches=(guide[:8,:8,:3],guide[-8:,:8,:3],guide[:8,-8:,:3],guide[-8:,-8:,:3])
    return np.median(np.concatenate([c.reshape(-1,3) for c in swatches]),axis=0)

def weak_ink(region,shade,matte):
    if matte is None:return np.zeros(region.shape[:2],bool)
    rgb=region[:,:,:3].astype(np.float32)
    axis=shade-matte
    n=float(axis@axis)
    if n<1:return np.zeros(region.shape[:2],bool)
    k=((rgb-matte)@axis)/n
    residual=np.max(abs(rgb-(matte+k[:,:,None]*axis)),axis=2)
    return (k>=.37)&(k<=1.08)&(residual<=13)&(region[:,:,3]>=230)

def project(im,plan,soft=False):
    a=np.asarray(im.convert('RGBA'))
    output=a.copy();h,w=a.shape[:2]
    report={'seeds_xy':[],'anchor_xy':[],'status':'unsupported'}
    if plan is None:return Image.fromarray(output),report
    guide,mask,xs,ys,cov,cutoff,mode=plan
    rgb=a[:,:,:3].astype(np.float32)
    yvalue=rgb.mean(2)
    ink=(a[:,:,3]>=220)&(yvalue<cutoff)&(cov>=.14)
    bg_rgb=matte_color(guide) if soft and mode=='flat-opaque' else None
    report['status']='projected'
    pending=[]
    for y0,x0 in zip(*np.where(((cov>=.18)&~ink)|((cov>=.25)&ink))):
        y,x=int(y0),int(x0)
        if not 2<=y<h-2 or not 2<=x<w-2:continue
        near=[(i,j) for i,j in EIGHT if ink[y+i,x+j]]
        if len(near)<2:continue
        # Do not insert extra stroke thickness if the existing ink is
        # already connected around this cell.
        for (i,j),(k,l) in combinations(near,2):
            if i*k+j*l>=0:continue
            if max(abs(i-k),abs(j-l))<=1:continue
            if any((u,v)!=(i,j) and (u,v)!=(k,l)
                   and max(abs(u-i),abs(v-j))<=1 and max(abs(u-k),abs(v-l))<=1 for u,v in near):continue
            col_a=rgb[y+i,x+j];col_b=rgb[y+k,x+l]
            if np.max(abs(col_a-col_b))>30:continue
            shade=(col_a+col_b)/2
            l0,l1=xs[x-1],xs[x+2];t0,t1=ys[y-1],ys[y+2]
            region=guide[t0:t1,l0:l1]
            shade_mask=np.max(abs(region[:,:,:3].astype(np.float32)-shade),axis=2)<=32
            ref=mask[t0:t1,l0:l1]&shade_mask
            U,V=np.mgrid[t0:t1,l0:l1]
            pids=np.searchsorted(ys,U,side='right')-1-y
            qids=np.searchsorted(xs,V,side='right')-1-x
            C=(pids==0)&(qids==0)
            L=(pids==i)&(qids==j)
            R=(pids==k)&(qids==l)
            evidence=ref|weak_ink(region,shade,bg_rgb)
            if int((evidence&C).sum())<4:continue
            selected=False
            for path in trace_components(evidence):
                u,v=path.T
                inside=C[u,v]
                if not (np.any(L[u,v]) and np.any(R[u,v])):continue
                if int(inside.sum())<max(4,round(C.sum()*.16)):continue
                if int(ref[u[inside],v[inside]].sum())<max(3,round(C.sum()*.09)):continue
                samples=region[u[inside],v[inside],:3].astype(np.float32)
                best=min((a[y+i,x+j],a[y+k,x+l]),key=lambda c:float(np.median(np.max(abs(samples-c[:3]),axis=1))))
                if ink[y,x]:
                    report['anchor_xy'].append([x,y])
                else:
                    pending.append((float(inside.sum()/C.sum()),(y,x),best))
                selected=True;break
            if selected:break
    changed=set()
    for _,(y,x),c in sorted(pending,key=lambda row:-row[0]):
        if any((y+i,x+j) in changed for i,j in EIGHT):continue
        output[y,x]=c
        changed.add((y,x));report['seeds_xy'].append([x,y])
    return Image.fromarray(output),report
