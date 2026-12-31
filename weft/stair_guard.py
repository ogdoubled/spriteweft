"""Thin a redundant corner in a supported staircase without opening a gap."""
from itertools import combinations
import numpy as np
from PIL import Image
from weft.pixel_audit import exterior
from weft.shape_audit import FOUR,EIGHT
from weft.micro_audit import intact

def thin_steps(im,plan):
    a=np.asarray(im.convert('RGBA')); z=a.copy()
    report=[]
    if plan is None:return Image.fromarray(z),report
    guide,_,xs,ys,cov,cut,mode=plan
    bg,_=exterior(a)
    if bg is None:return Image.fromarray(z),report
    rgb=a[:,:,:3].astype(np.float32)
    v=rgb.mean(2);dark=(v<cut)&(a[:,:,3]>=220)
    h,w=dark.shape
    proposals=[]
    for y0,x0 in zip(*np.where(dark&(cov<=.65))):
        y,x=int(y0),int(x0)
        if not 3<=y<h-3 or not 3<=x<w-3:continue
        cells=[(y+dy,x+dx) for dy,dx in EIGHT if dark[y+dy,x+dx]]
        legs=[(dy,dx) for dy,dx in FOUR if dark[y+dy,x+dx]]
        if len(legs)!=2 or len(cells)>5 or not intact(cells):continue
        (u,j),(v0,k)=legs
        if u*v0+j*k!=0 or dark[y+u+v0,x+j+k]:continue
        q,r=(y+u,x+j),(y+v0,x+k)
        if max(np.max(abs(rgb[y,x]-rgb[q])),np.max(abs(rgb[y,x]-rgb[r])))>36:continue
        # One leg is the step direction. The other is tangent to
        # the trace, which must have a comparable run before and after.
        vertical=(dark[y+u-v0,x+j-k] and dark[y+2*v0,x+2*k] and not dark[y-v0,x-k])
        horizontal=(dark[y+v0-u,x+k-j] and dark[y+2*u,x+2*j] and not dark[y-u,x-j])
        # A curved silhouette can continue diagonally on both sides.
        # Sample the runs rather than requiring the two straight legs to
        # repeat; only use this looser template when this cell is weak in
        # the master (so an intended rounded corner is left alone).
        bend=(cov[y,x]<=.24
              and (dark[y+u-v0,x+j-k] or dark[y+2*u-v0,x+2*j-k])
              and (dark[y+v0-u,x+k-j] or dark[y+2*v0-u,x+2*k-j]))
        if not (vertical or horizontal or bend):continue
        if max(cov[q],cov[r])+.11<cov[y,x]:continue
        opposite=[(y-u,x-j),(y-v0,x-k),(y-u-v0,x-j-k)]
        pick=[p for p in opposite if bg[p]]
        exterior_step=len(pick)>=2
        if not exterior_step:
            # Only substitute a fill color when both sides agree and when
            # the master supports the existing fill color in this cell.
            if any(bg[p] or dark[p] for p in opposite[:2]):continue
            if np.max(abs(rgb[opposite[0]]-rgb[opposite[1]]))>21:continue
            if cov[y,x]>.31:continue
            pick=opposite[:2]
        patch=guide[ys[y]:ys[y+1],xs[x]:xs[x+1],:]
        if not patch.size:continue
        gf=patch[:,:,:3].astype(float).reshape(-1,3)
        if mode=='transparent' and exterior_step:
            substitute=np.zeros(4,np.uint8)
            if np.mean(patch[:,:,3]<30)<.24:continue
        else:
            ranked=sorted(pick,key=lambda p:float(np.quantile(np.max(abs(gf-rgb[p]),axis=1),.36)))
            sub=ranked[0]
            if float(np.mean(np.max(abs(gf-rgb[sub]),axis=1)<26))<.26:continue
            substitute=a[sub]
        proposals.append((not exterior_step,float(cov[y,x]),(y,x),substitute))
    done=set()
    for _,_,p,c in sorted(proposals,key=lambda q:q[:2]):
        y,x=p
        if any((y+i,x+j) in done for i,j in EIGHT):continue
        z[p]=c;done.add(p);report.append([x,y])
    return Image.fromarray(z),report
