"""Classify plausible negative space/ground shadow, and check unsupported sprite tips."""
from collections import deque
from PIL import Image
import numpy as np

FOUR=((1,0),(-1,0),(0,1),(0,-1))
EIGHT=FOUR+((1,1),(1,-1),(-1,1),(-1,-1))
def components(mask):
    h,w=mask.shape; todo=mask.copy()
    for y,x in zip(*np.where(mask)):
        if not todo[y,x]:continue
        q=deque([(y,x)]); pixels=[(y,x)];todo[y,x]=False
        while q:
            yy,xx=q.popleft()
            for dy,dx in FOUR:
                u,v=yy+dy,xx+dx
                if 0<=u<h and 0<=v<w and todo[u,v]:
                    todo[u,v]=False;q.append((u,v));pixels.append((u,v))
        yield np.asarray(pixels)

def neighboring(mask,pts):
    y,x=pts.T
    h,w=mask.shape
    return sum(int(np.count_nonzero(mask[np.clip(y+dy,0,h-1),np.clip(x+dx,0,w-1)])) for dy,dx in FOUR)

def surfaces(raw,bg,mode):
    """1 exterior, 2 closed negative space, 3 contiguous neutral ground shadow."""
    kind=bg.astype(np.uint8)
    h,w=bg.shape
    if mode=='transparent':
        for p in components((raw[:,:,3]==0)&~bg):
            if len(p)>=2:kind[p[:,0],p[:,1]]=2
        return kind
    if mode!='flat-opaque' or not bg.any():return kind
    rgb=raw[:,:,:3].astype(np.float32)
    val=rgb.mean(axis=-1);ch=np.ptp(rgb,axis=-1)
    base=np.median(rgb[bg],axis=0)
    if np.ptp(base)>12:return kind  # color-keying is not reliable here
    dark=(val<base.mean()-35)&(ch<27)
    key=(np.max(abs(rgb-base),axis=-1)<=6)&(ch<=6)&~bg
    for p in components(key):
        y,x=p.T
        if len(p)<max(16,round(h*w*.001)) or min(np.ptp(x),np.ptp(y))<4:continue
        if neighboring(dark,p)<max(6,np.sqrt(len(p))*.44):continue
        kind[y,x]=2
    col=(ch>=14)&~bg
    ys=np.where(col)[0]
    if not len(ys):return kind
    feet=int(np.quantile(ys,.96))
    shadow=(ch<=7)&(val>base.mean()-37)&(val<base.mean()-16)&(kind==0)
    for p in components(shadow):
        y,x=p.T; ww=np.ptp(x)+1; hh=np.ptp(y)+1
        if len(p)<max(14,round(h*w*.00055)) or ww<max(8,w*.07) or ww/hh<1.65:continue
        if np.median(y)<feet-max(3,h*.065):continue
        if neighboring(kind>0,p)<max(4,ww*.18):continue
        if neighboring(dark,p)<3:continue
        if np.quantile(val[y,x],.9)-np.quantile(val[y,x],.1)>9:continue
        kind[y,x]=3
    return kind

def supported_tips(out, guide, surface):
    """Remove only dark cell appendages without support in the aligned source."""
    from weft.pixel_audit import exterior
    H,W=surface.shape
    ref=np.array(guide.convert('RGBA')); rh,rw=ref.shape[:2]
    if min(rh/H,rw/W)<1.8 or abs(rh/H-rw/W)>.09:return set()
    bg,mode=exterior(ref)
    if bg is None:return set()
    if mode=='flat-opaque':
        c=ref[:,:,:3].astype(np.float32)
        B=np.median(c[bg],axis=0)
        # Count only source pixels with meaningful color difference from the matte.
        core=np.max(abs(c-B),axis=-1)>34
    else:
        core=ref[:,:,3]>=160
    bg_mask=surface>0
    fg=(~bg_mask)&(out[:,:,3]>=224)
    out_rgb=out[:,:,:3].astype(np.float32);ch=np.ptp(out_rgb,axis=-1)
    # Explicit fractional source occupancy, not a check of neighboring output colors alone.
    amount=np.asarray(Image.fromarray(core.astype(np.uint8)*255).resize((W,H),Image.Resampling.BOX),dtype=np.float32)/255
    rr=(np.arange(H)+.5)*rh/H
    cc=(np.arange(W)+.5)*rw/W
    center_votes=np.zeros((H,W),dtype='uint8')
    for di in (-1,0,1):
        for dj in (-1,0,1):
            center_votes+=core[np.clip(rr.astype(int)+di,0,rh-1)[:,None],np.clip(cc.astype(int)+dj,0,rw-1)]
    proposals={}
    for y,x in zip(*np.where(fg & (amount<=.54)&(center_votes<=3)&(out_rgb.mean(axis=2)<68)&(ch<=30))):
        if not (2<=y<H-2 and 2<=x<W-2):continue
        neighbors=[(y+dy,x+dx) for dy,dx in EIGHT if fg[y+dy,x+dx]]
        cardinal=sum(fg[y+dy,x+dx] for dy,dx in FOUR)
        if len(neighbors)>4 or cardinal>2 or len(neighbors)==0:continue
        if max(amount[yy,xx] for yy,xx in neighbors)<.66:continue
        if neighboring(bg_mask,np.array([[y,x]]))<2:continue
        # Keep links between two separated branches; reject if removal creates a local break.
        reach={neighbors[0]}
        while True:
            more=reach|{v for v in neighbors if any(max(abs(v[0]-u[0]),abs(v[1]-u[1]))<=1 for u in reach)}
            if more==reach:break
            reach=more
        if len(reach)!=len(neighbors):continue
        bg_samples=[(y+dy,x+dx) for dy,dx in FOUR if surface[y+dy,x+dx] in (1,2)]
        if len(bg_samples)<2:continue
        choices=[u for u in bg_samples if surface[u]==surface[bg_samples[0]]]
        if len(choices)<2:continue
        # Guard against mismatched or compositionally different masters.
        if mode=='flat-opaque' and np.max(abs(out_rgb[choices[0]]-B))>15:continue
        proposals[y,x]=out[choices[0]].copy()
    chosen=set()
    for (y,x),color in sorted(proposals.items(),key=lambda q:amount[q[0]]):
        if any((y+dy,x+dx) in chosen for dy,dx in EIGHT):continue
        out[y,x]=color;chosen.add((y,x))
    return chosen
