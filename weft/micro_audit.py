"""Conservative shape and cluster audit against an aligned high-resolution master."""
import numpy as np
from PIL import Image
from weft.shape_audit import FOUR, EIGHT, surfaces

def intact(neighbors):
    if len(neighbors)<2:return True
    reach={neighbors[0]}
    while True:
        nxt=reach|{b for b in neighbors if any(max(abs(a[0]-b[0]),abs(a[1]-b[1]))<=1 for a in reach)}
        if nxt==reach:return len(nxt)==len(neighbors)
        reach=nxt

def inspect_micro(out,guide,strict=False):
    from weft.pixel_audit import exterior
    out=out.copy()
    report={'micro_tip_xy':[],'micro_step_xy':[],'micro_review_xy':[],'cluster_review_xy':[]}
    if guide is None:return out,report
    H,W=out.shape[:2]
    ref=np.asarray(guide.convert('RGBA'));rh,rw=ref.shape[:2]
    if min(rh/H,rw/W)<2 or abs(rh/H-rw/W)>.09:return out,report
    bg,mode=exterior(out)
    base,gm=exterior(ref)
    if bg is None or base is None or mode!=gm:return out,report
    terrain=surfaces(out,bg,mode)
    fore=(terrain==0)&(out[:,:,3]>=224)
    fg_rgb=ref[:,:,:3].astype(np.float32)
    if gm=='flat-opaque':
        color=np.median(fg_rgb[base],axis=0)
        # Retain genuine dark details but ignore low-contrast baked halo.
        core=np.max(np.abs(fg_rgb-color),axis=-1)>32
    else:core=ref[:,:,3]>=160
    cover=np.asarray(Image.fromarray(core.astype(np.uint8)*255).resize((W,H),Image.Resampling.BOX))/255
    Y=((np.arange(H)+.5)*rh/H).astype(int);X=((np.arange(W)+.5)*rw/W).astype(int)
    cy=np.zeros((H,W),np.uint8)
    for dy in (-1,0,1):
        for dx in (-1,0,1):
            cy+=core[np.clip(Y+dy,0,rh-1)[:,None],np.clip(X+dx,0,rw-1)]
    # Wrong artwork or an offset frame must not silently drive the corrections.
    plausible=(cover>.45)
    if np.count_nonzero(fore&plausible)<.72*max(1,np.count_nonzero(fore|plausible)):
        report['shape_reference_status']='alignment-not-supported';return out,report
    report['shape_reference_status']='aligned'
    rgb=out[:,:,:3].astype(np.float32);v=rgb.mean(2);ch=np.ptp(rgb,axis=2)
    proposals=[]
    for y,x in zip(*np.where(fore & (v<67)&(ch<31)&(cover<.85))):
        if not 3<=y<H-3 or not 3<=x<W-3:continue
        neighbors=[(y+dy,x+dx) for dy,dx in EIGHT if fore[y+dy,x+dx]]
        outside=[(dy,dx) for dy,dx in FOUR if terrain[y+dy,x+dx] in (1,2)]
        if not neighbors or not outside or not intact(neighbors):continue
        tip=len(neighbors)<=3 and len(outside)>=2
        # Look at two parallel cross-sections beside the suspected bad stair.
        # P must jut out while both adjacent traces turn back or sit one cell behind.
        stair_dirs=[]
        for dy,dx in outside:
            ty,tx=dx,-dy
            if not fore[y-dy,x-dx]:continue
            if not all(terrain[y+dy+k*ty,x+dx+k*tx] in (1,2) for k in (-1,1)):continue
            face=[fore[y+k*ty,x+k*tx] for k in(-1,1)]
            back=[fore[y-dy+k*ty,x-dx+k*tx] for k in(-1,1)]
            if sum(face)<=1 and all(back):stair_dirs.append((dy,dx))
        if not tip and not stair_dirs:continue
        deep=max(cover[p] for p in neighbors)
        if deep<.70:continue
        strong=cover[y,x]<=.53 and cy[y,x]<=3
        # Keep possible real one-pixel corners that the master still supports.
        # The review tier includes almost-half-covered cells with center disagreement.
        if not strong:
            if cover[y,x]<.65 and cy[y,x]<=7:report['micro_review_xy'].append([int(x),int(y)])
            continue
        d=(stair_dirs or outside)[0]
        proposals.append((float(cover[y,x]),int(y),int(x),d,'tip' if tip else 'step'))
    chosen=set()
    for _,y,x,(dy,dx),kind in sorted(proposals):
        if any((y+a,x+b) in chosen for a,b in EIGHT):continue
        out[y,x]=out[y+dy,x+dx]
        chosen.add((y,x));report[f'micro_{kind}_xy'].append([x,y])
    from weft.contour_audit import repair_contour
    terrain=surfaces(out,*exterior(out))
    out,contour=repair_contour(out,terrain,cover,cy)
    report.update(contour)
    if strict:
        from weft.strict_audit import strict_outline
        terrain=surfaces(out,*exterior(out))
        out,styling=strict_outline(out,terrain,cover,report["micro_review_xy"]+report["contour_review_xy"])
        report.update(styling)
    # Report only: look for isolated color changes in solid material, and only
    # when the corresponding patch of the master lacks a matching color.
    for y,x in zip(*np.where(fore & (cover>=.8))):
        if not 2<=y<H-2 or not 2<=x<W-2:continue
        if not all(fore[y+dy,x+dx] for dy,dx in EIGHT):continue
        nb=np.array([rgb[y+dy,x+dx] for dy,dx in EIGHT])
        p=rgb[y,x];m=np.median(nb,axis=0)
        if np.count_nonzero(np.max(abs(nb-m),axis=1)<=13)<6 or np.max(abs(p-m))<29:continue
        l,r=max(0,int(x*rw/W)),min(rw,int(np.ceil((x+1)*rw/W)))
        t,b=max(0,int(y*rh/H)),min(rh,int(np.ceil((y+1)*rh/H)))
        patch=fg_rgb[t:b,l:r].reshape(-1,3)
        if np.mean(np.max(abs(patch-p),axis=1)<=17)>.06:continue
        if np.mean(np.max(abs(patch-m),axis=1)<=20)<.18:continue
        report['cluster_review_xy'].append([int(x),int(y)])
    return out,report
