"""Conservative automatic outline/AA audit of a reconstructed RGBA pixel grid."""
from collections import deque
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image

CARD=((0,1),(1,0),(0,-1),(-1,0))
ALL=CARD+((1,1),(1,-1),(-1,1),(-1,-1))
def flood(eligible,seeds):
    h,w=eligible.shape; q=deque(); out=np.zeros((h,w),bool)
    for y,x in seeds:
        if eligible[y,x] and not out[y,x]:q.append((y,x));out[y,x]=True
    while q:
        y,x=q.popleft()
        for dy,dx in CARD:
            ny,nx=y+dy,x+dx
            if 0<=ny<h and 0<=nx<w and eligible[ny,nx] and not out[ny,nx]:
                out[ny,nx]=True;q.append((ny,nx))
    return out
def exterior(raw):
    h,w=raw.shape[:2]
    border=([(0,x) for x in range(w)]+[(h-1,x) for x in range(w)]+
            [(y,0) for y in range(1,h-1)]+[(y,w-1) for y in range(1,h-1)])
    b=np.array([raw[y,x] for y,x in border])
    if np.mean(b[:,3]==0)>=.75:
        return flood(raw[:,:,3]==0,border),'transparent'
    if np.any(raw[:,:,3]!=255):
        return None,'mixed-alpha-background'
    base=np.median(b[:,:3],axis=0)
    if np.mean(np.max(np.abs(b[:,:3].astype(float)-base),axis=-1)<=12)<.8:
        return None,'complex-background'
    return flood(np.max(np.abs(raw[:,:,:3].astype(float)-base),axis=-1)<=11,border),'flat-opaque'
def linked(ink,y,x):
    # One pixel diagonal contacts intentionally count as connected.
    ns={(dy,dx) for dy,dx in ALL if ink[y+dy,x+dx]}
    if len(ns)<2:return False
    reach={next(iter(ns))}
    while True:
        more=reach|{b for b in ns if any(max(abs(b[0]-a[0]),abs(b[1]-a[1]))==1 for a in reach)}
        if more==reach:return len(more)==len(ns)
        reach=more

def opaque_outer_halo(out, background, cut):
    """Find weak or multi-cell matte fringes using intact exterior RGB as evidence."""
    raw=out.astype('float32');rgb=raw[:,:,:3]
    h,w=rgb.shape[:2]; v=rgb.mean(axis=-1); ch=np.ptp(rgb,axis=-1)
    ink=(v<=cut)&(ch<=25)&~background
    # Frontier of dark ink, with up to three pixels of spill, not interior shading.
    near=np.zeros((h,w),bool)
    for dy,dx in ALL:
        for k in (1,2,3):
            near|=np.roll(ink,(dy*k,dx*k),(0,1))
    best={}
    for y,x in zip(*np.where(near&~ink&(v>cut+2)&(ch<=14))):
        if not 5<=y<h-5 or not 5<=x<w-5:continue
        P=rgb[y,x]
        for dy,dx in ALL:
            trail=[(y+dy*k,x+dx*k) for k in (2,3,4,5)]
            if not all(background[yy,xx] for yy,xx in trail):continue
            sm=np.array([rgb[yy,xx] for yy,xx in trail])
            if np.max(np.ptp(sm,axis=0))>5:continue
            B=np.median(sm,axis=0)
            shade=B.mean()-P.mean()
            if shade<max(3.5,1.5*np.max(np.ptp(sm,axis=0))+1.0):continue
            q=rgb[y+dy,x+dx]
            if np.ptp(q)>15 or not P.mean()-1<=q.mean()<=B.mean()+5:continue
            for distance in (1,2,3):
                iy,ix=y-dy*distance,x-dx*distance
                if ink[iy,ix]:
                    K=rgb[iy,ix]
                    vec=B-K
                    alpha=float((B-P)@vec/(vec@vec))
                    error=float(np.max(np.abs((B-alpha*vec)-P)))
                    bound=.64 if distance==1 else .37
                    if .035<=alpha<=bound and error<=4.2:
                        best_sample=min(trail,key=lambda t:float(np.max(np.abs(rgb[t]-B))))
                        rank=(error+(.5*distance),abs(dx)+abs(dy),dy,dx)
                        if (y,x) not in best or rank<best[y,x][0]:
                            best[y,x]=(rank,out[best_sample].copy())
                    break
                middle=rgb[iy,ix]
                if np.ptp(middle)>16 or not cut<middle.mean()<=P.mean()+2:break
    for (y,x),(_,color) in best.items():out[y,x]=color
    return set(best)

def repair(im, shape_reference=None, strict=False):
    raw=np.array(im.convert('RGBA')); out=raw.copy();h,w=raw.shape[:2]
    bg,mode=exterior(raw)
    report={'background':mode,'fringe_xy':[],'double_outline_xy':[]}
    if bg is None or min(h,w)<10:return Image.fromarray(out),report
    from weft.shape_audit import surfaces, supported_tips
    classes=surfaces(raw,bg,mode)
    ground=classes==3
    report['enclosed_background_px']=int(np.count_nonzero(classes==2))
    report['ground_shadow_px']=int(ground.sum())
    outer=bg
    bg=classes>0
    rgb=raw[:,:,:3].astype('float32')
    value=rgb.mean(axis=2); chroma=np.ptp(rgb,axis=2)
    blevel=float(np.median(value[outer])) if mode=='flat-opaque' else 94
    cut=min(53,max(19,blevel-36))
    ink=(value<=cut)&(chroma<=25)&(raw[:,:,3]>=248)&~bg
    # Diagnose and remove narrow edge blends only when well supported by the ink
    # immediately inside and by at least two true exterior samples.
    fringe={}
    for y,x in zip(*np.where(~bg&~ink)):
        if not (3<=y<h-3 and 3<=x<w-3):continue
        p=rgb[y,x]; tests=[]
        for dy,dx in ALL:
            if ground[y+dy,x+dx] or ground[y+2*dy,x+2*dx]:continue
            if not bg[y+dy,x+dx] or not bg[y+2*dy,x+2*dx] or not ink[y-dy,x-dx]:continue
            if mode=='transparent':
                alpha=raw[y,x,3]/255
                if not .02<=alpha<=.58:continue
                tests.append((0,abs(dx)+abs(dy),dy,dx))
            else:
                if bg[y,x] or p.mean()<cut+4:continue
                B=rgb[y+dy,x+dx];B2=rgb[y+2*dy,x+2*dx]
                if np.max(np.abs(B-B2))>8 or (B-p).mean()<6:continue
                K=rgb[y-dy,x-dx];v=B-K
                alpha=float((B-p)@v/(v@v))
                loss=float(np.max(np.abs((B-alpha*v)-p)))
                if .11<=alpha<=.60 and loss<=5.5:tests.append((loss,abs(dx)+abs(dy),dy,dx))
        if tests:
            _,_,dy,dx=min(tests)
            fringe[y,x]=raw[y+dy,x+dx]
    for (y,x),c in fringe.items():out[y,x]=c;bg[y,x]=True
    # Propose removal only at exterior of a 2–3-cell ink band backed by material.
    proposals={}
    for y,x in zip(*np.where(ink)):
        if not (4<=y<h-4 and 4<=x<w-4):continue
        for dy,dx in CARD:
            if not bg[y+dy,x+dx] or not ink[y-dy,x-dx]:continue
            n=2
            if ink[y-2*dy,x-2*dx]:n=3
            iy,ix=y-n*dy,x-n*dx
            if bg[iy,ix] or ink[iy,ix] or raw[iy,ix,3]<248:continue
            # Difference must resolve into an actual cloth/trim color, not silver-on-gray noise.
            if np.max(np.abs(rgb[iy,ix]-rgb[y-dy,x-dx]))<25 or (chroma[iy,ix]<13 and not ground[y+dy,x+dx]):continue
            key=(n,float(chroma[iy,ix]))
            if (y,x) not in proposals or key>proposals[y,x][0]:
                proposals[y,x]=(key,dy,dx)
    fixed={}
    for (y,x),(priority,dy,dx) in sorted(proposals.items(),key=lambda entry:(-entry[1][0][0],-entry[1][0][1],entry[0])):
        if not ink[y-dy,x-dx] or not linked(ink,y,x):continue
        # When two proposals meet at a corner, keep an inside anchor even if
        # it itself was proposed by a different scan direction.
        if any((y+k*dy,x+k*dx) in fixed for k in (-1,-2)):continue
        out[y,x]=out[y+dy,x+dx];ink[y,x]=False;fixed[y,x]=(dy,dx)
    extra=set()
    if mode=='flat-opaque':
        exterior_after,_=exterior(out)
        protected=out[ground].copy()
        extra=opaque_outer_halo(out,exterior_after,cut)
        out[ground]=protected
        extra={p for p in extra if not ground[p]}
    tips=supported_tips(out,shape_reference,classes) if shape_reference is not None else set()
    report['unsupported_tip_xy']=[[int(x),int(y)] for y,x in sorted(tips)]
    report['outline_near_gap_xy']=[[int(x),int(y)] for (y,x),(dy,dx) in sorted(fixed.items()) if classes[y+dy,x+dx]==2]
    report['outline_near_shadow_xy']=[[int(x),int(y)] for (y,x),(dy,dx) in sorted(fixed.items()) if classes[y+dy,x+dx]==3]
    report['weak_or_multicell_fringe_xy']=[[int(x),int(y)] for y,x in sorted(extra)]
    report['fringe_xy']=[[int(x),int(y)] for y,x in sorted(set(fringe)|extra)]
    report['double_outline_xy']=[[int(x),int(y)] for y,x in sorted(fixed)]
    if shape_reference is not None:
        from weft.micro_audit import inspect_micro
        out, micro=inspect_micro(out,shape_reference,strict)
        report.update(micro)
    return Image.fromarray(out),report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--report',type=Path,required=True)
    p.add_argument('--out',type=Path,help='Omitir para apenas diagnosticar.')
    a=p.parse_args()
    if a.report.exists() or (a.out and a.out.exists()):p.error('Use destinos novos.')
    with Image.open(a.input) as f:out,report=repair(f)
    a.report.write_text(json.dumps(report,indent=2))
    if a.out:out.save(a.out)
if __name__=='__main__':main()
