"""Bridge two-cell gaps only where the same source ridge reaches both anchors."""
import numpy as np
from weft.shape_audit import EIGHT
from weft.restore_trace import trace_components
from weft.outline_projection import weak_ink,matte_color

def adjacent(T,p):
    return [(p[0]+i,p[1]+j) for i,j in EIGHT if T[p[0]+i,p[1]+j]]

def gap_pairs(a,plan,soft=False):
    source,mask,xs,ys,cov,limit,mode=plan
    bg=matte_color(source) if soft and mode=="flat-opaque" else None
    h,w=cov.shape
    color=a[:,:,:3].astype(np.float32)
    placed=(a[:,:,3]>=220)&(color.mean(2)<limit)&(cov>=.13)
    accept=(cov>=.18)&~placed
    accept[:3]=accept[-3:]=False
    accept[:,:3]=accept[:,-3:]=False
    cand=[]
    distance=lambda p,q:max(abs(p[0]-q[0]),abs(p[1]-q[1]))
    for y0,x0 in zip(*np.where(accept)):
        p=(int(y0),int(x0))
        starts=adjacent(placed,p)
        if not starts:continue
        for q in adjacent(accept,p):
            if q<=p:continue
            for start in starts:
                for end in adjacent(placed,q):
                    if distance(start,end)!=3 or distance(start,q)!=2 or distance(end,p)!=2:continue
                    # Not a gap if going around it on existing ink takes only
                    # one or two hops more. Avoid doubled outlines.
                    reach={start}
                    for _ in range(4):
                        reach|={b for c in reach for b in adjacent(placed,c)}
                    if end in reach:continue
                    A,B=color[start],color[end]
                    if np.max(abs(A-B))>27:continue
                    points=(start,p,q,end)
                    y0=min(v[0] for v in points);y1=max(v[0] for v in points)+1
                    x0=min(v[1] for v in points);x1=max(v[1] for v in points)+1
                    t,b=ys[y0],ys[y1];l,r=xs[x0],xs[x1]
                    raw=source[t:b,l:r]
                    U,V=np.mgrid[t:b,l:r]
                    cy=np.searchsorted(ys,U,side='right')-1
                    cx=np.searchsorted(xs,V,side='right')-1
                    zones=[(cy==y)&(cx==x) for y,x in points]
                    ridge=mask[t:b,l:r] & (np.max(abs(raw[:,:,:3].astype(float)-(A+B)/2),axis=2)<=30)
                    ridge |= weak_ink(raw,(A+B)/2,bg)
                    if any((ridge&zone).sum()<max(4,round(zone.sum()*.15)) for zone in zones):continue
                    # Follow one connected component through all four cells.
                    for trace in trace_components(ridge):
                        j,i=trace.T
                        votes=[zone[j,i] for zone in zones]
                        if any(vote.sum()<4 for vote in votes):continue
                        res=[]
                        for u in (1,2):
                            observed=raw[j[votes[u]],i[votes[u]],:3].astype(float)
                            res.append(min((a[start],a[end]),key=lambda t:float(np.median(np.max(abs(observed-t[:3]),axis=1)))))
                        cand.append((min(float(cov[p]),float(cov[q])),points[1:3],res))
                        break
    used=set();done=[]
    for _,pair,palette in sorted(cand,key=lambda item:-item[0]):
        if any(distance(v,u)<=1 for v in pair for u in used):continue
        for p,c in zip(pair,palette):a[p]=c;used.add(p)
        done.append([[x,y] for y,x in pair])
    return done
