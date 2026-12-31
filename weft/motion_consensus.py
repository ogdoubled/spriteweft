"""Experimental RGB consensus across motion-correspondent pixel tracks.

Only RGB values from the original/master-based result are selected; never
resample geometry, add pixels or change alpha. Opt in for unwanted flicker,
not animations with intentional lighting changes.
"""
import numpy as np
from scipy.ndimage import uniform_filter
from weft.temporal_palette import lab
from weft.palette_guard import COLOR_SCALE
from weft.master_stabilize import stabilize_master

def _norm(x):
    return np.sqrt((x*x).sum(-1))

def _avg(x):
    return uniform_filter(x.astype(np.float32),size=(3,3,1),mode='constant')

def _avg2(x):
    return uniform_filter(x.astype(np.float32),size=3,mode='constant')

def _pairmap(v,w,a,b,radius):
    H,W=a.shape
    yy,xx=np.indices((H,W))
    best=np.full((H,W),np.inf)
    coords=np.zeros((H,W,2),np.int32)
    okall=np.zeros((H,W),bool)
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            b2=np.roll(b,(dy,dx),(0,1))
            joint=a&b2
            z=v-np.roll(w,(dy,dx),(0,1))
            count=_avg2(joint)
            delta=z*joint[...,None]
            mean=_avg(delta)/np.maximum(count[...,None],.01)
            residual=np.sqrt(np.maximum(0,_avg(delta*delta).sum(-1)/np.maximum(count,.01)-_norm(mean)**2))
            score=residual+.27*_norm(z)+.13*(abs(dx)+abs(dy))
            hit=(_avg2(a!=b2)==0)&joint&(count>=.55)&(residual<3.2)&(_norm(z)<9)&(_norm(z-mean)<3.0)&(score<best)
            hit&=(yy-dy>=1)&(yy-dy<H-1)&(xx-dx>=1)&(xx-dx<W-1)
            best[hit]=score[hit]
            coords[hit,0]=(yy-dy)[hit]
            coords[hit,1]=(xx-dx)[hit]
            okall|=hit
    return coords,okall,best

def stabilize_motion_consensus(frames, *, master_index=0, reference=None, radius=5, radius_x=3, radius_y=7, loop=True):
    a=np.asarray(frames,dtype=np.uint8)
    if a.ndim!=4 or a.shape[-1]!=4 or not 2<=len(a)<=32:
        raise ValueError('Motion RGB requires 2 to 32 equal-size RGBA frames.')
    if a.size//4>2_000_000:
        raise ValueError('Motion RGB experimental limit: 2 million native pixels per animation.')
    if not 0<=master_index<len(a) or not 0<=radius<=8:
        raise ValueError('Invalid master or motion search radius.')
    n,H,W,_=a.shape
    area=H*W
    if reference is not None:
        ref=np.asarray(reference,dtype=np.uint8)
        if ref.shape!=a.shape[1:]:
            raise ValueError('External reference must be a native PNG of the same frame dimensions.')
        stack=np.concatenate(([ref],a),axis=0)
        result,master_meta=stabilize_master(stack,master_index=0,radius_x=radius_x,radius_y=radius_y)
        base=result[1:]
    else:
        base,master_meta=stabilize_master(a,master_index=master_index,radius_x=radius_x,radius_y=radius_y)
    v=(lab(a[...,:3])*COLOR_SCALE).astype(np.float32)
    op=a[...,3]==255
    edges=[]
    # Four/eight frame cycles can use all pairs. Long clips limit matching to
    # adjacent/nearby phases to avoid quadratic work and far-pose ambiguity.
    for i in range(n):
        for j in range(i+1,n):
            dist=min(j-i,n-(j-i)) if loop else j-i
            if n>8 and dist>2:
                continue
            c,m,s=_pairmap(v[i],v[j],op[i],op[j],radius)
            r,k,t=_pairmap(v[j],v[i],op[j],op[i],radius)
            y,x=np.where(m)
            Y,X=c[y,x].T
            hit=k[Y,X] & (r[Y,X,0]==y)&(r[Y,X,1]==x)
            y,x,Y,X=y[hit],x[hit],Y[hit],X[hit]
            scores=s[y,x]+t[Y,X]
            edges.extend(zip(scores.tolist(),(i*area+y*W+x).tolist(),(j*area+Y*W+X).tolist()))
    parent=np.arange(n*area,dtype=np.int64)
    mask=np.repeat(np.left_shift(np.int64(1),np.arange(n,dtype=np.int64)),area)
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=int(parent[x])
        return x
    used=set()
    for _,x,y in sorted(edges):
        rx,ry=root(x),root(y)
        # One pixel per phase per track, no conflicting transitive links.
        if rx!=ry and (mask[rx]&mask[ry])==0:
            parent[ry]=rx;mask[rx]|=mask[ry];used.update((x,y))
    groups={}
    for k in used:
        groups.setdefault(root(k),[]).append(k)
    out=base.copy()
    nb=base.reshape(-1,4);no=out.reshape(-1,4)
    basev=lab(nb[:,:3])*COLOR_SCALE
    origv=v.reshape(-1,3)
    sites=accepted=0
    for group in groups.values():
        if len(group)<2:continue
        g=np.array(group)
        vals=basev[g];med=np.median(vals,axis=0)
        if np.max(np.linalg.norm(origv[g]-np.median(origv[g],axis=0),axis=-1))>6.0:
            continue
        fixed=g[g//area==master_index] if reference is None else np.array([],dtype=int)
        choice=fixed[0] if len(fixed) else g[np.argmin(np.linalg.norm(vals-med,axis=-1))]
        no[g,:3]=nb[choice,:3]
        sites+=len(g);accepted+=1
    assert np.array_equal(out[...,3],a[...,3])
    assert np.array_equal(out[~op],a[~op])
    if reference is None:
        assert np.array_equal(out[master_index],a[master_index])
    changed=np.any(out!=a,axis=-1)
    report=dict(mode='motion_consensus_rgb',reference_external=reference is not None,
                master_frame=None if reference is not None else master_index+1,
                alpha_identical=True,master_unchanged=True,palette_cap=None,
                changed_pixel_colors=int(changed.sum()),changed_per_frame=[int(x.sum()) for x in changed],
                tracks=accepted,track_sites=sites,reciprocal_links=len(edges),
                radius=radius,master_stabilization=master_meta)
    return out,report

