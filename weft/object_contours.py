"""Keep small sampling errors from breaking the boundary between two regions."""
import numpy as np
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from weft.shape_refine import features, distance


def fit_surface_colors(frame, source, offset, priority):
    """Select an observed representative inside a material, including JPEG cells.

    Tiny phase estimates do not warrant moving a whole source sample. For
    larger corrections the aligned sampler is authoritative. Never change
    the alpha, a protected stroke or the side of a high-contrast edge.
    """
    w,h=frame.size
    W,H=source.size
    if max(map(abs,offset))>.5 or min(W/w,H/h)<2.4:
        return frame,0
    raw=np.asarray(source)
    base=np.asarray(frame)
    has_trans = bool(np.any(raw[..., 3] < 255))
    out=base.copy()
    def groups(length,cells):
        edges=np.ceil(np.arange(cells+1)*length/cells-.5).astype(int)
        for width in np.unique(np.diff(edges)):
            ids=np.flatnonzero(np.diff(edges)==width)
            taps=np.linspace(0,width-1,min(10,width),dtype=int)
            yield ids,edges[ids,None]+taps
    xgroups=list(groups(W,w))
    changed=0
    for rows,yt in groups(H,h):
        for cols,xt in xgroups:
            eligible = priority[rows[:,None],cols]<100
            if has_trans:
                eligible &= base[rows[:,None],cols,3]==255
            iy,ix=np.nonzero(eligible)
            batch=max(1,65536//(yt.shape[1]*xt.shape[1]))
            for start in range(0,len(iy),batch):
                j,k=iy[start:start+batch],ix[start:start+batch]
                y,x=rows[j],cols[k]
                cell_rgba=raw[yt[j,:,None],xt[k,None,:]].reshape(len(y),-1,4)
                if has_trans:
                    fully_op = np.all(cell_rgba[...,3]==255, axis=1)
                    if not fully_op.any():
                        continue
                    cell_rgba=cell_rgba[fully_op]; y=y[fully_op]; x=x[fully_op]
                p=cell_rgba[...,:3].astype(np.int16)
                old=base[y,x,:3].astype(np.int16)
                # Compute exact L1 costs from sorted coordinates and prefix
                # sums instead of a quadratic matrix of all pixel pairs.
                order=p.argsort(axis=1)
                values=np.take_along_axis(p,order,axis=1).astype(np.int32)
                sums=values.cumsum(axis=1,dtype=np.int32)
                n=p.shape[1]
                costs=(2*np.arange(1,n+1,dtype=np.int32)[None,:,None]-n)*values
                costs+=sums[:,-1:]-2*sums
                by_pixel=np.empty_like(costs)
                np.put_along_axis(by_pixel,order,costs,axis=1)
                score=by_pixel.sum(2)
                score[distance(p,old[:,None])>22]=10**8
                best=score.argmin(1)
                alt=p[np.arange(len(y)),best]
                gain=np.abs(p-old[:,None]).sum((1,2))-score.min(1)
                use=gain>=.3*n
                out[y[use],x[use],:3]=alt[use]
                changed+=int(use.sum())
    return Image.fromarray(out),changed


def regions(a):
    """Group touching pixels of similar premultiplied color, without diagonal links."""
    h,w = a.shape[:2]
    idx = np.arange(h*w,dtype=np.int32).reshape(h,w)
    right = idx[:,:-1][distance(a[:,:-1],a[:,1:])<=19]
    down = idx[:-1][distance(a[:-1],a[1:])<=19]
    start,end = np.r_[right,down],np.r_[right+1,down+w]
    graph = csr_matrix((np.ones(len(start),np.uint8),(start,end)),shape=(h*w,h*w))
    _,labels = connected_components(graph,directed=False)
    return labels.reshape(h,w),np.bincount(labels)


def guard_contours(frame, guide, offset, alpha_mode, priority):
    """Only undo one- or two-cell excursions unsupported by the source footprint."""
    w,h=frame.size
    sx,sy=guide.width/w,guide.height/h
    stats=dict(changed=0,checked=0,examples_xy=[])
    if min(w,h)<7 or min(sx,sy)<2.4:
        return frame,stats
    raw=np.asarray(guide)
    base=np.asarray(frame)
    if not any(offset) and sx.is_integer() and sy.is_integer():
        if np.all(raw.reshape(h,int(sy),w,int(sx),4)==base[:,None,:,None]):
            return frame,stats
    a=features(base)
    labels,areas=regions(a)
    stats['regions']=int((areas>=9).sum())
    result=base.copy()
    changed=np.zeros((h,w),bool)
    u=(np.arange(7)+.5)/7
    # At a tooth there is one attachment to region A, and region B wraps
    # around it. Both flanks must return to the same pair of components.
    for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
        across=np.roll(labels,(-dy,-dx),(0,1))
        mask=(labels!=across)&(areas[labels]>=9)&(areas[across]>=9)
        mask &= (labels==np.roll(labels,(dy,dx),(0,1)))
        mask &= (across==np.roll(labels,(dx,dy),(0,1)))
        mask[:2]=mask[-2:]=False
        mask[:,:2]=mask[:,-2:]=False
        y,x=np.nonzero(mask)
        if not len(y):
            continue
        A,B=labels[y,x],across[y,x]
        length=1+(labels[y+dx,x+dy]==A).astype(int)
        inside=(y+dx*(length+1)>=0)&(y+dx*(length+1)<h)
        inside &= (x+dy*(length+1)>=0)&(x+dy*(length+1)<w)
        y,x,A,B,length=(v[inside] for v in (y,x,A,B,length))
        ok=np.ones(len(y),bool)
        for k in (-2,-1,length,length+1):
            v,t=y+dx*k,x+dy*k
            ok &= (labels[v-dy,t-dx]==A)&(labels[v+dy,t+dx]==B)
            ok &= labels[v,t]==B
        # The first column was tested by the seed mask above.
        ok &= (labels[y+dx-dy,x+dy-dx]==A)&(labels[y+dx+dy,x+dy+dx]==B)
        y,x,length=y[ok],x[ok],length[ok]
        # Bound temporary arrays even on a large sheet of repeated patterns.
        for start in range(0,len(y),2048):
            sl=slice(start,start+2048)
            n=length[sl]
            keep=np.ones(len(n),bool)
            edits=[]
            for k in (0,1):
                v,t=y[sl]+dx*k,x[sl]+dy*k
                src=a[v,t]
                dst=a[v+dy,t+dx]
                allowed=((src[:,3]==255)&(dst[:,3]==255))
                if alpha_mode=='area':
                    allowed |= ((src[:,3]+dst[:,3]==255)&(np.minimum(src[:,3],dst[:,3])==0))
                allowed &= (distance(src,dst)>=32)&(priority[v,t]<100)&~changed[v,t]
                allowed &= (distance(a[v-dy,t-dx],src)<=24)
                for end in (-1,n):
                    allowed &= distance(a[y[sl]+dx*end,x[sl]+dy*end],dst)<=27
                xx=np.clip(((t[:,None]+u)*sx+offset[0]).astype(int),0,guide.width-1)
                yy=np.clip(((v[:,None]+u)*sy+offset[1]).astype(int),0,guide.height-1)
                taps=features(raw[yy[:,:,None],xx[:,None,:]])
                # Compare with both materials. Reject texture, a third color,
                # or a clearly supported point, even on an otherwise flat edge.
                da=distance(taps,src[:,None,None])
                db=distance(taps,dst[:,None,None])
                purity=(np.minimum(da,db)<26).mean((1,2))
                support=(da<db).mean((1,2))
                stats['checked']+=int(np.sum(allowed&(n>k)))
                keep &= (n<=k)|(allowed&(purity>=.76)&(support<=np.where(n==1,.60,.52)))
                edits.append((v,t))
            for k,(v,t) in enumerate(edits):
                take=keep&(n>k)
                v,t=v[take],t[take]
                result[v,t]=base[v+dy,t+dx]
                changed[v,t]=True
    stats.update(changed=int(changed.sum()),examples_xy=np.argwhere(changed)[:32,::-1].tolist())
    return Image.fromarray(result),stats
