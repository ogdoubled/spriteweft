"""Recover a narrow connected dark trace; require source path and two anchors."""
from itertools import combinations
from collections import deque
import numpy as np
from weft.shape_audit import EIGHT

def trace_components(mask):
    """Treat diagonally touching ink as a path, as on a pixel staircase."""
    h,w=mask.shape
    left=mask.copy()
    for root in map(tuple,np.argwhere(mask)):
        if not left[root]:continue
        q=deque([root]); left[root]=False
        group=[]
        while q:
            y,x=q.popleft()
            group.append((y,x))
            for dy,dx in EIGHT:
                p=(y+dy,x+dx)
                if 0<=p[0]<h and 0<=p[1]<w and left[p]:
                    left[p]=False;q.append(p)
        yield np.array(group)

def trace_proposals(guide,out,fore,offset):
    a=np.asarray(guide.convert('RGBA'))
    rgb=out[:,:,:3].astype(np.float32)
    ink=rgb.mean(2)
    h,w=fore.shape; H,W=a.shape[:2]
    sx,sy=W/w,H/h;dx,dy=offset
    if max(sx,sy)>20:return []
    edits=[]
    for y0,x0 in zip(*np.where(fore&(ink>=94))):
        y,x=int(y0),int(x0)
        if not (3<=y<h-3 and 3<=x<w-3):continue
        if not all(fore[y+i,x+j] for i,j in EIGHT):continue
        ends=[(i,j) for i,j in EIGHT if ink[y+i,x+j]<min(108,ink[y,x]-24)]
        if len(ends)<2:continue
        # Reject branches and corners that are already connected around the cell.
        for (iy,ix),(jy,jx) in combinations(ends,2):
            if iy*jy+ix*jx>=0:continue
            A,B=rgb[y+iy,x+ix],rgb[y+jy,x+jx]
            if np.max(abs(A-B))>30:continue
            shade=(A+B)/2
            if ink[y,x]-shade.mean()<54 or shade.mean()>83:continue
            skip=False
            for u,v in EIGHT:
                if (u,v) in ((iy,ix),(jy,jx)):continue
                if max(abs(u-iy),abs(v-ix))<=1 and max(abs(u-jy),abs(v-jx))<=1 and np.max(abs(rgb[y+u,x+v]-shade))<=28:
                    skip=True;break
            if skip:continue
            X=np.arange(int(np.ceil((x-1)*sx+dx-.5)),int(np.ceil((x+2)*sx+dx-.5)))
            Y=np.arange(int(np.ceil((y-1)*sy+dy-.5)),int(np.ceil((y+2)*sy+dy-.5)))
            patch=a[Y[:,None],X]
            m=(np.max(abs(patch[:,:,:3].astype(float)-shade),axis=2)<=27)&(patch[:,:,3]>=240)
            rr,cc=np.meshgrid(np.floor((Y+.5-dy)/sy).astype(int)-y,np.floor((X+.5-dx)/sx).astype(int)-x,indexing='ij')
            central=(rr==0)&(cc==0)
            # A narrow existing highlight can meet the same dark trace.
            # Don't paint over it if its own color is present in the master
            # and it isn't just the majority fill bleeding across the break.
            current=rgb[y,x]
            same=np.max(abs(patch[:,:,:3].astype(float)-current),axis=2)<=25
            nearby=sum(np.max(abs(rgb[y+u,x+v]-current))<=25 for u,v in EIGHT)
            if nearby<=2 and int((same&central).sum())>=max(3,round(central.sum()*.19)):
                continue
            limits=(abs((Y[:,None]+.5)-((y+.5)*sy+dy))<=sy*.43)&(abs((X+.5)-((x+.5)*sx+dx))<=sx*.43)
            left=(rr==iy)&(cc==ix);right=(rr==jy)&(cc==jx)
            if np.count_nonzero(m&central)<max(3,round(central.sum()*.19)):continue
            found=False
            for path in trace_components(m):
                if len(path)>.44*m.size:continue
                u,v=path.T
                at=central[u,v]
                if not np.any(left[u,v]) or not np.any(right[u,v]) or np.count_nonzero(at)<max(3,round(central.sum()*.16)):continue
                if not np.any(limits[u,v]&at):continue
                u,v=u[at],v[at]
                group=patch[u,v]
                # Pick a shade already used by this very line, rather than
                # importing a blended brown from the high-res source.
                tones=group[:,:3].astype(float)
                left_ink=out[y+iy,x+ix]; right_ink=out[y+jy,x+jx]
                local=min((left_ink,right_ink),key=lambda p:float(np.median(np.max(abs(tones-p[:3]),axis=1))))
                edits.append((float(35+len(group)),(y,x),local,'trace'))
                found=True;break
            if found:break
    return edits
