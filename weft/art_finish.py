"""Region-sensitive color grouping, detail priorities and selective staircase AA."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from weft.palette import oklab

AXES = ((1,0),(0,1),(1,1),(1,-1))


def _near(a,dy,dx):
    # All decisions using these neighbors explicitly exclude the outer ring.
    return np.roll(a,(-dy,-dx),axis=(0,1))


def _distance(a,b):
    return np.max(np.abs(a-b),axis=-1)


def detail_priority(frame):
    """Measure opposing contrast, local rarity and thin ridges, not subject identity."""
    raw = np.asarray(frame.convert('RGBA'))
    rgb = raw[...,:3].astype(np.int16)
    opaque = raw[...,3]==255
    priority = np.zeros(opaque.shape,np.uint8)
    contrast = np.zeros_like(priority)
    pairs = np.zeros_like(priority)
    similar = np.zeros_like(priority)
    for dy,dx in AXES:
        p,q = _near(rgb,dy,dx),_near(rgb,-dy,-dx)
        left,right = _distance(p,rgb),_distance(q,rgb)
        similar += (left<24).astype(np.uint8) + (right<24)
        valid = _near(opaque,dy,dx) & _near(opaque,-dy,-dx)
        same_side = ((p-rgb).astype(np.int32)*(q-rgb)).sum(-1)>0
        ridge = valid & same_side & (np.minimum(left,right)>=44)
        pairs += ridge
        contrast = np.maximum(contrast,np.where(ridge,np.minimum(left,right),0).astype(np.uint8))
    keep = opaque & (pairs>=1) & (similar<=3)
    importance = np.minimum(255,contrast.astype(int)+pairs*12)
    priority[keep] = importance[keep]
    priority[[0,-1],:] = priority[:,[0,-1]] = 0
    return priority


def _gradients(rgb):
    """Detect sustained ramps at two scales, including isoluminant gradients."""
    # Smoothing is used only to estimate slope, never to paint a pixel.
    half = ndi.gaussian_filter(rgb.astype(np.float32),sigma=(1.2,1.2,0),mode='nearest')
    ramps = np.zeros(rgb.shape[:2],bool)
    for axis in (0,1):
        for step in (3,6):
            if len(rgb)<=2*step or rgb.shape[1]<=2*step:
                continue
            p = np.roll(half,step,axis=axis)
            q = np.roll(half,-step,axis=axis)
            d1,d2 = half-p,q-half
            same = (np.sign(d1)==np.sign(d2))
            lo = np.minimum(np.abs(d1),np.abs(d2))
            hi = np.maximum(np.abs(d1),np.abs(d2))
            rising = np.any(same & (lo>=1.25) & (lo>.32*hi) & (hi<44),axis=-1)
            if axis==0:
                rising[:step]=rising[-step:]=False
            else:
                rising[:,:step]=rising[:,-step:]=False
            ramps |= rising
    return ndi.maximum_filter(ramps,size=5)


def simplify(frames, priorities, profile):
    """Build shared OKLab ramps for coherent surfaces, exempt texture and ink."""
    step = 4.0 if profile=='soft' else 6.5
    targets,tones,keys = [],[],[]
    result = []
    spared = 0
    for frame,priority in zip(frames,priorities):
        a = np.array(frame.convert('RGBA'))
        result.append(a)
        rgb = a[...,:3].astype(np.int16)
        opaque = a[...,3]==255
        # Opposing second differences distinguish smooth gradients from
        # alternating patterns. Do not collapse a thin contrasting stripe.
        support = np.zeros(opaque.shape,np.uint8)
        texture = np.zeros_like(support)
        for dy,dx in AXES:
            p,q = _near(rgb,dy,dx),_near(rgb,-dy,-dx)
            close = (_distance(p,rgb)<22)&(_distance(q,rgb)<22)
            support += close
            texture += _distance(p+q,2*rgb)>20
        valid = ndi.minimum_filter(opaque,size=3,mode='constant') & (priority==0)
        smooth = valid & (support>=3) & (texture<=1)
        ramps = _gradients(rgb)
        spared += int((smooth & ramps).sum())
        smooth &= ~ramps
        ids = np.flatnonzero(smooth)
        targets.append(ids)
        swatches = a.reshape(-1,4)[ids,:3]
        tones.append(swatches)
        lab = oklab(swatches)*100
        # Luminance is stepped independently from hue. Slightly finer bins
        # near the ends avoid turning near-black lines into flat shadows.
        keys.append(np.rint(lab/[step,step*.68,step*.68]).astype(np.int16))
    rgb = np.concatenate(tones)
    if not len(rgb):
        return frames,dict(profile=profile,changed=0,eligible=0,protected_gradient_pixels=spared)
    bins = np.concatenate(keys).astype(np.int32)+128
    codes = bins[:,0]*65536 + bins[:,1]*256 + bins[:,2]
    _,ids,count = np.unique(codes,return_inverse=True,return_counts=True)
    ids = ids.ravel()
    mean = np.stack([np.bincount(ids,weights=v)/count for v in rgb.T],axis=1)
    error = np.sum((rgb-mean[ids])**2,axis=1)
    # Representative is an observed tone nearest to the group's centroid.
    best = np.full(len(mean),np.inf)
    np.minimum.at(best,ids,error)
    first = np.full(len(mean),len(ids),int)
    ties = np.flatnonzero(error==best[ids])
    np.minimum.at(first,ids[ties],ties)
    mapped = rgb[first[ids]]
    changed = (count[ids]>=3) & (_distance(mapped.astype(int),rgb)<=round(step*3)) & np.any(rgb!=mapped,axis=1)
    cursor = 0
    for a,positions in zip(result,targets):
        sl = slice(cursor,cursor+len(positions))
        take = changed[sl]
        a.reshape(-1,4)[positions[take],:3] = mapped[sl][take]
        cursor += len(positions)
    return [Image.fromarray(a) for a in result],dict(profile=profile,eligible=len(rgb),
        changed=int(changed.sum()),groups=int(np.sum(count>=3)),protected_gradient_pixels=spared)


def pixel_aa(frame, priority, strength):
    """Treat only the lighter side of a continuing internal stair. Never mix alpha."""
    a = np.asarray(frame.convert('RGBA'))
    rgb = a[...,:3].astype(np.float32)
    lum = rgb @ np.array([.2126,.7152,.0722],np.float32)
    valid = ndi.minimum_filter(a[...,3]==255,size=3,mode='constant') & (priority==0)
    valid[:2]=valid[-2:]=False
    valid[:,:2]=valid[:,-2:]=False
    candidates = np.zeros(valid.shape,bool)
    other = np.zeros_like(rgb)
    for dy,dx in ((1,1),(-1,1),(-1,-1),(1,-1)):
        p,q = _near(rgb,dy,0),_near(rgb,0,dx)
        corner = (valid & (_distance(p,q)<=23) &
                  (lum-_near(lum,dy,0)>=36) & (lum-_near(lum,0,dx)>=36) &
                  (_distance(_near(rgb,-dy,0),rgb)<21) & (_distance(_near(rgb,0,-dx),rgb)<21))
        # Require continuation along both sides of the diagonal. Reject
        # square corners, isolated dots, thin bright strokes and checkerboards.
        for j,i in ((dy,-dx),(-dy,dx)):
            corner &= (_distance(_near(rgb,j,i),rgb)<25)
            corner &= ((_distance(_near(rgb,j+dy,i),p)<29) |
                       (_distance(_near(rgb,j,i+dx),p)<29))
        corner &= _distance(_near(rgb,dy,dx),p)<28
        other[corner] = (p[corner]+q[corner])*.5
        candidates |= corner
    if not candidates.any():
        return frame,0
    colors = np.unique(a[a[...,3]==255,:3],axis=0)
    t = .23 if strength=='soft' else .37
    left,right = rgb[candidates],other[candidates]
    desired = (1-t)*left+t*right
    _,idx = cKDTree(oklab(colors)).query(oklab(desired))
    picked = colors[idx]
    span = right-left
    fraction = np.sum((picked-left)*span,axis=1)/np.sum(span*span,axis=1)
    residual = _distance(picked,left+span*fraction[:,None])
    take = (fraction>=t-.12)&(fraction<=t+.10)&(residual<=10)
    y,x = np.where(candidates)
    output = a.copy()
    output[y[take],x[take],:3] = picked[take]
    return Image.fromarray(output),int(take.sum())


def retain_details(originals, frames, priorities, temporal=None):
    """Recover lost contrast before the final bounded palette is fitted."""
    output = []
    count = 0
    for before,frame,priority in zip(originals,frames,priorities):
        src = np.asarray(before)
        dst = np.array(frame)
        difference = _distance(src[...,:3].astype(np.int16),dst[...,:3])
        candidates = (priority>=84) & (difference>=14) & (src[...,3]==255) & (dst[...,3]==255)
        if candidates.any():
            weakened = detail_priority(frame).astype(int)+20<priority
            take = candidates & (weakened | (priority>=210))
            dst[take] = src[take]
            count += int(take.sum())
        output.append(Image.fromarray(dst))
    if count and temporal and temporal.get('mode')=='palette_v2':
        prev_n = int(temporal.get('used_colors', 0))
        rgb = [np.asarray(f) for f in output]
        used = np.unique(np.concatenate([a[a[...,3]==255,:3] for a in rgb]),axis=0)
        temporal.update(common_palette=used.tolist(),used_colors=len(used),
                        opaque_palette_colors=len(used),
                        added_by_detail_protection=max(0, len(used)-prev_n))
    return output,count
