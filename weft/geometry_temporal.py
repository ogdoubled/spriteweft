"""Suppress isolated conversion flicker only at ambiguous stationary boundaries."""
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, uniform_filter


def _features(pixels):
    v = pixels.astype(np.float32)
    v[...,:3] *= v[...,3,None]/255
    return v


def _distance(a,b):
    return np.abs(a-b).max(axis=-1)


def _sample(guide, size, offset, y, x):
    w,h = size
    W,H = guide.size
    raw = np.asarray(guide)
    # The CLI provides RGBA guides. Project every candidate through its own
    # phase so equal output locations refer to the same part of the drawing.
    levels = (np.arange(6)+.5)/6
    u = np.clip(np.floor((x[:,None]+levels)*W/w+offset[0]).astype(int),0,W-1)
    v = np.clip(np.floor((y[:,None]+levels)*H/h+offset[1]).astype(int),0,H-1)
    return raw[v[:,:,None],u[:,None,:]].reshape(len(y),36,4)


def stabilize_shapes(frames, guides, offsets, alpha_mode='preserve', priorities=None, *, loop=False):
    n = len(frames)
    if n<3 or len(guides)!=n or len(offsets)!=n:
        raise ValueError('A estabilização de formas precisa de pelo menos três quadros com suas referências.')
    w,h = frames[0].size
    if n*w*h>8_000_000:
        raise ValueError('Estabilize no máximo 8 megapixels nativos por ciclo.')
    raw = [np.asarray(f.convert('RGBA')) for f in frames]
    result,counts = [],[]
    for i,current in enumerate(raw):
        # Wrap cyclically only when the caller explicitly declares a looping cycle.
        if (not loop and (i==0 or i==n-1)) or min(w,h)<5:
            result.append(frames[i])
            counts.append(0)
            continue
        i_prev = (i - 1) % n
        i_next = (i + 1) % n
        prev,mid,nxt = map(_features,(raw[i_prev], current, raw[i_next]))
        stable = _distance(prev,nxt)<14
        diff = _distance(prev,mid)
        drift = diff>=36
        # A moving edge changes multiple neighboring cells. Reject wider
        # changes and adjacent discrepancies, including one-frame gestures.
        isolated = uniform_filter(drift.astype(np.float32),3,mode='constant')<.12
        candidate = stable & isolated & drift & ~maximum_filter(~stable,3)
        candidate[[0,-1],:] = candidate[:,[0,-1]] = False
        if alpha_mode!='area':
            candidate &= mid[...,3]==prev[...,3]
        candidate &= ((mid[...,3]==255)|(mid[...,3]==0)) & ((prev[...,3]==255)|(prev[...,3]==0))
        if priorities is not None:
            candidate &= priorities[i]<200
        # Both materials must continue next to the disputed cell.
        same = np.zeros((h,w),bool)
        other = same.copy()
        for direction in ((1,0),(-1,0),(0,1),(0,-1)):
            adjacent = np.roll(mid,direction,(0,1))
            same |= _distance(adjacent,mid)<23
            other |= _distance(adjacent,prev)<23
        y,x = np.where(candidate & same & other)
        out = current.copy()
        edits = 0
        for start in range(0,len(y),4096):
            u,v = x[start:start+4096],y[start:start+4096]
            samples = [_sample(guides[j],(w,h),offsets[j],v,u) for j in (i_prev,i,i_next)]
            values = [_features(s) for s in samples]
            # A true blink, glint or fast displacement changes the original
            # even when both neighboring frames are identical.
            if not len(v):
                continue
            agreement = np.maximum(*[_distance(values[1],values[k]).mean(1) for k in (0,2)])
            limit = diff[v,u]*.20
            a = _distance(values[1],mid[v,u,None])
            b = _distance(values[1],prev[v,u,None])
            take = ((agreement<=limit) & ((a<=24).mean(1)>=.24) & ((b<=24).mean(1)>=.32))
            if not take.any():
                continue
            yy,xx = v[take],u[take]
            if alpha_mode=='area':
                out[yy,xx,3] = raw[i_prev][yy,xx,3]
            observed = samples[1][take,b[take].argmin(1)]
            out[yy,xx,:3] = observed[:,:3]
            out[yy,xx] = np.where((out[yy,xx,3]>0)[:,None],out[yy,xx],0)
            edits += len(yy)
        result.append(Image.fromarray(out))
        counts.append(edits)
    return result,dict(changed=sum(counts),changed_per_frame=counts)
