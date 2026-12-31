"""Discover regularly separated panels and fit their lattices independently."""
import numpy as np
from weft.grid_recover import rank_grid


def _divisions(pixels):
    # Test strips spanning the entire image, allowing slight JPEG ringing.
    length = pixels.shape[1]
    if length < 48:
        return 1
    lines = pixels[::max(1,len(pixels)//256)].astype(np.float32)
    lines[...,:3] *= lines[...,3:]/255
    flat = np.max(np.ptp(lines,axis=0),axis=-1)<=16
    spans = np.flatnonzero(np.diff(np.r_[0,flat,0])).reshape(-1,2)
    gaps = [(int(a),int(b)) for a,b in spans if a and b<length and b-a>=max(3,length*.002)]
    count = len(gaps)+1
    if not 2<=count<=16 or length/count<24:
        return 1
    step = length/count
    colors = []
    for i,(a,b) in enumerate(gaps,1):
        cut = round(i*step)
        # Allow centered tall sprites inside square cells (e.g. ~13% side margin -> ~26% gap);
        # flat.mean()<=.45, center offset, and strip uniformity still prevent spurious cuts.
        if not (a<cut<b and b-a<=.36*step and abs((a+b)/2-cut)<.065*step):
            return 1
        # A narrow bridge missed by the fast scan still vetoes the cut.
        strip = pixels[:,cut-1:cut+1].astype(np.float32)
        strip[...,:3] *= strip[...,3:]/255
        if np.ptp(strip.reshape(-1,4),axis=0).max()>18:
            return 1
        colors.append(strip.mean((0,1)))
    if np.ptp(colors,axis=0).max()>18 or flat.mean()>.45:
        return 1
    return count


def panel_layout(image):
    a = np.asarray(image)
    layout = (_divisions(a),_divisions(a.transpose(1,0,2)))
    return layout if layout[0]*layout[1]<=128 else (1,1)


def _pitch_breaks(a):
    """Probe the orthogonal pitch in twelve strips, even with no gutters."""
    height,width=a.shape[:2]
    if width<72 or height<32:
        return 1
    columns=((np.arange(96)+.5)*width/96).astype(int)
    p=a[:,columns].astype(np.float32)
    p[...,:3]*=p[...,3:]/255
    d=np.clip(np.max(np.abs(np.diff(p,axis=0)),axis=2)-7,0,60)
    profiles=d.reshape(height-1,12,8).sum(2).T
    mass=profiles.sum(1)
    power=np.abs(np.fft.rfft(profiles,n=height,axis=1))/np.maximum(1,mass[:,None])
    power[:,:6]=0
    # A step of 2 can have the Nyquist peak, so keep the last bin.
    bins=np.arange(power.shape[1])
    peak=power.max(1)
    period=np.argmax(power>=peak[:,None]-.045,axis=1)
    dispersed=mass**2/np.maximum(1,(profiles**2).sum(1))
    good=(peak>.55)&(mass>=400)&(dispersed>=np.maximum(4,.2*period))
    # A repeated motif may share several candidate fundamentals.
    rivals=(bins[None,:]%np.maximum(period[:,None],1))!=0
    good &= (peak-(power*rivals).max(1))>.1
    if good.sum()<10:
        return 1
    for count in (2,3,4):
        groups=period.reshape(count,-1)
        valid=good.reshape(count,-1)
        med=np.median(groups,axis=1)
        if np.any(valid.sum(1)<groups.shape[1]-1):
            continue
        if np.any(valid & (np.abs(groups-med[:,None])>.5)):
            continue
        if np.all(np.abs(np.diff(med))>=np.maximum(2,.09*med[:-1])):
            return count
    return 1


def pitch_layout(image):
    a=np.asarray(image)
    return _pitch_breaks(a),_pitch_breaks(a.transpose(1,0,2))


def confident(decision):
    c = decision['chosen']
    return decision['status']=='supported' and (c.get('exact') or
            (min(c['axis_signal'])>=.32 and c['score']>=.38))


def independent_grid(frames, limit=1024):
    """Return None when weak frames require the shared solver."""
    rows = []
    for frame in frames:
        try:
            result = rank_grid([frame],(4,limit),extended_exact=limit>512,
                               adaptive=True,max_height=limit)
        except ValueError:
            return None
        if not confident(result):
            return None
        rows.append(dict(result['chosen'],score_margin=result['score_margin'],
                         tested=result['tested']))
    slot = [max(c['size'][d] for c in rows) for d in (0,1)]
    # The slot is only a storage rectangle, never a sampling hypothesis.
    return dict(status='supported',method='per-frame',per_frame=rows,
                chosen=dict(size=slot),tested=sum(c['tested'] for c in rows),
                mixed_sizes=any(c['size']!=slot for c in rows))


def centered_box(size, slot):
    x,y = ((s-n)//2 for n,s in zip(size,slot))
    return x,y,x+size[0],y+size[1]
