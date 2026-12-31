"""Rank regular grids by phase agreement across spatial bands."""
import numpy as np
from PIL import Image

def bands(img, axis):
    raw=np.asarray(img if img.mode=='RGBA' else img.convert('RGBA'))
    if axis==0:
        raw=raw.transpose(1,0,2)
    profiles=[]
    for strip in np.array_split(raw,6,axis=0):
        total=np.zeros(raw.shape[1]-1,np.float64)
        for start in range(0,len(strip),96):
            a=strip[start:start+96].astype(np.float32)
            a[:,:,:3]*=a[:,:,3,None]/255
            d=np.max(abs(np.diff(a,axis=1)),axis=2)
            total+=np.clip(d-5,0,60).sum(axis=0)
        profiles.append(total)
    return np.stack(profiles)

def axis_score(ps,n):
    length=ps.shape[1]+1
    x=np.arange(1,length)
    freqs=np.exp(2j*np.pi*n*x/length)
    mass=ps.sum(axis=1)
    good=mass>=max(120,float(mass.max())*.10)
    if good.sum()<2:return 0,0.,0.
    sums=np.sum(ps[good]*freqs,axis=1)/mass[good]
    z=sums.mean()
    g=length/n
    p=np.angle(z)*g/(2*np.pi)
    # Spatial coverage: one coincidental repeated pattern isn't sufficient.
    aligned=np.abs((x-p+g/2)%g-g/2)<=g*.21
    weights=ps[good].sum(axis=0)
    indices=np.rint((x[aligned]-p)/g).astype(int)
    scatter=np.bincount(np.clip(indices,0,n),weights=weights[aligned],minlength=n+1)[1:-1]
    coverage=np.count_nonzero(scatter>max(18,weights.sum()*.0007))/max(1,n-1)
    return float(abs(z)),float(p),float(coverage)


def guided_psf_phase(frames, target):
    """Estimate one conservative sub-cell origin for a manually confirmed grid.

    Reuse phase agreement of spatial edge bands. Abstain per axis for weak,
    conflicting or half-cell ambiguous evidence. Keep one shared phase for an
    animation; explicit framewise/adaptive grid paths already manage origins.
    """
    w, h = map(int, target)
    W, H = frames[0].size
    report = {"mode": "auto", "offset_px": [0., 0.], "axes": []}
    sample = sorted(set(np.linspace(0, len(frames)-1, min(6, len(frames)), dtype=int)))
    for i, (axis, n, pitch) in enumerate(((1, w, W/w), (0, h, H/h))):
        result = {"axis": "xy"[i], "pitch": round(pitch, 4), "status": "insufficient_evidence"}
        if pitch < 3 or n < 4:
            result["status"] = "pitch_too_small"
            report["axes"].append(result)
            continue
        probes = [axis_score(bands(frames[j], axis), n) for j in sample]
        result["samples"] = [{"signal": round(a, 4), "estimate": round(b, 4),
                              "coverage": round(c, 4)} for a,b,c in probes]
        good = [(a,b,c) for a,b,c in probes if a >= .42 and c >= .22]
        if len(good) < max(1, (len(sample)+1)//2):
            report["axes"].append(result)
            continue
        # The phase wraps at half a cell. Without absolute origin evidence the
        # sign there is ambiguous, so don't translate a sprite by a whole cell.
        if any(abs(b) >= .47*pitch for a,b,c in good):
            result["status"] = "half_cell_ambiguous"
        elif max(b for a,b,c in good)-min(b for a,b,c in good) > max(.5, .14*pitch):
            result["status"] = "conflicting_frames"
        else:
            p = float(np.average([b for a,b,c in good], weights=[a*c for a,b,c in good]))
            result["estimate"] = round(p, 4)
            if abs(p) < .25:
                result["status"] = "already_aligned"
            else:
                result["status"] = "applied"
                report["offset_px"][i] = round(p, 4)
        report["axes"].append(result)
    report["status"] = "applied" if any(report["offset_px"]) else "unchanged"
    return tuple(report["offset_px"]), report

def exact_grid(frames, bounds, max_height=512):
    """Find a common integer enlargement from every RGBA transition."""
    W, H = frames[0].size
    edges_x = np.zeros(W - 1, bool)
    edges_y = np.zeros(H - 1, bool)
    for im in frames:
        a = np.asarray(im if im.mode=='RGBA' else im.convert('RGBA'))
        for start in range(0,H,128):
            strip = a[start:start+129]
            edges_x |= np.any(strip[:, 1:] != strip[:, :-1], axis=(0, 2))
            edges_y[start:start+128] |= np.any(strip[1:] != strip[:-1], axis=(1, 2))
            if edges_x[0] or edges_y[0]:
                return None
    x = np.flatnonzero(edges_x) + 1
    y = np.flatnonzero(edges_y) + 1
    step = int(np.gcd.reduce(np.r_[W, H, x, y]))
    w, h = W // step, H // step
    if step < 2 or not bounds[0] <= w <= bounds[1] or not 4 <= h <= max_height:
        return None
    coverage = [len(x) / (w-1), len(y) / (h-1)]
    # An isolated rectangle or a flat canvas cannot establish a grid.
    if min(len(x), len(y)) < 3 or min(coverage) < .17:
        return None
    return dict(size=[w, h], offset_px=[0., 0.], pitch_px=[step, step],
                score=1., axis_signal=[1., 1.], coverage=coverage, exact=True)


def _regional_axis(profiles, lower, upper):
    """Ignore phase cancellation across bands only with clear repeated edges."""
    length = profiles.shape[1]+1
    upper = min(upper,int(length/2.4))
    mass = profiles.sum(1)
    good = mass>=max(160,float(mass.max())*.1)
    if good.sum()<3 or upper<lower:
        return None
    p = profiles[good]/mass[good,None]
    spectrum = np.abs(np.fft.rfft(p,n=length,axis=1))
    scores = spectrum.mean(axis=0)
    order = sorted(range(lower,upper+1),key=lambda n:(-round(float(scores[n]),6),n))
    # Irregular origins can make a harmonic marginally stronger than its
    # fundamental. Prefer the coarser grid only within that narrow tie.
    n = min(k for k in order if scores[k]>=scores[order[0]]-.04 and order[0]%k==0)
    # A pattern must recur on many different lines. A single border, a
    # comb with several indistinguishable periods, or noise is ambiguous.
    distributed = (1/(p*p).sum(1))>=max(4,n*.16)
    strong = (spectrum[:,n]>.52) & distributed
    rival = next((k for k in order if k%n),None)
    margin = float(scores[n]-scores[rival]) if rival else float(scores[n])
    if scores[n]<.58 or strong.mean()<.60 or margin<.09:
        return None
    return n,round(float(scores[n]),5),round(margin,5),round(float(strong.mean()),4)


def rank_grid(frames,bounds,*,extended_exact=False,adaptive=False,max_height=512):
    W,H=frames[0].size
    if any(im.size!=(W,H) for im in frames):raise ValueError('Os quadros precisam ter o mesmo tamanho de entrada.')
    exact = exact_grid(frames, (4, 1024), 1024) if extended_exact else exact_grid(frames, bounds)
    if exact and (not adaptive or min(exact['coverage'])>.55):
        return dict(status='supported', tested=1, score_margin=None, chosen=exact, candidates=[exact])
    # Keep one pitch and phase for the entire animation rather than introducing shimmer.
    pick=sorted(set(np.linspace(0,len(frames)-1,min(6,len(frames)),dtype=int)))
    ps=[np.concatenate([bands(frames[i],axis) for i in pick]) for axis in (1,0)]
    if exact:
        # Sparse transitions may all lie on even coordinates only because
        # separate regions have different origins on a much coarser grid.
        x,y = _regional_axis(ps[0],*bounds),_regional_axis(ps[1],4,max_height)
        if (not x or not y or min(x[1],y[1])<.9 or
            x[0]*2>exact['size'][0] or y[0]*2>exact['size'][1]):
            return dict(status='supported',tested=1,score_margin=None,chosen=exact,candidates=[exact])
    choices=[]
    for w in range(bounds[0],bounds[1]+1):
        h=round(w*H/W)
        if min(W/w,H/max(1,h))<2.4 or h<4 or h>max_height:continue
        cx,dx,kx=axis_score(ps[0],w);cy,dy,ky=axis_score(ps[1],h)
        support=min(kx,ky)
        score=(cx*cy)**.5*(.50+.50*min(1,support/.38))
        choices.append(dict(size=[w,h],offset_px=[round(dx,4),round(dy,4)],
                            pitch_px=[round(W/w,4),round(H/h,4)],score=round(score,5),
                            axis_signal=[round(cx,4),round(cy,4)],coverage=[round(kx,3),round(ky,3)]))
    if not choices and not adaptive:raise ValueError('O intervalo não contém uma grade válida.')
    choices.sort(key=lambda c:(-c['score'],c['size'][0]))
    if adaptive:
        x = _regional_axis(ps[0],*bounds)
        y = _regional_axis(ps[1],4,max_height)
        if x and y:
            w,h = x[0],y[0]
            regional = dict(size=[w,h],pitch_px=[round(W/w,4),round(H/h,4)],
                            offset_px=[0.,0.],axis_signal=[x[1],y[1]],
                            score=round((x[1]*y[1])**.5,5),band_support=[x[3],y[3]])
            harmonic = (choices and choices[0]['size'][0]>w and
                        choices[0]['size'][0]%w==0 and choices[0]['size'][1]%h==0)
            if not choices or regional['score']>choices[0]['score']+.10 or (harmonic and regional['score']>.75):
                return dict(status='supported',method='regional',tested=len(choices)+1,
                            score_margin=min(x[2],y[2]),chosen=regional,
                            candidates=[regional]+choices[:9])
    if not choices:raise ValueError('O intervalo não contém uma grade válida.')
    best=choices[0]
    if adaptive:
        # Opposite local phases can average to exactly half a cell. Anchoring to
        # that mean would move a whole band by one native pixel.
        for axis,profile in enumerate(ps):
            if abs(best['offset_px'][axis])<.35*best['pitch_px'][axis]:
                continue
            angles = np.angle(np.fft.rfft(profile,n=profile.shape[1]+1,axis=1)[:,best['size'][axis]])/(2*np.pi)
            active = profile.sum(1)>profile.sum(1).max()*.1
            if np.sum(active & (angles>.22))>=2 and np.sum(active & (angles<-.22))>=2:
                best['offset_px'][axis]=0.
    # Ignore an exact finer subdivision as an alternative root.
    competitor=next((c for c in choices[1:] if c['size'][0] % best['size'][0] !=0),None)
    margin=best['score']-(competitor['score'] if competitor else 0.)
    supported=(min(best['axis_signal'])>=.29 and min(best['coverage'])>=.27
               and best['score']>=.32 and margin>=.055)
    return {'status':'supported' if supported else 'ambiguous','tested':len(choices),
            'score_margin':round(margin,5),'chosen':best,'candidates':choices[:10]}

def extract(im, candidate, alpha='preserve', *, sampler='unified'):
    a=np.asarray(im.convert('RGBA'));H,W=a.shape[:2]
    w,h=candidate['size'];dx,dy=candidate['offset_px']
    sx,sy=W/w,H/h
    if dx == dy == 0 and W % w == H % h == 0:
        native = a[::H//h, ::W//w]
        if np.all(a.reshape(h,H//h,w,W//w,4) == native[:,None,:,None]):
            out = native.copy()
            if alpha in ('area', 'center'):
                out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
                out[out[..., 3] == 0] = 0
            return Image.fromarray(out)
    if sampler == 'unified':
        from weft.grade import sampled_cut
        return sampled_cut(a, (w, h), offset=(dx, dy), alpha_mode=alpha)
    if sampler != 'legacy3x3':
        raise ValueError('Invalid sampler mode')
    # Legacy 3x3 fixed-tap extractor retained strictly for A/B benchmarking.
    # exactly w × h slots (including transparent/flat padding at the perimeter).
    X=(np.arange(w)+.5)*sx+dx
    Y=(np.arange(h)+.5)*sy+dy
    taps=[];weights=[]
    for j in (0.,-.21,.21):
        for i in (0.,-.21,.21):
            x=np.clip(np.floor(X+i*sx).astype(int),0,W-1)
            y=np.clip(np.floor(Y+j*sy).astype(int),0,H-1)
            taps.append(a[y[:,None],x])
            weights.append(1. if j==i==0. else (.5 if i==0 or j==0 else .30))
    b=np.stack(taps).astype(np.int16)
    # Match a coherent core color; never average the RGB samples.
    costs=np.zeros(b.shape[:3],np.float32)
    prem=b.astype(np.float32)
    prem[:,:,:,:3]*=prem[:,:,:,3,None]/255
    for i,weight in enumerate(weights):
        # A single weakly supported vote should not erase the cell center.
        costs+=weight*np.minimum(np.max(abs(prem-prem[i]),axis=3),38)
    costs[0]-=4
    idx=np.argmin(costs,axis=0)
    y,x=np.indices((h,w))
    out=b[idx,y,x].astype(np.uint8)
    if alpha=='center':
        out[:,:,3]=np.where(b[0,:,:,3]>=128,255,0)
        # For pixels kept only by the center, do not import hidden RGB.
        keep=(out[:,:,3]==255)&(b[idx,y,x,3]<128)
        out[keep,:3]=b[0,:,:,:3][keep]
    elif alpha=='area':
        covered=(b[:,:,:,3]>=128).sum(axis=0)>=5
        # Restrict the winner to visible taps when the majority retains a cell.
        missing = covered & (out[:,:,3] < 128)
        if missing.any():
            visible_cost = np.where(b[...,3] >= 128, costs, np.inf)
            choice = visible_cost.argmin(axis=0)
            out[missing] = b[choice[missing], y[missing], x[missing]]
        out[:,:,3]=np.where(covered,255,0)
    out[out[:,:,3]==0]=0
    return Image.fromarray(out)
