"""Align sampling boundaries without changing the output lattice or mixing RGB."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter


def _profiles(a, bands):
    # One independent projection per band of roughly four native cells.
    profiles = np.zeros((bands, a.shape[1]-1), np.float32)
    for j, strip in enumerate(np.array_split(a, bands, axis=0)):
        for start in range(0,len(strip),64):
            pix = strip[start:start+64].astype(np.float32)
            pix[...,:3] *= pix[...,3:]/255
            edge = np.max(np.abs(np.diff(pix,axis=1)),axis=2)
            profiles[j] += np.clip(edge-7,0,60).sum(axis=0)
    return profiles


def _boundary_field(a, cells, cross, prior):
    length = a.shape[1]
    pitch = length/cells
    rows = min(a.shape[0], max(1,round(cross/4)))
    zero = np.zeros((rows,cells+1),np.float32)
    stats = dict(shift_px=0.,local_boundaries=0,signal=0.,gain=0.)
    if pitch<2.4 or cells<6:
        return zero,stats
    edges = _profiles(a,rows)
    pos = (np.arange(1,length)-prior)/pitch
    nearest = np.rint(pos).astype(int)
    edges[:,(nearest<=0)|(nearest>=cells)] = 0
    freq = edges.sum(axis=0,dtype=np.float64)
    if freq.sum()<160:
        return zero,stats

    # Score a range of subcell phases on both strong and weak edges. Circular
    # distance prevents the left and right ends of one period from competing.
    residue = pos-nearest
    wave = np.exp(2j*np.pi*residue)
    phase = (freq @ wave)/freq.sum()
    choices = np.r_[0.,np.linspace(-.42,.42,25),np.angle(phase)/(2*np.pi)]
    costs = (np.cos(2*np.pi*(residue[None]-choices[:,None])) @ freq)/freq.sum()
    best = int(np.argmax(costs-.035*np.abs(choices)))
    gain = float(costs[best]-costs[0])
    selected = choices[best]
    stats.update(signal=round(float(abs(phase)),4),gain=round(gain,4))
    if abs(phase)>.92 and abs(np.angle(phase)*pitch/(2*np.pi))<.5:
        return zero,stats

    def accumulate(weights):
        # The nearest line index is monotone, so reduceat handles gaps
        # without materializing a dense pixel-by-cell matrix.
        points,starts = np.unique(nearest,return_index=True)
        out = np.zeros(zero.shape,weights.dtype)
        valid = (points>0)&(points<cells)
        out[:,points[valid]] = np.add.reduceat(weights,starts,axis=1)[:,valid]
        return out

    mass = accumulate(edges)
    covered = (mass.sum(0)>max(20,freq.sum()*.00015)).sum()
    if covered < max(5,cells*.10):
        return zero,stats
    offset = 0.
    if abs(phase)>.37 and gain>.045 and abs(selected)<=.46:
        offset = float(selected)
    stats['shift_px'] = round(offset*pitch,4)
    stats['tested'] = len(choices)
    # Use local phase only when several independent boundaries agree.
    # Limit each line's influence so one high-contrast silhouette cannot
    # position the entire grid. Reject low-signal textures and isolated edges.
    vector = accumulate(edges*wave[None])/np.maximum(1,mass)
    valid = (mass>max(30,edges.sum()/mass.size*.12)) & (np.abs(vector)>.52)
    strength = uniform_filter(valid.astype(np.float32),(1,9),mode='constant')*9
    smooth = lambda v: gaussian_filter(v,(.48,2.1),mode='nearest')
    consensus = smooth(np.where(valid,vector,0))/np.maximum(.001,smooth(valid.astype(np.float32)))
    correction = np.angle(consensus*np.exp(-2j*np.pi*offset))/(2*np.pi)
    trust = (strength>=4.9)&(np.abs(consensus)>.64)&(np.abs(correction)<.46)
    local = np.where(trust,correction,0)
    # Refine individual boundaries with sharp evidence at their actual location.
    residual = np.angle(vector*np.exp(-2j*np.pi*(offset+local)))/(2*np.pi)
    fine = trust & valid & (np.abs(residual)<.26) & (np.abs(vector)>.8)
    local += np.where(fine,residual*.7,0)
    # When cell widths alternate, neighboring lines can disagree even though
    # each individual line repeats at the same location in many distant bands.
    if rows>=5:
        repeat = valid.sum(axis=0)
        across = (vector*valid).sum(axis=0)/np.maximum(1,repeat)
        reliable = (repeat>=max(4,rows*.55)) & (np.abs(across)>.92)
        if reliable.sum()>=max(5,cells*.45):
            phase_line = np.angle(across)/(2*np.pi)
            stable = reliable & (np.abs(phase_line)<.46)
            local[:,stable] = phase_line[stable]-offset
    field = np.clip(offset+local,-.46,.46)*pitch
    field[np.abs(field)<.5] = 0
    field[:,[0,-1]] = 0
    stats['local_boundaries'] = int((np.abs(local[:,1:-1])*pitch>=.5).sum())
    return field.astype(np.float32),stats


def align_sampling(guide, target, offset=(0.,0.)):
    """Make a temporary aligned guide shared by sampling and shape validation."""
    w,h = target
    W,H = guide.size
    stats = dict(status='unchanged',target=[w,h],offset_px=list(offset))
    if min(W/w,H/h)<2.4:
        stats['status']='small-pitch'
        return guide,stats
    a = np.asarray(guide if guide.mode=='RGBA' else guide.convert('RGBA'))
    if W%w==H%h==0 and not any(offset):
        blocks = a.reshape(h,H//h,w,W//w,4)
        if np.all(blocks==blocks[:,0:1,:,0:1]):
            stats['status']='exact'
            return guide,stats
    fx,stats['x'] = _boundary_field(a,w,h,offset[0])
    fy,stats['y'] = _boundary_field(a.transpose(1,0,2),h,w,offset[1])
    if not np.any(fx) and not np.any(fy):
        return guide,stats

    # Interpolate coordinates only. Every sampled RGBA is copied verbatim.
    out = np.empty_like(a)
    moved = 0
    for start in range(0,H,96):
        stop = min(H,start+96)
        band = fx[max(0,int(start*len(fx)/H)-2):int(stop*len(fx)/H)+2]
        lines = fy[:,max(0,int(start*h/H)-2):int(stop*h/H)+3]
        if not np.any(band) and not np.any(lines):
            out[start:stop] = a[start:stop]
            continue
        y,x = np.mgrid[start:stop,:W]
        dx = map_coordinates(fx,[(y+.5)*len(fx)/H-.5,(x+.5-offset[0])*w/W],
                             order=1,mode='nearest')
        dy = map_coordinates(fy,[(x+.5)*len(fy)/W-.5,(y+.5-offset[1])*h/H],
                             order=1,mode='nearest')
        u = np.clip(x+np.rint(dx).astype(int),0,W-1)
        v = np.clip(y+np.rint(dy).astype(int),0,H-1)
        moved += np.count_nonzero((x!=u)|(y!=v))
        out[start:start+len(y)] = a[v,u]
    stats['samples_shifted'] = int(moved)
    if moved:
        stats['status']='aligned'
        return Image.fromarray(out),stats
    return guide,stats
