"""Source-guided geometry on the fixed cell grid. All replacement RGBs are observed."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
NEIGHBORS = DIRECTIONS + tuple((-dy, -dx) for dy, dx in DIRECTIONS)
KINDS = ('unchanged', 'sampling', 'clusters', 'curves', 'thickness', 'lines', 'gaps', 'accents')


def features(rgba):
    """Premultiply for comparisons only. RGB under zero alpha carries no evidence."""
    v = rgba.astype(np.float32)
    v[..., :3] *= v[..., 3:] / 255
    return v


def distance(a, b):
    return np.max(np.abs(a-b), axis=-1)


def sample_cells(raw, base, offset):
    """Resolve two observed tones and the footprint of the competing tone per cell.

    Sample in bounded strips. A single central hit is insufficient to promote a
    glint, and simple boundaries should not be confused with compact accents.
    """
    H, W = raw.shape[:2]
    h, w = base.shape[:2]
    dx, dy = offset
    sx, sy = W/w, H/h
    n = min(8, max(2, round(min(sx,sy))))
    uv = (np.arange(n)+.5)/n
    xx = np.clip(np.floor((np.arange(w)[:,None]+uv)*sx+dx).astype(int),0,W-1)
    yy = np.clip(np.floor((np.arange(h)[:,None]+uv)*sy+dy).astype(int),0,H-1)
    mean = np.empty(base.shape, np.float32)
    core = np.empty_like(base)
    other = np.empty_like(base)
    weight = np.empty((h,w), np.float32)
    compact = np.empty((h,w), bool)
    spans = np.empty((h,w,4), bool)
    radius = ((uv[:,None]-.5)**2 + (uv-.5)**2).ravel()
    inner = radius <= .14
    batch = max(1, 65536//(w*n*n))
    for start in range(0,h,batch):
        sl = slice(start,start+batch)
        rows = len(yy[sl])
        taps = raw[yy[sl,None,:,None],xx[None,:,None,:]].reshape(-1,n*n,4)
        p = features(taps)
        mid = features(base[sl]).reshape(-1,4)
        index = np.arange(len(p))
        mean[sl] = p.mean(1).reshape(rows,w,4)
        # Within an already coherent cell ignore JPEG ringing near the perimeter.
        center = np.median(p[:,inner],axis=1)
        k = np.argmin(distance(p,center[:,None]) + radius,axis=1)
        core[sl] = taps[index,k].reshape(rows,w,4)

        # Partition along the channel that best separates two local materials.
        axis = p.var(axis=1).argmax(axis=1)
        values = p[index,:,axis]
        lo, hi = values.min(1), values.max(1)
        for _ in range(3):
            upper = values > ((lo+hi)*.5)[:,None]
            count = upper.sum(1)
            high_sum = np.where(upper,values,0).sum(1)
            hi = high_sum / np.maximum(count,1)
            lo = (values.sum(1)-high_sum) / np.maximum(n*n-count,1)
        far = upper ^ (mid[index,axis] > (lo+hi)*.5)[:,None]
        amount = far.sum(1)
        tone = np.sum(p*far[...,None],axis=1)/np.maximum(amount,1)[:,None]
        k = np.argmin(np.where(far,distance(p,tone[:,None]) + radius,np.inf),axis=1)
        other[sl] = taps[index,k].reshape(rows,w,4)
        weight[sl] = (amount/(n*n)).reshape(rows,w)
        mask = far.reshape(-1,n,n)
        # Require a stroke to traverse the cell and to touch its central region.
        inside = far[:,radius<=.13 if n==2 else radius<=.065].any(axis=1)
        # Propagate from one end to the other. Unrelated speckles in every
        # column do not prove continuity. Diagonals must reach opposite corners.
        for direction,plane in enumerate((mask.transpose(0,2,1),mask)):
            connected = plane[:,0,:].copy()
            for step in range(1,n):
                grow = connected.copy()
                grow[:,1:] |= connected[:,:-1]
                grow[:,:-1] |= connected[:,1:]
                connected = grow & plane[:,step,:]
            # Multiple runs across the normal are repeated texture, not one stroke.
            runs = plane[:,:,0].astype(int)+(plane[:,:,1:] & ~plane[:,:,:-1]).sum(axis=2)
            single = (runs==1).all(axis=1)
            spans[sl,:,direction] = (connected.any(axis=1) & inside & single).reshape(rows,w)
        width = max(1,n//3)
        for direction,plane in enumerate((mask,mask[:,:,::-1]),2):
            ends = plane[:,:width,:width].any((1,2)) & plane[:,-width:,-width:].any((1,2))
            spans[sl,:,direction] = (ends & inside & spans[sl,:,:2].all(2).ravel()).reshape(rows,w)
        edge = mask[:,[0,-1],:].any((1,2)) | mask[:,:,[0,-1]].any((1,2))
        adjacent = ((mask[:,1:] & mask[:,:-1]).sum((1,2)) +
                    (mask[:,:,1:] & mask[:,:,:-1]).sum((1,2)))
        bright = (distance(p,tone[:,None]) <= 24) & far
        compact[sl] = (inside & ~edge & (amount>=3) & (adjacent>=amount-1) &
                       (bright.sum(1)>=amount*.8)).reshape(rows,w)
    return mean, core, other, weight, compact, spans


def curve_votes(mean, source, alternative, candidates):
    """Fit a quadratic boundary through eight flanking cross sections.

    Integrating the soft occupancy across each normal gives a subpixel edge
    coordinate. Excluding the center prevents its own stair from steering the fit.
    """
    result = np.zeros(candidates.shape, bool)
    ys,xs = np.nonzero(candidates)
    positions = np.array([-4,-3,-2,-1,1,2,3,4],np.float32)
    design = np.stack((positions**0,positions,positions**2),axis=1)
    fit = np.linalg.pinv(design)
    for start in range(0,len(ys),2048):
        y,x = ys[start:start+2048],xs[start:start+2048]
        a = source[y,x]
        delta = alternative[y,x]-a
        norm = np.sum(delta**2,axis=1)
        def occupancy(v):
            return np.clip(np.sum((v-a[:,None])*delta[:,None],axis=-1)/norm[:,None],0,1)
        for dy,dx in DIRECTIONS[:2]:
            # Normal points across the boundary, tangent follows it.
            i = positions.astype(int)[None,:,None]
            j = np.arange(-3,4)[None,None,:]
            strip = mean[y[:,None,None]+i*dy+j*dx,x[:,None,None]+i*dx+j*dy]
            field = occupancy(strip.reshape(len(x),-1,4)).reshape(len(x),8,7)
            direction = np.sign((field[:,:,-1]-field[:,:,0]).mean(1))
            # The two materials must bound the entire arc, with no intervening ridge.
            sides = (field[:,:,-1]-field[:,:,0])*direction[:,None]
            monotone = np.min(np.diff(field,axis=2)*direction[:,None,None],axis=(1,2)) > -.20
            cross = field.sum(axis=2)-3.5
            coeff = cross @ fit.T
            error = np.sqrt(np.mean((cross-coeff@design.T)**2,axis=1))
            vote = ((sides.min(1)>.64) & monotone & (error<.29) &
                    (np.abs(coeff[:,2])<.105) & (np.abs(coeff[:,1])<.78) &
                    (coeff[:,0]>.075) & (coeff[:,0]<.75))
            result[y[vote],x[vote]] = True
    return result


def propose(base, mean, core, other, weight, compact, spans, alpha_mode):
    """Differentiate flat fills, texture, lines, pinched channels and highlights."""
    h,w = weight.shape
    a, b, c = map(features,(base,other,core))
    output = base.copy()
    kinds = np.zeros((h,w),np.uint8)
    bonus = np.zeros((h,w),np.float32)
    opaque = base[...,3]==255
    border = np.zeros((h,w),bool)
    border[2:-2,2:-2] = True
    def offer(take, name, tone, gain):
        output[take] = tone[take]
        kinds[take] = KINDS.index(name)
        bonus[take] = gain

    # In flat interiors, prefer a real core sample over a peripheral outlier.
    dev = distance(c,a)
    stable = (distance(mean,c)<6) & (dev<=15) & (dev>=2)
    stable &= (distance(mean,c)+.6<distance(mean,a)) & opaque & (core[...,3]==255)
    offer(stable,'sampling',core,0)

    support = np.zeros((h,w),np.uint8)
    same_pair = np.zeros((h,w),bool)
    alternating = np.ones((h,w),bool)
    best = np.full((h,w),np.inf,np.float32)
    neighbor = base.copy()
    local_mid = ndi.median_filter(a,size=(3,3,1),mode='nearest')
    for dy,dx in NEIGHBORS:
        v = np.roll(a,(dy,dx),(0,1))
        similar = distance(a,v)<=3
        support += similar
        same_pair |= similar & (distance(a,np.roll(a,(-dy,-dx),(0,1)))<=3)
        if not dy or not dx:
            alternating &= (distance(a,np.roll(a,(2*dy,2*dx),(0,1)))<=3) & ~similar
        diff = distance(local_mid,v)
        mask = diff<best
        neighbor[mask] = np.roll(base,(dy,dx),(0,1))[mask]
        best[mask] = diff[mask]
    match = distance(a,local_mid)
    plain = (ndi.maximum_filter(distance(a,local_mid),3)<=22)
    clustered = (ndi.uniform_filter((match<5).astype(np.float32),3)>.74)
    speck = (plain & clustered & (support<=1) & ~same_pair & ~alternating &
             (match>=6) & (match<=18) & (best<=3) & border & opaque &
             (neighbor[...,3]==255) & (distance(mean,local_mid)<match*.72))
    offer(speck,'clusters',neighbor,5)

    contrast = distance(a,b)
    mixed = (contrast>=28) & (weight>=.15) & (weight<=.85)
    # Never import a hidden RGB value, or quantize soft alpha in color passes.
    solid = opaque & (other[...,3]==255)
    cut = (alpha_mode=='area') & (base[...,3]==255) & (other[...,3]==0)
    bridge = (alpha_mode=='area') & (base[...,3]==0) & (other[...,3]==255)
    mixed &= (solid | cut | bridge) & ~alternating
    arc = mixed & (weight>=.34) & (weight<=.66) & (support>=2)
    arc[:4] = arc[-4:] = False
    arc[:,:4] = arc[:,-4:] = False
    offer(curve_votes(mean,a,b,arc),'curves',other,18)

    thin = np.zeros((h,w),bool)
    lines = np.zeros_like(thin)
    gaps = np.zeros_like(thin)
    for i,(dy,dx) in enumerate(DIRECTIONS):
        def shift(v,k,normal=False):
            j,l = (-dx,dy) if normal else (dy,dx)
            return np.roll(v,(k*j,k*l),(0,1))
        left,right = shift(a,-1,True),shift(a,1,True)
        ends = (distance(shift(a,-1),b)<=24) & (distance(shift(a,1),b)<=24)
        flanked = (distance(left,b)>=32) & (distance(right,b)>=32)
        # A line represented by a minority of pixels may span several empty
        # cells. Require evidence at both ends of each proposed segment.
        crossing = spans[...,i]
        supported = crossing.copy()
        # Only the normal needs flanks within the canvas. A real channel
        # can reach the perimeter along its tangent. Never wrap around it.
        valid = np.ones((h,w),bool)
        if dx:
            valid[[0,-1],:] = False
        if dy:
            valid[:,[0,-1]] = False
        links = []
        for k in (-1,1):
            linked = ((distance(shift(a,k),b)<21) |
                      (shift(crossing,k) & shift(mixed,k) & (distance(shift(b,k),b)<21)))
            if dy:
                linked[0 if k*dy>0 else -1,:] = False
            if dx:
                linked[:,0 if k*dx>0 else -1] = False
            links.append(linked)
            supported &= linked
        path = valid & mixed & flanked & (contrast>=40) & (weight>=.18)
        # Do not extend a neighboring surface across a real edge. For a
        # multi-cell repair the two flanks must agree with the displaced fill.
        uniform = (distance(left,a)<30) & (distance(right,a)<30)
        prominence = np.minimum(distance(mean,shift(mean,-1,True)),distance(mean,shift(mean,1,True)))
        # A coarse grid can alias repeated checkerboards into identical cells.
        # A real thin feature must also stand out at the coarser scale.
        ridge = prominence >= np.minimum(14,contrast*.10)
        seed = path & supported & ((uniform & ridge) | ends)
        extend = ((links[0] & shift(seed,-1)) | (links[1] & shift(seed,1)))
        path = seed | (path & crossing & uniform & ridge & extend)
        # Negative space can be transparent, a flat backdrop, or a lighter
        # channel between two darker structures.
        gap = cut | (solid & (b[...,:3].mean(-1)>a[...,:3].mean(-1)+25) & (distance(left,right)<36))
        gaps |= path & gap
        lines |= path & ~gap & (solid | bridge)

        # A transient second row next to a continuous one-cell stroke.
        # Check the parallel run on both sides before changing its width.
        for side in (-1,1):
            parallel = shift(a,side,True)
            run = (distance(a,parallel)<19) & (distance(shift(a,-side,True),b)<19)
            for k in (-2,-1,1,2):
                run &= (distance(shift(parallel,k),a)<24) & (distance(shift(a,k),b)<24)
            thin |= run & mixed & border & (solid | cut) & (weight>=.42) & (contrast>=36)
    offer(thin,'thickness',other,15)
    offer(lines,'lines',other,42)
    offer(gaps,'gaps',other,47)
    # Require a compact, rare, high-contrast feature on a coherent material.
    nearby = sum((distance(np.roll(a,d,(0,1)),b)<28).astype(np.uint8) for d in NEIGHBORS)
    glint = (mixed & border & solid & compact & (contrast>=64) & (nearby==0) &
             (support>=4) & (weight>=.15) & (weight<.5))
    offer(glint,'accents',other,49)
    output[(kinds!=0)&(output[...,3]==0)] = 0
    return output,kinds,bonus


def compact_highlights(raw, base, offset, trial, kinds, bonus):
    """Trace bright components across cell seams before assigning one native pixel.

    A reflection straddling two cells can disappear in both votes. It must be
    small, coherent, surrounded by darker opaque material and absent in the
    reconstruction. Use the strongest supported cell, never two copies.
    """
    h,w = kinds.shape
    H,W = raw.shape[:2]
    sx,sy = W/w,H/h
    if min(sx,sy)<3:
        return
    # Resample only for detection. Keep exact observed RGB for the final vote.
    n = 4
    xx = np.clip(np.floor((np.arange(w*n)+.5)*sx/n+offset[0]).astype(int),0,W-1)
    yy = np.clip(np.floor((np.arange(h*n)+.5)*sy/n+offset[1]).astype(int),0,H-1)
    def luma(p):
        return p[...,:3].astype(np.float32) @ np.array([.2126,.7152,.0722],np.float32)
    lum = np.empty((n*h,n*w),np.float32)
    for start in range(0,n*h,128):
        p = raw[yy[start:start+128,None],xx]
        lum[start:start+128] = np.where(p[...,3]==255,luma(p),0)
    top = ndi.maximum_filter(lum,size=5)
    floor = ndi.grey_opening(lum,size=7)
    peaks = (lum>=145) & (lum>=top-40) & (lum-floor>=72)
    labels,count = ndi.label(peaks,np.ones((3,3)))
    if not count:
        return
    values = luma(base)
    for label,box in enumerate(ndi.find_objects(labels),1):
        y0,x0 = box[0].start,box[1].start
        y1,x1 = box[0].stop,box[1].stop
        if min(y0,x0,h*n-y1,w*n-x1)<2*n or max(y1-y0,x1-x0)>6:
            continue
        v,u = np.nonzero(labels[box]==label)
        if not 4<=len(u)<=22 or len(u)<.63*(y1-y0)*(x1-x0):
            continue
        v,u = v+y0,u+x0
        peak = np.median(lum[v,u])
        surround = lum[y0-2:y1+2,x0-2:x1+2]
        if (surround>=peak-60).sum()-len(u)>surround.size*.12:
            continue
        cells,hits = np.unique((v//n)*w+u//n,return_counts=True)
        # Prefer a location with strong overlap and a center near the peak.
        cy,cx = np.divmod(cells,w)
        dist = (cy+.5-(v.mean()+.5)/n)**2+(cx+.5-(u.mean()+.5)/n)**2
        k = np.argmax(hits-dist)
        y,x = cy[k],cx[k]
        patch = np.s_[y-1:y+2,x-1:x+2]
        if hits[k]<2 or np.any(base[patch][...,3]!=255) or kinds[y,x]>=3:
            continue
        if values[patch].max()>=peak-45 or peak-values[y,x]<80:
            continue
        if (kinds[patch]==KINDS.index('accents')).any():
            continue
        here = ((v//n)==y)&((u//n)==x)
        colors = raw[yy[v[here]],xx[u[here]]]
        chosen = np.argmin(np.abs(luma(colors)-peak))
        trial[y,x] = colors[chosen]
        kinds[y,x] = KINDS.index('accents')
        bonus[y,x] = 68


def evaluate(base, trial, mean, kinds, bonus):
    """Minimize an additive full-frame loss over connected edit alternatives.

    Every pair of interacting changes belongs to one region. A changed/unchanged
    boundary contributes entirely to the changed region. This makes the global
    comparison separable, including the cost of newly created exterior edges.
    """
    changed = (kinds!=0) & np.any(trial!=base, axis=-1)
    labels, count = ndi.label(changed,structure=np.ones((3,3),np.uint8))
    before, after = features(base), features(trial)
    scale = np.maximum(1.,distance(before,after)/52)
    original = distance(before,mean)/scale + np.where(changed,bonus,0)
    candidate = distance(after,mean)/scale
    delta = (candidate-original).astype(np.float64)
    for dy,dx in DIRECTIONS:
        sl = np.s_[:len(labels)-dy, max(0,-dx):labels.shape[1]-max(0,dx)]
        sr = np.s_[dy:, max(0,dx):labels.shape[1]-max(0,-dx)]
        reference = distance(mean[sl],mean[sr])
        def edge_cost(im):
            error = np.abs(distance(im[sl],im[sr])-reference)
            return np.minimum(48,error)*(.045 if dy and dx else .09)
        x,y = edge_cost(before),edge_cost(after)
        original[sl] += x
        # Assign each edge only once.
        delta[sl] += np.where(changed[sl],y-x,0)
        delta[sr] += np.where(~changed[sl],y-x,0)
    losses = np.bincount(labels.ravel(),weights=delta.ravel(),minlength=count+1)
    keep = losses < -.25
    keep[0] = False
    accepted = keep[labels]
    selected = np.where(accepted[...,None],trial,base)
    initial = float(original.sum(dtype=np.float64))
    metrics = dict(regions=int(count), accepted_regions=int(keep.sum()),
                   initial_loss=round(initial,3),
                   all_proposals_loss=round(initial+float(losses[1:].sum()),3),
                   selected_loss=round(initial+float(losses[keep].sum()),3))
    return selected,accepted,metrics


def refine_shapes(frame, guide, offset=(0.,0.), alpha_mode='preserve', palette=None, priority=None):
    """Return an RGBA frame and auditable shape corrections at native resolution."""
    base = np.asarray(frame.convert('RGBA'))
    h,w = base.shape[:2]
    report = dict(status='skipped',offset_px=list(offset),changed=0,
                  counts={name:0 for name in KINDS[1:]})
    if min(h,w)<5 or min(guide.width/w,guide.height/h)<1.5:
        report['reason']='insufficient-resolution'
        return frame.copy(),report
    raw = np.asarray(guide if guide.mode=='RGBA' else guide.convert('RGBA'))
    H,W = raw.shape[:2]
    if W%w==H%h==0 and not any(offset):
        native = raw[::H//h,::W//w]
        if np.all(raw.reshape(h,H//h,w,W//w,4)==native[:,None,:,None]):
            report['reason']='exact-grid'
            return frame.copy(),report
    mean,core,other,weight,compact,spans = sample_cells(raw,base,offset)
    trial,kinds,bonus = propose(base,mean,core,other,weight,compact,spans,alpha_mode)
    compact_highlights(raw,base,offset,trial,kinds,bonus)
    if palette is not None:
        def packed(rgb):
            v = np.asarray(rgb,dtype=np.uint32)
            return (v[...,0]<<16) | (v[...,1]<<8) | v[...,2]
        banned = (trial[...,3]>0) & ~np.isin(packed(trial),packed(palette))
        trial[banned] = base[banned]
        kinds[banned] = 0
    result,accepted,metrics = evaluate(base,trial,mean,kinds,bonus)
    if priority is not None:
        priority[accepted & (kinds>=KINDS.index('curves'))] = 115
        priority[accepted & (kinds==KINDS.index('accents'))] = 255
    report.update(status='evaluated', changed=int(accepted.sum()), evaluation=metrics)
    report['counts'] = {name:int(np.sum(accepted & (kinds==i))) for i,name in enumerate(KINDS) if i}
    report['examples_xy'] = {name:np.argwhere(accepted & (kinds==i))[:24,::-1].tolist()
                             for i,name in enumerate(KINDS) if i and report['counts'][name]}
    return Image.fromarray(result),report
