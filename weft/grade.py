"""Local, deterministic grid inspection. No networks, writes, ML or app state."""
from __future__ import annotations
from itertools import product
import math
import numpy as np
from PIL import Image

def valid(image, target=None):
    w,h=image.size
    if w<2 or h<2 or w*h>24_000_000 or max(w,h)>6000:
        raise ValueError('Use uma imagem com dois eixos e até 24 megapixels/6000 px por eixo.')
    if target is not None:
        if len(target)!=2 or any(type(v)!=int or not 1<=v<=1024 for v in target):
            raise ValueError('O alvo deve ter largura e altura inteiras entre 1 e 1024.')
        if target[0]>w or target[1]>h:
            raise ValueError('O protótipo não amplia a resolução nativa.')

def rgba(image):
    a=np.array(image.convert('RGBA'))
    return a

def signal(a):
    a=a.astype(np.float32)
    a[:,:,:3]*=a[:,:,3,None]/255
    return a

def profile(a, axis):
    dif=np.max(np.abs(np.diff(a,axis=axis)),axis=2)
    return np.clip(dif-9,0,76).sum(axis=(0 if axis==1 else 1)).astype(float)

def phase_candidate(w,n,g,phases,total):
    length=len(w)+1
    x=np.arange(1,length,dtype=float)
    sigma=max(.48,min(1.0,g*.16))
    delta=np.abs((x[None,:]-phases[:,None]+g/2)%g-g/2)
    # Prevent a too-small grid looking good only because every point is near some line.
    q=np.exp(-.5*(delta/sigma)**2)
    q0=np.exp(-.5*(np.linspace(-g/2,g/2,80)/sigma)**2).mean()
    lift=(q@w/max(1.,total)-q0)/max(.01,1-q0)
    ix=int(np.argmax(lift-.045*np.minimum(phases,g-phases)/g))
    p=float(phases[ix]); lift=float(lift[ix]); zero=float((q[0]@w/max(1,total)-q0)/max(.01,1-q0))
    # Prefer the canvas border when phase zero is compatible with the edge evidence;
    # never add partial rows/cols simply because the phase differs by a fraction.
    if zero>=lift-.045:
        p=0.;lift=zero
    near=np.abs((x-p+g/2)%g-g/2)<=min(g*.31,1.25)
    k=np.rint((x[near]-p)/g).astype(int)
    mass=np.bincount(np.clip(k,0,n),weights=w[near],minlength=n+1)[1:-1]
    if len(mass):
        covered=float(np.count_nonzero(mass>max(18,total*.003)) / max(1,n-1))
    else:covered=0.
    return {'n':n,'p':p,'pitch':g,'lift':lift,'coverage':covered,
            'score':float(np.clip(lift,0,1)*(.48+.52*min(1,covered/.44)))}

def axis(w, target=None):
    length=len(w)+1
    total=float(w.sum())
    if total<24:return []
    out=[]
    for n in sorted(set(range(4,min(128,int(length/2.5))+1))|({target} if target and target>=2 else set())):
        g=length/n
        if g<1.8:continue
        p=np.arange(12,dtype=float)*g/12
        value=phase_candidate(w,n,g,p,total)
        out.append(value)
    return sorted(out,key=lambda r:(-r['score'],r['n']))

def grid(x,y):
    nonzero=(min(x['p'],x['pitch']-x['p'])/x['pitch']+min(y['p'],y['pitch']-y['p'])/y['pitch'])
    score=math.sqrt(max(0,x['score']*y['score']))-.045*nonzero
    return {'size':[x['n'],y['n']], 'phase':[round(x['p'],3),round(y['p'],3)],
        'pitch':[round(x['pitch'],5),round(y['pitch'],5)],'score':round(score,5),
        'axis_lift':[round(x['lift'],5),round(y['lift'],5)],
        'boundary_support':[round(x['coverage'],4),round(y['coverage'],4)]}

def fallback(image, size, score=None):
    w,h=image.size; n,m=size
    return {'size':[n,m],'phase':[0.,0.],'pitch':[w/n,h/m],'score':score,
            'axis_lift':None,'boundary_support':None}

def exact_native(a, c):
    H,W=a.shape[:2]; w,h=c['size']
    if W%w or H%h or min(W//w,H//h)<2:return None
    x,y=W//w,H//h
    b=a[::y,::x].copy()
    if np.array_equal(a,b.repeat(y,axis=0).repeat(x,axis=1)):return Image.fromarray(b)
    return None

def _integrate_axis(values, count):
    """Integrate piecewise-constant pixels at exact fractional boundaries."""
    length = values.shape[1]
    if length == count:
        return values
    edges, remainder = np.divmod(np.arange(count + 1) * length, count)
    sums = np.empty((len(values), length + 1), dtype=np.int64)
    sums[:, 0] = 0
    np.cumsum(values, axis=1, out=sums[:, 1:])
    integral = sums[:, edges] * count
    integral[:, :-1] += values[:, edges[:-1]] * remainder[:-1]
    return np.diff(integral, axis=1)


def _shift_for_offset(a, offset):
    """Apply integer-clamped subpixel phase shift via zero-copy coordinate lookup when non-zero."""
    dx, dy = float(offset[0]), float(offset[1])
    if dx == 0.0 and dy == 0.0:
        return a
    # Keep exact continuous offset in sampling rather than rounding the whole raster here.
    return a


def _integrate_axis_offset(values: np.ndarray, count: int, offset: float) -> np.ndarray:
    """Exact fractional box integral of rows along axis 1 with subpixel shift `offset`."""
    length = values.shape[1]
    pitch = length / count
    edges = np.clip(np.arange(count + 1, dtype=np.float64) * pitch + offset, 0.0, float(length))
    sums = np.zeros((values.shape[0], length + 1), dtype=np.float64)
    np.cumsum(values, axis=1, out=sums[:, 1:])
    idx = np.clip(np.floor(edges).astype(int), 0, length - 1)
    frac = edges - idx
    # Exact continuous antiderivative at `edges`: sums[:, idx] + frac * values[:, idx].
    interp = sums[:, idx] + values[:, idx] * frac[None, :]
    widths = np.maximum(np.diff(edges), 1e-6)
    return np.diff(interp, axis=1) / widths[None, :]


def area_alpha(alpha, size, offset=(0., 0.)):
    """Exact area average, rounded once. Works on non-integer grids and subpixel offsets."""
    w, h = size
    H, W = alpha.shape
    if alpha.min() == 255:
        return np.full((h, w), 255, np.uint8)
    dx, dy = float(offset[0]), float(offset[1])
    if dx == 0.0 and dy == 0.0:
        if H * w > W * h:
            return area_alpha(alpha.T, (h, w)).T
        numerator = _integrate_axis(_integrate_axis(alpha, w).T, h).T
        divisor = (W if w != W else 1) * (H if h != H else 1)
        return ((numerator.astype(np.int64) + divisor // 2) // divisor).astype(np.uint8)
    # Exact fractional boundary integration on both axes (no outward floor/ceil dilution!).
    horiz = _integrate_axis_offset(alpha.astype(np.float64), w, dx)
    both = _integrate_axis_offset(horiz.T, h, dy).T
    return np.clip(np.rint(both), 0, 255).astype(np.uint8)


def _sample_groups(length, count, offset=0.0):
    # Cells of a fractional grid may have different numbers of samples.
    pitch = length / count
    off = float(offset)
    groups = {}
    for i in range(count):
        # Select pixels whose centers (t + 0.5) lie inside the cell core [lo, hi],
        # preventing a neighbor pixel with 0.02 px overlap from diluting the cell.
        lo = (i + .12) * pitch + off
        hi = (i + .88) * pitch + off
        start = max(0, math.ceil(lo - 0.5))
        end = min(length, math.floor(hi - 0.5) + 1)
        if end <= start:
            c = min(length - 1, max(0, math.floor((i + .5) * pitch + off)))
            taps = np.array([c], dtype=int)
        elif end - start > 13:
            taps = np.linspace(start, end - 1, 13, dtype=int)
        else:
            taps = np.arange(start, end)
        groups.setdefault(len(taps), []).append((i, taps))
    for group in groups.values():
        ids, taps = map(np.asarray, zip(*group))
        dist = ((taps + .5 - ((ids[:, None] + .5) * pitch + off)) / pitch) ** 2
        yield ids, taps, dist


def _sample_colors(pixels, radius2):
    rgb = pixels[..., :3].astype(float)
    alpha = pixels[..., 3]
    if np.all(alpha == 255):
        median = np.median(rgb, axis=1)
    else:
        # Weight the median by opacity. Hidden RGB and faint matte colors
        # must not outvote the foreground. Average the two middle ranks on ties.
        order = rgb.argsort(axis=1)
        mass = np.take_along_axis(alpha[..., None], order, axis=1).cumsum(axis=1)
        mid = mass[:, -1:, :]
        ordered = np.take_along_axis(rgb, order, axis=1)
        lo = (2 * mass >= mid).argmax(axis=1, keepdims=True)
        hi = (2 * mass > mid).argmax(axis=1, keepdims=True)
        median = (np.take_along_axis(ordered, lo, axis=1) +
                  np.take_along_axis(ordered, hi, axis=1))[:, 0] / 2
    cost = np.abs(rgb - median[:, None]).sum(axis=2)
    cost -= 9 * (np.exp(-3.2 * radius2) * alpha / 255)
    cost[alpha == 0] = np.inf
    return pixels[np.arange(len(pixels)), cost.argmin(axis=1)]


def sampled_cut(a, size, mode='medoid', offset=(0., 0.), alpha_mode='preserve'):
    """Select observed RGB in bounded batches with phase offset and exact area alpha."""
    w, h = size
    H, W = a.shape[:2]
    dx, dy = float(offset[0]), float(offset[1])
    if (W, H) == (w, h) and dx == 0.0 and dy == 0.0:
        out = a.copy()
        if alpha_mode in ('area', 'center'):
            out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
            out[out[..., 3] == 0] = 0
        return Image.fromarray(out)
    if dx == 0.0 and dy == 0.0 and W % w == H % h == 0:
        native = a[::H//h, ::W//w]
        blocks = a.reshape(h, H//h, w, W//w, 4)
        if np.all(blocks == native[:, None, :, None]):
            out = native.copy()
            if alpha_mode in ('area', 'center'):
                out[..., 3] = np.where(out[..., 3] >= 128, 255, 0)
                out[out[..., 3] == 0] = 0
            return Image.fromarray(out)
    out = np.zeros((h, w, 4), np.uint8)
    out[..., 3] = area_alpha(a[..., 3], size, offset=(dx, dy))
    xgroups = list(_sample_groups(W, w, dx))
    for ys, yt, yd in _sample_groups(H, h, dy):
        for xs, xt, xd in xgroups:
            iy, ix = np.nonzero(out[ys[:, None], xs, 3])
            batch = max(1, 65536 // (yt.shape[1] * xt.shape[1]))
            for start in range(0, len(iy), batch):
                j, k = iy[start:start+batch], ix[start:start+batch]
                y, x = ys[j], xs[k]
                patch = a[yt[j, :, None], xt[k, None, :]].reshape(len(j), -1, 4)
                dist = (yd[j, :, None] + xd[k, None, :]).reshape(len(j), -1)
                selected = _sample_colors(patch, dist)
                out[y, x, :3] = selected[:, :3]
                # Thin details can intersect a cell outside its sampled core.
                for i in np.flatnonzero(selected[:, 3] == 0):
                    v, u = int(y[i]), int(x[i])
                    v0 = max(0, math.floor(v * H / h + dy))
                    v1 = min(H, max(v0 + 1, math.ceil((v + 1) * H / h + dy)))
                    u0 = max(0, math.floor(u * W / w + dx))
                    u1 = min(W, max(u0 + 1, math.ceil((u + 1) * W / w + dx)))
                    window = a[v0:v1, u0:u1].reshape(-1, 4)
                    out[v, u, :3] = window[window[:, 3].argmax(), :3]
    if alpha_mode == 'area':
        keep = out[..., 3] >= 128
        out[keep, 3] = 255
        out[~keep] = 0
    elif alpha_mode == 'center':
        cx = np.clip(np.floor((np.arange(w) + .5) * W / w + dx).astype(int), 0, W - 1)
        cy = np.clip(np.floor((np.arange(h) + .5) * H / h + dy).astype(int), 0, H - 1)
        pick = a[cy[:, None], cx]
        keep = pick[..., 3] >= 128
        was = out[..., 3] >= 128
        out[keep & ~was, :3] = pick[keep & ~was, :3]
        out[keep, 3] = 255
        out[~keep] = 0
    return Image.fromarray(out)

def render(image, candidate):
    size=tuple(map(int,candidate['size']))
    valid(image,size)
    return sampled_cut(rgba(image),size)

def inspect(image,target=None):
    if target is not None:target=tuple(target)
    valid(image,target)
    a=rgba(image); W,H=image.size
    if target==(W,H):
        c=fallback(image,target)
        return {'state':'native','chosen':c,'candidates':[], 'image':image.convert('RGBA').copy(), 'reason':'Alvo informado coincide com o PNG. Nenhuma célula modificada.'}
    if target is None:
        from weft.grid_recover import exact_grid
        exact = exact_grid([image], (4,1024), 1024)
        if exact:
            step = exact['pitch_px'][0]
            c = dict(fallback(image, exact['size'], 1.), axis_lift=[1.,1.],
                     boundary_support=exact['coverage'])
            return dict(state='exact', chosen=c, candidates=[c],
                        image=Image.fromarray(a[::step,::step].copy()),
                        reason='Ampliação inteira confirmada por todas as transições RGBA.')
    def edge_profile(direction):
        # Split along the perpendicular axis, keeping every transition.
        strips = np.array_split(a, max(1, (W*H+799999)//800000), axis=1-direction)
        return sum(profile(signal(strip),direction) for strip in strips)
    xx=axis(edge_profile(1),target[0] if target else None); yy=axis(edge_profile(0),target[1] if target else None)
    options=sorted((grid(x,y) for x,y in product(xx[:7],yy[:7])),key=lambda c:(-c['score'],c['size'][0]*c['size'][1]))
    candidates=options[:3]
    best=options[0] if options else None
    if target:
        xp=next((x for x in xx if x['n']==target[0]),None); yp=next((y for y in yy if y['n']==target[1]),None)
        targeted=grid(xp,yp) if xp and yp else fallback(image,target)
        exact=exact_native(a,targeted)
        if exact is not None and best and min(best['boundary_support'])>=.15:
            return {'state':'exact','chosen':targeted,'candidates':candidates,'image':exact,'reason':'RGBA reexpandido idêntico, usando o tamanho informado.'}
        support=(best is not None and targeted['score'] is not None and targeted['score']>=max(.33,best['score']-.145)
                 and min(targeted['boundary_support'])>=.17 and max(targeted['phase'][j]/targeted['pitch'][j] for j in range(2))<=.32)
        return {'state':'supported' if support else 'convert','chosen':targeted,'candidates':candidates,'image':render(image,targeted),
                'reason':'Alvo informado tem apoio dos dois eixos; reconstrução aproximada.' if support else 'Grade ambígua ou incompatível. Conversão no alvo informado; não é recuperação.'}
    # Autopilot is conservative: no destructive guess on native art or ambiguous grids.
    if best and best['score']>=.57 and min(best['boundary_support'])>=.17:
        # If two integer solutions reproduce the raster exactly and one is
        # a strict subdivision of the other, prefer the coarsest observed grid.
        proven=[]
        for v in options[:16]:
            if v['score']<best['score']-.10 or min(v['boundary_support'])<.15:continue
            image_exact=exact_native(a,v)
            if image_exact is not None:proven.append((v,image_exact))
        roots=[(v,o) for v,o in proven if not any(v['size']!=u['size'] and all(n%m==0 for n,m in zip(v['size'],u['size'])) for u,_ in proven)]
        if len(roots)==1:
            v,output=roots[0]
            return {'state':'exact','chosen':v,'candidates':[v]+[c for c in candidates if c['size']!=v['size']][:2],
                    'image':output,'reason':'RGBA reexpandido idêntico; subdivisões exatas do mesmo padrão foram descartadas.'}
        superior=[v for v in options[1:] if v['score']>=best['score']-.045]
        if not superior and not roots:
            if min(best['pitch'])>=3 and all(p/s<=.10 for p,s in zip(best['phase'],best['pitch'])):
                return {'state':'supported','chosen':best,'candidates':candidates,'image':render(image,best),'reason':'Tamanho apoiado pelos dois eixos; recuperação aproximada e revisável.'}
    return {'state':'needs_review','chosen':None,'candidates':candidates,'image':None,'reason':'Sem prova suficiente para escolher. Confira as hipóteses ou informe o tamanho.'}

def protect_points(source, result, points):
    """Explicit observed color anchors, not generative repair. Alpha is unchanged."""
    a=rgba(source); b=rgba(result)
    H,W=a.shape[:2]; h,w=b.shape[:2]
    edited={}
    for q in points:
        if len(q)!=2 or any(type(v)!=int for v in q):
            raise ValueError('Cada ponto protegido deve ser X,Y em pixels inteiros da imagem de entrada.')
        x,y=q
        if not (0<=x<W and 0<=y<H) or int(a[y,x,3])<128:
            raise ValueError(f'Ponto {q} fora da área visível da entrada.')
        u=min(w-1,int((x+.5)*w/W));v=min(h-1,int((y+.5)*h/H))
        if b[v,u,3]==0:
            raise ValueError(f'O ponto {q} caiu em uma célula transparente. Revise o fundo ou o tamanho.')
        c=tuple(map(int,a[y,x,:3]))
        if (u,v) in edited and edited[u,v]!=c:
            raise ValueError(f'Dois detalhes competem pela célula {u},{v}. Aumente o tamanho ou escolha um deles.')
        edited[u,v]=c
        b[v,u,:3]=c
    return Image.fromarray(b),[{'cell':list(uv),'rgb':list(rgb)} for uv,rgb in edited.items()]


def baseline(image,target):
    """Current PixelLab core. Counterfactual with same user-supplied target."""
    from pathlib import Path
    import sys
    root=Path(__file__).resolve().parents[4]
    if not (root/'engine_majority.py').is_file():
        raise RuntimeError('Comparativo precisa rodar na pasta de pesquisa do PixelLab.')
    if str(root) not in sys.path:sys.path.insert(0,str(root))
    from engine_majority import convert
    w,h=target; W,H=image.size
    step=max(2,round(min(W/w,H/h)))
    norm=image.convert('RGBA').resize((w*step,h*step),Image.Resampling.NEAREST)
    c=convert(norm,{'period':float(step),'phase':[0.,0.]},bg='keep')
    assert c.pixels.shape[:2]==(h,w)
    return Image.fromarray(c.pixels)
