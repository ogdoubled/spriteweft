"""Optional animation reconstruction. No per-character masks or fixed frame count."""
import numpy as np
from PIL import Image
from scipy.ndimage import convolve,gaussian_filter
from weft.grid_recover import bands,axis_score,exact_grid
from weft.temporal_palette import lab,run as shared_palette
from weft.palette_guard import source_consensus, protect_families
from weft.material_palette import stabilize_materials
from weft.rgb_temporal import stabilize_rgb

def pad_slots(frames):
    w=max(m.width for m in frames); h=max(m.height for m in frames)
    out=[]
    for im in frames:
        canvas=Image.new('RGBA',(w,h));canvas.paste(im,(0,0));out.append(canvas)
    return out

def frame_grid(frames,bounds=None,size=None):
    w,h=frames[0].size
    if size is None:
        exact = exact_grid(frames, bounds)
        if exact:
            phases = [dict(offset_px=[0., 0.], axis_signal=[1., 1.]) for _ in frames]
            return dict(status='supported', chosen=exact, score_margin=None,
                        candidates=[exact], per_frame=phases)
        sample=np.unique(np.linspace(0,len(frames)-1,min(len(frames),12),dtype=int))
        prof=[[bands(frames[i],ax) for i in sample] for ax in (1,0)]
        widths=[n for n in range(bounds[0],bounds[1]+1) if 4<=n<=512 and w/n>=1.8]
        heights=sorted({y for x in widths for y in range(round(x*h/w)-1,round(x*h/w)+2) if 4<=y<=512 and h/y>=1.8})
        if not widths or not heights:raise ValueError('Nenhuma grade candidata no intervalo.')
        scores=[{k:float(np.mean([axis_score(p,k)[0] for p in P])) for k in ks} for P,ks in zip(prof,(widths,heights))]
        cs=[]
        for x in widths:
            for y in (round(x*h/w)-1,round(x*h/w),round(x*h/w)+1):
                if y not in scores[1] or abs((w/x)/(h/y)-1)>.02:continue
                sx,sy=scores[0][x],scores[1][y]
                cs.append(dict(size=[x,y],score=(sx*sy)**.5,axis_signal=[sx,sy],pitch_px=[w/x,h/y]))
        if not cs:raise ValueError('Nenhuma grade quase quadrada no intervalo.')
        cs.sort(key=lambda z:-z['score']); chosen=cs[0]
        margin=chosen['score']-(cs[1]['score'] if len(cs)>1 else 0)
        mode='supported' if min(chosen['axis_signal'])>=.27 and margin>=.022 else 'ambiguous'
    else:
        x,y=size
        if min(x,y)<1 or max(x,y)>512 or x>w or y>h:raise ValueError('Tamanho nativo fora da entrada ou do limite de 512.')
        chosen=dict(size=[x,y],pitch_px=[w/x,h/y]);cs=[chosen];margin=None;mode='specified'
    phases=[]
    for im in frames:
        vals=[axis_score(bands(im,ax),n) for ax,n in zip((1,0),chosen['size'])]
        # Weak or sparse edge evidence must not shift a hand-specified grid.
        phase=[p if strength >= .27 and coverage >= .15 else 0.
               for strength,p,coverage in vals]
        # Keep equivalent phases in a common interval on BOTH axes to avoid one-cell jumps.
        for ax in (0, 1):
            pitch = chosen['pitch_px'][ax]
            if phase[ax] < -.185 * pitch:
                phase[ax] += pitch
        phases.append({'offset_px':[round(v,6) for v in phase],'axis_signal':[round(z[0],6) for z in vals]})
    return dict(status=mode,chosen=chosen,score_margin=margin,candidates=cs[:10],per_frame=phases)

def recover(im,base,size,offset):
 rgba=np.asarray(im)
 a=base.copy()
 w,h=size; H,W=rgba.shape[:2]
 sx,sy=W/w,H/h
 X=(np.arange(w)+.5)*sx+offset[0]
 Y=(np.arange(h)+.5)*sy+offset[1]
 shifts=(-.375,-.125,.125,.375)
 def taps(j,k):
  x=np.clip(np.floor(X+j*sx).astype(int),0,W-1)
  y=np.clip(np.floor(Y+k*sy).astype(int),0,H-1)
  return rgba[y[:,None],x]
 samples=np.stack([taps(j,k) for k in shifts for j in shifts]).reshape(4,4,h,w,4)
 strong=samples[...,3]>=200
 support=strong.sum((0,1))
 adj=(strong[:,1:]&strong[:,:-1]).sum((0,1))+(strong[1:]&strong[:-1]).sum((0,1))
 solid=a[:,:,3]>0
 neighbors=convolve(solid.astype('uint8'),np.ones((3,3),dtype='uint8'),mode='constant')
 orth=convolve(solid.astype('uint8'),np.array([[0,1,0],[1,0,1],[0,1,0]],'uint8'),mode='constant')
 candidates=(~solid)&(support>=6)&(adj>=5)&(orth>=1)&((neighbors>=2)|(support>=9))
 for y,x in zip(*np.where(candidates)):
  q=samples[:,:,y,x][strong[:,:,y,x],:3].astype(np.int32)
  # Keep an actual source tone, never the mean of border and background.
  med=q[np.abs(q[:,None]-q[None]).sum((1,2)).argmin()]
  a[y,x]=(*med,255)
 return a,candidates

def trace_tones(a):
 N,H,W=a.shape[:3]
 v=a[:,:,:,:3].astype(np.int16)
 lum=v@np.array([.2126,.7152,.0722])
 o=a[:,:,:,3]==255
 offsets=[(y,x) for y in [-1,0,1] for x in [-1,0,1] if (y,x)!=(0,0)]
 des=[]; ridge=[]
 for i in range(N):
  n=np.stack([np.roll(lum[i],(-dy,-dx),(0,1)) for dy,dx in offsets],-1)
  opaque=np.stack([np.roll(o[i],(-dy,-dx),(0,1)) for dy,dx in offsets],-1)
  rel=n-lum[i,:,:,None]
  bright=(opaque&(rel>=19))
  dark=(opaque&(rel<=-20))
  cand=o[i]&(lum[i]<153)&(bright.sum(-1)>=2)&(dark.sum(-1)<=3)
  cand[[0,-1]]=False;cand[:,[0,-1]]=False
  desc=np.clip(rel,-45,45)
  desc[~opaque]=-45
  des.append(desc);ridge.append(cand)
 des=np.array(des);ridge=np.array(ridge)
 yx=np.column_stack(np.where(ridge[0]))
 y,x=yx.T
 matches=[]
 for i in range(1,N):
  # Evaluate the same 5x5 neighborhood for all trace points in parallel.
  # Keep the original greedy tie order (cost, source index, row, column).
  parts=[]
  for dy in range(-2,3):
   for dx in range(-2,3):
    yy,xx=y+dy,x+dx
    ids=np.flatnonzero((yy>=0)&(xx>=0)&(yy<H)&(xx<W))
    ids=ids[ridge[i,yy[ids],xx[ids]]]
    delta=np.abs(v[0,y[ids],x[ids]]-v[i,yy[ids],xx[ids]])
    keep=delta.max(axis=1)<=21
    ids,delta=ids[keep],delta[keep]
    if not len(ids):continue
    sig=np.abs(des[0,y[ids],x[ids]]-des[i,yy[ids],xx[ids]]).mean(axis=1)
    keep=sig<=28
    cost=.65*delta.mean(axis=1)+.30*sig+1.05*np.hypot(dy,dx)
    ids=ids[keep]
    parts.append((cost[keep],ids,yy[ids],xx[ids]))
  if not parts:
   return a.copy(),[]
  costs,ids,rows,cols=map(np.concatenate,zip(*parts))
  q={}; occupied=set()
  for k in np.lexsort((cols,rows,ids,costs)):
   j=int(ids[k])
   if j in q:continue
   point=(int(rows[k]),int(cols[k]))
   if point not in occupied:
    q[j]=point;occupied.add(point)
  matches.append(q)
 b=a.copy();tracks=[]
 for j,(y,x) in enumerate(yx):
  if not all(j in m for m in matches):continue
  trace=[(int(y),int(x))]+[m[j] for m in matches]
  cols=np.array([v[i,y0,x0] for i,(y0,x0) in enumerate(trace)])
  if np.ptp(cols,axis=0).max()>16:continue
  chosen=cols[np.abs(cols[:,None]-cols[None]).sum((1,2)).argmin()]
  for i,(y0,x0) in enumerate(trace):b[i,y0,x0,:3]=chosen
  tracks.append(dict(points_yx=trace,tone=chosen.tolist()))
 assert np.array_equal(a[...,3],b[...,3])
 return b,tracks

def stable_regions(frames,protected=None):
 a=np.asarray(frames);v=lab(a[...,:3]);n,h,w=a.shape[:3]
 valid=a[...,3]==255
 stable=np.all(valid,axis=0)
 vmed=np.median(v,axis=0)
 delta=np.linalg.norm(v-vmed,axis=-1)
 local=np.max(delta,axis=0)
 near=np.median(delta,axis=0)
 delta_mask=np.any(valid!=valid[0],axis=0)
 geom=gaussian_filter(delta_mask.astype(float),1.55)
 # Remove hard motion detected across regions, but allow single changing texels.
 # Evaluate two signals: local structure and coherent palette shifts.
 coherent=np.linalg.norm(gaussian_filter(v-vmed[None],(0,1.55,1.55,0)),axis=-1).max(0)
 texture=gaussian_filter(np.minimum(local,20)*stable,1.55)/np.maximum(.24,gaussian_filter(stable.astype(float),1.55))
 shifts=stable&(geom<.13)&(coherent<6.2)&(texture<8.8)&(local<=13.4)&(near<=7.5)
 if protected is not None:shifts&=~protected
 # An actual pixel color becomes the reference; do not average edges.
 # Penalize far candidates, prefer a candidate already used by most frames.
 ids=delta.argmin(0);yy,xx=np.indices((h,w));canonical=a[ids,yy,xx]
 keepdiff=(np.linalg.norm(v-v[ids,yy,xx][None],axis=-1)<=10.5)
 # A frame with a larger local deviation can retain its color in this location.
 accepted=shifts[None]&keepdiff
 b=np.where(accepted[...,None],canonical[None],a)
 assert np.array_equal(b[...,3],a[...,3])
 return b,accepted

def tiny_outliers(a, protected=None):
    if len(a)<4:return a,0
    stable=np.all(a[...,3]==255,axis=0)
    rgb=a[...,:3]
    med=np.median(rgb,axis=0)
    votes=np.all(rgb==med[None],axis=-1).sum(0)
    neighbors=convolve((stable&(votes==len(a))).astype('uint8'),np.ones((3,3),'uint8'),mode='constant')
    alpha_drift=gaussian_filter(np.any(a[...,3]!=a[0,...,3],axis=0).astype(float),1)
    drift=np.linalg.norm(lab(rgb)-lab(med)[None],axis=-1).max(0)
    take=stable&(votes==len(a)-1)&(drift<=11)&(neighbors>=2)&(alpha_drift<.12)
    if protected is not None:take &= ~protected
    b=a.copy();b[...,0:3][:,take]=med[take][None]
    return b,int(take.sum())

def stabilize_animation(frames, *, with_traces=True, match_materials=True, legacy_indexed=True):
    a=np.stack([np.asarray(f.convert('RGBA')) for f in frames])
    if len(a)<2:raise ValueError('Paleta temporal precisa de pelo menos dois quadros.')
    if a.size//4>2_500_000:raise ValueError('Animação grande demais para a estabilização num só ciclo.')
    if not legacy_indexed:
        c, meta = stabilize_rgb(a, radius=2 if match_materials else 0)
        used = np.unique(c[c[...,3]==255,:3],axis=0)
        meta.update(used_colors=len(used), opaque_palette_colors=len(used), common_palette=used.tolist())
        return [Image.fromarray(f) for f in c],meta
    settled,quiet,motion=source_consensus(a)
    traced,tracks=trace_tones(settled) if with_traces else (settled,[])
    locks=np.zeros(a.shape[1:3],bool)
    for t in tracks:
        if len(set(t['points_yx']))>=2:
            for y,x in t['points_yx']:locks[y,x]=True
    b,pal,meta=shared_palette(traced,locks|motion)
    b,pal,repaired=protect_families(settled,b,pal)
    c,accepted=stable_regions(b,locks|motion|quiet)
    c,isolated=tiny_outliers(c,locks|motion|quiet)
    # If a trace crossed a static cell, honor the color consensus there. A single
    # swatch from the shared table is the output for that cell in every frame.
    c[:,quiet] = b[0,quiet]
    if match_materials:
        c, meta['material_palette'] = stabilize_materials(c)
    if not np.array_equal(a[...,3],c[...,3]):raise AssertionError('A estabilização de cor alterou geometria.')
    # RGBA alpha < 255 is kept as-is, including its color, when a caller opts out of binary alpha.
    used=int(len(np.unique(c[c[...,3]==255,:3],axis=0)))
    meta.update(mode='palette_v2', used_colors=used,contour_tracks=len(tracks),local_color_edits=int(np.any(b!=c,axis=-1).sum()),
                isolated_sites=isolated,common_palette=pal.tolist(),opaque_palette_colors=used,
                source_consensus_sites=int(quiet.sum()),palette_family_repairs=repaired,
                changed_pixel_colors=int(np.any(a!=c,axis=-1).sum()))
    return [Image.fromarray(f) for f in c],meta
