"""Shared palette and conservative temporal matching for a row of aligned sprites."""
from PIL import Image
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import convolve

from weft.color_space import oklab as _oklab

def lab(rgb):
    return _oklab(rgb, scale=100.0).astype(float)

def pick_palette(rgb):
 rgb = np.ascontiguousarray(rgb.reshape(-1,3), dtype=np.uint8)
 packed = (rgb[:,0].astype(np.uint32)<<16) | (rgb[:,1].astype(np.uint32)<<8) | rgb[:,2]
 keys, inv, freqs = np.unique(packed, return_inverse=True, return_counts=True)
 unique = np.column_stack((keys>>16, keys>>8, keys)).astype(np.uint8)
 ulab=lab(unique); observed=cKDTree(ulab); weight=freqs.astype(float)**.76
 metrics=[]
 if len(unique)<=64: return unique,metrics
 # Bound MEDIANCUT training like palette.indexed_rgb to avoid 2.5M-pixel Python tuple lists.
 if len(unique) > 131072:
  mass = np.cumsum(freqs.astype(float) ** .75)
  centers = (np.arange(131072) + .5) * (mass[-1] / 131072)
  subset = np.unique(np.searchsorted(mass, centers))
  train = unique[subset]
 else:
  train = unique
 img=Image.fromarray(train[None, :, :])
 vals = ulab[inv]
 chosen=None
 for n in (64,96,128,160,192,224,256):
  qim=img.quantize(colors=n,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE)
  p=np.array(qim.getpalette(),dtype=np.uint8).reshape(-1,3)[:n]
  p=np.unique(p[:int(np.max(np.asarray(qim)))+1],axis=0)
  # Colors come from the sprites, not artificial centroids.
  cent=lab(p)
  for _ in range(9):
   labels=cKDTree(cent).query(ulab)[1]
   mass=np.bincount(labels,weights=weight,minlength=len(cent))
   for j in range(3):
    sums=np.bincount(labels,weights=weight*ulab[:,j],minlength=len(cent))
    cent[:,j]=np.divide(sums,mass,out=cent[:,j].copy(),where=mass>0)
  p=np.unique(unique[observed.query(cent)[1]],axis=0)
  d=cKDTree(lab(p)).query(vals)[0]
  m=np.percentile(d,[95,99])
  metrics.append([len(p),*[round(float(v),2) for v in m]])
  chosen=p
  if m[0]<=1.9 and m[1]<=3.1:break
 else:
  # Increase fidelity rather than forcing an indexed 256-color limit on RGBA.
  cents=lab(chosen)
  for target in (320,384,512,640):
   dist=cKDTree(cents).query(ulab)[0]
   rank=np.argsort(dist*np.log1p(freqs)**.32)[::-1]
   additions=[]
   blocked=np.zeros(len(ulab),bool)
   for k in rank:
    if blocked[k]:continue
    additions.append(ulab[k]);blocked[observed.query_ball_point(ulab[k],2.)]=True
    if len(additions)>=target-len(cents):break
   cents=np.concatenate([cents,additions])
   for _ in range(7):
    lbl=cKDTree(cents).query(ulab)[1];mass=np.bincount(lbl,weights=weight,minlength=len(cents))
    cents=np.column_stack([np.divide(np.bincount(lbl,weights=weight*ulab[:,j],minlength=len(cents)),mass,out=cents[:,j].copy(),where=mass>0) for j in range(3)])
   chosen=np.unique(unique[observed.query(cents)[1]],axis=0)
   d=cKDTree(lab(chosen)).query(vals)[0];m=np.percentile(d,[95,99])
   metrics.append([len(chosen),*[round(float(v),2) for v in m]])
   if m[0]<=1.9 and m[1]<=3.1:break
 return chosen, metrics
def run(a,protected=None):
 n,h,w,_=a.shape
 opaque=a[...,3]==255
 if not opaque.any():
  return a.copy(),np.empty((0,3),dtype=np.uint8),dict(palette_test=[],used_colors=0,stabilized_spatial=0)
 colors,metrics=pick_palette(a[opaque,:3])
 c=lab(colors); ct=cKDTree(c)
 pixels=lab(a[...,:3])
 idx=ct.query(pixels)[1]
 b=a.copy();b[opaque,:3]=colors[idx[opaque]]
 secure=np.all(opaque,axis=0)
 if protected is not None:secure&=~protected
 # Large temporal jumps are motion/lighting candidates, not palette drift.
 dmax=np.zeros((h,w))
 for i in range(n):
  for j in range(i):
   dmax=np.maximum(dmax,np.linalg.norm(pixels[i]-pixels[j],axis=-1))
 volatile=np.any(~opaque,axis=0)|(dmax>10)
 neighborhood=convolve(volatile.astype(np.uint8),np.ones((3,3),np.uint8),mode='constant')
 # Joint assignment only if every original sample is near one common swatch.
 stable=secure&(dmax<=5.2)&(neighborhood<=2)&(np.ptp(idx,axis=0)>0)
 flat=np.flatnonzero(stable)
 if not len(flat):
  return b,colors,dict(palette_test=metrics,used_colors=int(len(np.unique(b[opaque,:3],axis=0))),stabilized_spatial=0)
 final=b.copy(); accepted=0
 for pos in np.array_split(flat,max(1,(len(flat)+2047)//2048)):
  vals=pixels.reshape(n,-1,3)[:,pos,:]
  mu=np.median(vals,axis=0)
  choices=ct.query(mu,k=min(8,len(c)))[1].reshape(len(pos),-1)
  cand=c[choices]
  err=np.linalg.norm(vals[:,:,None]-cand[None],axis=-1)
  score=err.mean(0)+.45*err.max(0)
  pick=score.argmin(1)
  col=choices[np.arange(len(pick)),pick]
  good=err.max(0)[np.arange(len(pick)),pick]<=3.65
  final.reshape(n,-1,4)[:,pos[good],:3]=colors[col[good]][None,:,:]
  accepted+=int(good.sum())
 assert np.array_equal(final[...,3],a[...,3])
 assert np.array_equal(final[:,volatile],b[:,volatile])
 usedcols=np.unique(final[opaque,:3],axis=0);assert len(usedcols)<=len(colors)
 return final,colors,dict(palette_test=metrics,used_colors=len(usedcols),stabilized_spatial=accepted)
