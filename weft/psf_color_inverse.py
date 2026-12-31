"""Experimental, physically motivated PSF color inversion, not production PSF Core."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu

def operator(length,n,phase,sigma):
    pitch=length/n; pad=int(np.ceil(4*sigma+abs(phase)+2))
    x=np.arange(-pad,length+pad); idx=np.clip(np.floor((x+.5)/pitch).astype(int),0,n-1)
    A=np.eye(n)[idx]
    if sigma>.03: A=gaussian_filter1d(A,sigma,axis=0,mode='nearest')
    v=np.arange(length)+pad-phase; lo=np.floor(v).astype(int); frac=v-lo
    return csr_matrix(A[lo]*(1-frac[:,None])+A[lo+1]*frac[:,None])

def project(v,Ay,Ax):
    return np.stack([Ax.dot(Ay.dot(v[...,ch]).T).T for ch in range(3)],axis=2)

def fit_one(raw, w,h, phase, sx,sy):
    H,W=raw.shape[:2]
    Ay=operator(H,h,phase[1],sy); Ax=operator(W,w,phase[0],sx)
    ly=splu((Ay.T@Ay).tocsc()); lx=splu((Ax.T@Ax).tocsc())
    v=np.stack([lx.solve(Ax.T.dot(ly.solve(Ay.T.dot(raw[...,ch])).T)).T for ch in range(3)],axis=2)
    # Separable least squares via sparse normal equations.
    return v,Ay,Ax

def fit_inverse(raw,w,h,phase):
    pitch=min(raw.shape[1]/w,raw.shape[0]/h)
    sigmas=np.array([0.,.065,.10,.14,.18,.22,.26,.30])*pitch
    candidates=[]
    for s in sigmas:
        v,Ay,Ax=fit_one(raw,w,h,phase,s,s)
        err=float(np.sqrt(np.mean((project(v,Ay,Ax)-raw)**2)))
        candidates.append((err,s))
    _, best=min(candidates)
    for s in np.linspace(max(0,best-.04*pitch),min(.32*pitch,best+.04*pitch),9):
        v,Ay,Ax=fit_one(raw,w,h,phase,s,s)
        err=float(np.sqrt(np.mean((project(v,Ay,Ax)-raw)**2)))
        candidates.append((err,s))
    err,s=min(candidates)
    v,Ay,Ax=fit_one(raw,w,h,phase,s,s)
    return v,Ay,Ax,float(s),float(err)

def refine(raw, base, phase):
    # strict model confidence; no alpha or grid modification. This module is experimental.
    h,w=base.shape[:2]; raw=raw.astype(float); base=base.astype(float)
    v,Ay,Ax,sigma,rmse=fit_inverse(raw,w,h,phase)
    pred0=project(base,Ay,Ax); e0=float(np.sqrt(np.mean((pred0-raw)**2)))
    contrast=float(np.percentile(raw,95)-np.percentile(raw,5))
    rep={'sigma':sigma,'fit_rmse':rmse,'base_rmse':e0,'contrast':contrast,'accepted':False,'changed':0}
    # Absolute confidence + improvement. Model cannot be forced onto painterly, non-uniform or noise-heavy RAW.
    if sigma<.5 or contrast<16 or rmse>max(.8,.018*contrast) or e0-rmse<.25 or rmse>e0*.50:
        return base.astype(np.uint8),rep
    q=np.clip(np.rint(v),0,255)
    delta=np.max(abs(q-base),axis=2)
    # Keep nearly identical estimates unchanged; never take a large extrapolation.
    change=(delta>=3)&(delta<=30)
    out=np.where(change[...,None],q,base)
    e1=float(np.sqrt(np.mean((project(out,Ay,Ax)-raw)**2)))
    rep['refined_rmse']=e1
    if e1>=e0*.92: return base.astype(np.uint8),rep
    rep.update(accepted=True,changed=int(change.sum()))
    return out.astype(np.uint8),rep

def refine_frame(raw_frame, base_frame, phase, base_stats=None):
    """Opt-in color-only model refinement. Never modify grid or alpha."""
    from PIL import Image
    raw=np.asarray(raw_frame.convert('RGBA'))
    base=np.asarray(base_frame.convert('RGBA'))
    report={'mode':'experimental_psf_inverse','accepted':False,'changed':0}
    if base_stats and base_stats.get('status')=='exact_lossless':
        return base_frame,dict(report,status='exact_input')
    if np.any(raw[...,3]!=255) or np.any(base[...,3]!=255):
        return base_frame,dict(report,status='transparent_input_unsupported')
    H,W=raw.shape[:2]; h,w=base.shape[:2]
    if min(W/w,H/h)<3 or max(w,h)>512 or w*h>150000 or W*H>5000000:
        return base_frame,dict(report,status='outside_experimental_size_limits')
    try:
        result,stats=refine(raw[...,:3],base[...,:3],phase)
    except (RuntimeError,ValueError,np.linalg.LinAlgError):
        return base_frame,dict(report,status='model_fit_failed')
    report.update(stats,status='applied' if stats['accepted'] else 'model_abstained')
    if not stats['accepted']:
        return base_frame,report
    out=base.copy()
    out[...,:3]=result
    report['inferred_rgb']=True
    return Image.fromarray(out),report
