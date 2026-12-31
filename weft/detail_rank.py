"""Rank short-listed grids by locally recovered structure, not phase alone."""
from PIL import Image, ImageFilter
import numpy as np
from weft.grid_recover import extract

def features(im):
    a=np.array(im.convert('RGBA'),dtype=np.float32)
    a[:,:,:3]*=a[:,:,3,None]/255
    return a

def pos(shape,pitch):
    H,W=shape
    step=max(1,min(3,int(pitch/3)))
    y,x=np.mgrid[5:H-5:step,5:W-5:step]
    return y.ravel(),x.ravel()

def prepare(im,pitch):
    ref=features(im.filter(ImageFilter.GaussianBlur(max(.35,pitch*.115))))
    H,W=ref.shape[:2]
    y,x=pos((H,W),pitch)
    r=max(2,round(pitch*.63))
    ok=(x>=r)&(y>=r)&(x<W-r)&(y<H-r)
    y,x=y[ok],x[ok]
    raw_sum=np.zeros(len(x),np.float32)
    checks=[]
    # Two-sided local contrast distinguishes a small line, hole, or glint
    # from a one-sided silhouette edge. Evaluate both signs and color.
    for dy,dx in ((0,r),(r,0),(r,r),(r,-r)):
        c=ref[y,x]
        l=ref[y-dy,x-dx]
        q=ref[y+dy,x+dx]
        dl=c-l; dr=c-q
        strong=(np.max(abs(dl),axis=1)>12)&(np.max(abs(dr),axis=1)>12)
        both=strong & (np.sum(dl*dr,axis=1)>0)
        band=(dl+dr)*.5
        w=np.clip(np.max(abs(band),axis=1)-8,0,55)*both
        checks.append((dy,dx,band,w))
        raw_sum+=w
    points=raw_sum>0
    y,x=y[points],x[points]
    return (H,W,y,x,[(dy,dx,band[points],w[points]) for dy,dx,band,w in checks],
            max(.35,pitch*.115))

def score(im,candidate,prepared):
    H,W,y,x,checks,sigma=prepared
    if len(x)<24:return None
    w,h=candidate['size']; sx,sy=W/w,H/h
    dx,dy=candidate['offset_px']
    col=np.clip(np.floor((np.arange(W)+.5-dx)/sx).astype(int),0,w-1)
    row=np.clip(np.floor((np.arange(H)+.5-dy)/sy).astype(int),0,h-1)
    img=np.asarray(im.convert('RGBA'))[row[:,None],col]
    out=features(Image.fromarray(img).filter(ImageFilter.GaussianBlur(sigma)))
    error=0.;count=0.
    for j,i,band,weight in checks:
        g=out[y,x]-(out[y-j,x-i]+out[y+j,x+i])*.5
        # Robust relative error: losing a modest 1-cell dark notch counts
        # even next to a very bright highlight. Wrong contrast direction
        # is penalized; amplifying every contrast doesn't improve the score.
        norm=np.max(abs(band),axis=1)+14
        loss=np.minimum(1.7,np.max(abs(g-band),axis=1)/norm)
        error+=float(np.dot(loss,weight));count+=float(weight.sum())
    return round(1-error/max(1.,count),6)

def variants(decision,frames):
    selected=decision['candidates'][:6]
    options=[]
    for c in selected:
        options.append(c)
        if sum(abs(p) for p in c['offset_px'])>.20:
            options.append(dict(c,offset_px=[0.,0.]))
    return options

def rerank(frames,decision):
    choices=variants(decision,frames)
    pitch=float(np.median([c['pitch_px'] for c in choices]))
    indexes=sorted(set(np.linspace(0,len(frames)-1,min(3,len(frames)),dtype=int)))
    cached=[prepare(frames[i],pitch) for i in indexes]
    scored=[]
    for c in choices:
        vals=[score(extract(frames[i],c),c,comp) for i,comp in zip(indexes,cached)]
        valid=[x for x in vals if x is not None]
        if valid:scored.append(dict(c,details_score=round(float(np.mean(valid)),6)))
    # Keep the scoring experimental: a small detail-score margin cannot
    # turn an ambiguous axis fit into a guaranteed true grid.
    scored.sort(key=lambda c:(-c['details_score'],-c['score'],c['size'][0]))
    return scored
