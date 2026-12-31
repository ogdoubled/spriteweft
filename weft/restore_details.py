"""Restore source-supported accents and pinched gaps on a fixed regular grid."""
from PIL import Image
import numpy as np
from weft.pixel_audit import exterior
from weft.shape_audit import surfaces, FOUR, EIGHT

def support_samples(im, shape, offset):
    a=np.asarray(im.convert('RGBA'))
    H,W=a.shape[:2];h,w=shape
    sx,sy=W/w,H/h
    dx,dy=offset
    X=(np.arange(w)+.5)*sx+dx
    Y=(np.arange(h)+.5)*sy+dy
    obs=[]
    for j in (0.,-.18,.18,-.29,.29):
        for i in (0.,-.18,.18,-.29,.29):
            x=np.clip(np.floor(X+i*sx).astype(int),0,W-1)
            y=np.clip(np.floor(Y+j*sy).astype(int),0,H-1)
            obs.append(a[y[:,None],x])
    return np.stack(obs)

def restore(im, guide, offset=(0.,0.), palette=None):
    a=np.asarray(im.convert('RGBA'))
    out=a.copy();h,w=a.shape[:2]
    rep={'restored_accent_xy':[],'restored_line_xy':[],'restored_gap_xy':[],
         'restored_bridge_xy':[],'restored_trace_xy':[],'status':'unsupported'}
    if min(h,w)<9 or min(guide.width/w,guide.height/h)<2.4:return Image.fromarray(out),rep
    bg,mode=exterior(a)
    if bg is None:return Image.fromarray(out),rep
    s=surfaces(a,bg,mode)
    obs=support_samples(guide,(h,w),offset)
    b=obs.astype(np.float32)
    b[:,:,:,:3]*=b[:,:,:,3,None]/255
    avg=np.median(b,axis=0)
    spread=np.max(abs(b-avg[None]),axis=-1)
    stable=np.sum(spread<=13,axis=0)>=21
    idx=np.argmin(spread,axis=0)
    Y,X=np.indices((h,w))
    hit=obs[idx,Y,X]
    v=a.astype(np.float32)
    v[:,:,:3]*=v[:,:,3,None]/255
    delta=np.max(abs(avg-v),axis=2)
    if mode=='transparent':
        ref_fg=avg[:,:,3]>220
        ref_bg=avg[:,:,3]<14
    else:
        base=np.median(v[bg,:3],axis=0)
        m=np.max(abs(avg[:,:,:3]-base),axis=2)
        ref_fg=m>31
        ref_bg=m<9
    fore=(s==0)&(a[:,:,3]>=240)
    if np.count_nonzero(fore&ref_fg)<.70*max(1,np.count_nonzero(fore|ref_fg)):
        rep['status']='alignment-not-supported';return Image.fromarray(out),rep
    rep['status']='aligned'
    proposals=[]
    allowed=set(map(tuple,palette)) if palette is not None else None
    for y0,x0 in zip(*np.where(stable & (delta>=22) & (ref_fg|ref_bg))):
        y,x=int(y0),int(x0); p=(y,x)
        if not (2<=y<h-2 and 2<=x<w-2):continue
        c=avg[p];rgb=hit[p]
        Ns=[(y+dy,x+dx) for dy,dx in FOUR]
        if ref_fg[p] and fore[p] and all(fore[q] and ref_fg[q] for q in Ns):
            # Candidate is an intact, contrasting line or accent in the master;
            # only intervene if the output has collapsed that local contrast.
            signed=[c-avg[q] for q in Ns]
            pairs=[(0,1),(2,3)]
            distinct=sum(np.max(abs(t))>=30 for t in signed)
            for i,j in pairs:
                L,R=signed[i],signed[j]
                q,r=Ns[i],Ns[j]
                mag=min(np.max(abs(L)),np.max(abs(R)))
                if mag<25 or float(L@R)<=0:continue
                # Flanking colors must look like the surrounding material.
                if np.max(abs(avg[q]-avg[r]))>37:continue
                if max(np.max(abs(v[q]-avg[q])),np.max(abs(v[r]-avg[r])))>23:continue
                if max(np.max(abs(v[p]-v[q])),np.max(abs(v[p]-v[r])))>max(19,mag*.62):continue
                ends=[Ns[k] for k in range(4) if k not in (i,j)]
                stripe=any(np.max(abs(avg[z]-c))<17 and np.max(abs(v[z]-c))<23 for z in ends)
                cross=distinct>=3 and mag>=33
                if not (stripe or cross):continue
                proposals.append((float(mag),p,rgb,'line' if stripe else 'accent'))
                break
        elif ref_bg[p] and fore[p]:
            # Reopen a 1-cell pinch only with source foreground on two
            # flanks and a continuous gap in a perpendicular direction.
            for d1,d2 in [(0,2),(2,0)]:
                q,r=Ns[d1:d1+2]; q2,r2=Ns[d2:d2+2]
                if not (ref_fg[q] and ref_fg[r] and fore[q] and fore[r]):continue
                if not (ref_bg[q2] and ref_bg[r2] and (delta[q2]<14 or delta[r2]<14)):continue
                if any(s[z]==3 for z in Ns):continue
                if mode=='transparent':rgb=np.zeros(4,np.uint8)
                proposals.append((float(delta[p]),p,rgb,'gap'));break
        elif ref_fg[p] and s[p] in (1,2):
            # Bridge a broken thin line only if both anchors agree with the
            # master and the perpendicular axis is definitely background.
            for d1,d2 in [(0,2),(2,0)]:
                q,r=Ns[d1:d1+2]; q2,r2=Ns[d2:d2+2]
                if not (ref_bg[q2] and ref_bg[r2] and s[q2] in (1,2) and s[r2] in (1,2)):continue
                if not (ref_fg[q] and ref_fg[r] and fore[q] and fore[r]):continue
                if max(np.max(abs(v[q]-c)),np.max(abs(v[r]-c)))>18:continue
                proposals.append((float(delta[p]),p,rgb,'bridge'));break
    # Do not automatically promote a disconnected minority tint to a pixel:
    # it can create visible sparks in an otherwise clean cluster. Prefer
    # continuity supported by actual source pixels and two existing anchors.
    from weft.restore_trace import trace_proposals
    proposals.extend(trace_proposals(guide,a,fore,offset))
    edited=set()
    for _,p,rgb,kind in sorted(proposals,key=lambda q:-q[0]):
        y,x=p
        if p in edited or any((y+dy,x+dx) in edited for dy,dx in EIGHT):continue
        if allowed is not None and rgb[3] and tuple(map(int,rgb[:3])) not in allowed:continue
        if np.array_equal(out[p],rgb):continue
        out[p]=rgb
        edited.add(p);rep[f'restored_{kind}_xy'].append([x,y])
    return Image.fromarray(out),rep
