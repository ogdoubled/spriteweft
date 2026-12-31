"""Optional style pass: favor clean line ends and clear gaps over faithful noise."""
import numpy as np
from weft.shape_audit import FOUR, EIGHT
from weft.micro_audit import intact

def strict_outline(out, terrain, cover, reviewed):
    result=out.copy()
    fg=(terrain==0)&(out[:,:,3]>=224)
    h,w=fg.shape
    rgb=out[:,:,:3].astype(float)
    value=rgb.mean(axis=2)
    chroma=np.ptp(rgb,axis=2)
    proposal={}
    seen={(y,x) for x,y in reviewed}
    for y0,x0 in zip(*np.where(fg & (value<78)&(chroma<=46))):
        y,x=int(y0),int(x0)
        if not (4<=y<h-4 and 4<=x<w-4):continue
        near=[(y+dy,x+dx) for dy,dx in EIGHT if fg[y+dy,x+dx]]
        outside=[(y+dy,x+dx) for dy,dx in FOUR if terrain[y+dy,x+dx]>0]
        if not near or not outside or not intact(near):continue
        q=(y,x)
        if q in seen:
            proposal[q]=(1,outside);continue
        if value[q]>40 or chroma[q]>24:continue
        for dy,dx in FOUR:
            sy,sx=dx,-dy
            def p(n,t=0):return (y+n*dy+t*sy,x+n*dx+t*sx)
            s=terrain[p(1)]
            if s not in (1,2) or not fg[p(-1)]:continue
            if any(terrain[p(1,t)]!=s for t in (-1,0,1)):continue
            # Flat two-to-three-pixel-wide fingers can have a one-pixel ink
            # tail below the end of the fill. Lose the tail, never the digit.
            if (len(near)<=4 and all(terrain[p(0,t)]==s for t in (-1,1))
                and sum(fg[p(-1,t)] for t in (-2,-1,1,2))>=2
                and sum(fg[p(-2,t)] and chroma[p(-2,t)]>=14 for t in (-2,-1,1,2))>=1
                and value[p(-1)]<46 and cover[q]>.35):
                proposal[q]=(0,[p(1)]);break
            # Free one more pixel of negative space at the mouth of a
            # one-cell notch: no full fill runs between two adjacent shapes.
            for side in (-1,1):
                if (terrain[p(0,side)]==s and fg[p(0,2*side)]
                    and fg[p(0,-side)] and cover[p(0,-side)]>=.70
                    and terrain[p(1,2*side)]==s
                    and value[p(0,-side)]<40 and value[p(-1,side)]>=value[q]+10
                    and value[p(-1)]>=value[q]+13):
                    proposal[q]=(0,[p(1)]);break
            if q in proposal:break
    changed=set(); special=set()
    final=fg.copy()
    for q,(kind,samples) in sorted(proposal.items(),key=lambda z:(z[1][0],cover[z[0]])):
        y,x=q
        if kind==0 and any((y+a,x+b) in special for a,b in EIGHT):continue
        if kind==1 and any((y+a,x+b) in special for a,b in EIGHT):continue
        near=[(y+a,x+b) for a,b in EIGHT if final[y+a,x+b]]
        if not near or not intact(near):continue
        src=min(samples,key=lambda p:(terrain[p]==3,np.ptp(rgb[p])))
        result[q]=out[src]
        changed.add(q);final[q]=False
        if kind==0:special.add(q)
    return result,{'strict_outline_xy':[[x,y] for y,x in sorted(changed)],
                   'strict_line_end_xy':[[x,y] for y,x in sorted(special)]}
