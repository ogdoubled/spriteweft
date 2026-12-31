"""Master-guided short contour reconstruction on the native pixel grid."""
import numpy as np
from weft.shape_audit import FOUR, EIGHT

def repair_contour(out, terrain, cover, center):
    """Try one/two-cell bumps only when flanked by a continuous inner edge."""
    from weft.micro_audit import intact
    result=out.copy()
    h,w=terrain.shape
    fg=(terrain==0)&(out[:,:,3]>=224)
    proposals={}
    review=set()
    specks={}
    for y,x in zip(*np.where(fg & (cover<=.76))):
        if not (4<=y<h-4 and 4<=x<w-4):continue
        y,x=int(y),int(x)
        p=out[y,x,:3].astype(float)
        neighbors=[(y+a,x+b) for a,b in EIGHT]
        if cover[y,x]<.18 and center[y,x]<=2 and not any(fg[q] for q in neighbors):
            mats={int(terrain[q]) for q in neighbors}
            # Keep stars/details with even modest support from the original.
            # Without a nearby sprite edge, an island may be deliberate decoration.
            window=cover[y-4:y+5,x-4:x+5]
            if len(mats)==1 and 0 not in mats and (window>=.75).sum()>=5:
                specks[(y,x)]=neighbors[0]
                continue
        # Gold/colored accents aren't interchangeable with silhouette outlines.
        if (p.mean()>77 or np.ptp(p)>46) and cover[y,x]>.18:continue
        for ny,nx in FOUR:
            dy,dx=nx,-ny
            def pt(t,n):return y+t*dy+n*ny,x+t*dx+n*nx
            target=pt(0,1)
            material=int(terrain[target])
            if not material or not fg[pt(0,-1)] or cover[pt(0,-1)]<.68:continue
            for lo,hi in ((0,0),(-1,0),(0,1)):
                row=[pt(t,0) for t in range(lo,hi+1)]
                if any(not fg[q] or cover[q]>.76 for q in row):continue
                if any(np.max(abs(out[q][:3].astype(float)-p))>24 for q in row):continue
                outside=[pt(t,1) for t in range(lo-1,hi+2)]
                if any(terrain[q]!=material for q in outside):continue
                backs=[pt(t,-1) for t in range(lo,hi+1)]
                if any(not fg[q] for q in backs):continue
                shoulders=[pt(lo-1,0),pt(hi+1,0)]
                flat=all(terrain[q]==material for q in shoulders)
                ramp=(sum(terrain[q]==material for q in shoulders)==1
                      and all(terrain[pt(t,1)]==material for t in (lo-2,hi+2))
                      and all(terrain[pt(t,0)]==material or not fg[pt(t+(1 if t>0 else -1),0)]
                              for t in (lo-1,hi+1)))
                if not (flat or ramp):continue
                # Require support beyond both shoulders, not just in one neighbor.
                if any(cover[pt(t,-1)]<.68 or fg[pt(t,1)] for t in (lo-2,hi+2)):continue
                best=max(float(cover[q]) for q in row)
                votes=max(int(center[q]) for q in row)
                # Broad source coverage is stronger evidence than regularity alone.
                # Pixels in a shadow seam can appear dark in the master too.
                limit=(.60 if material!=3 else .54) if flat else .37
                shoulder_cover=[float(cover[q]) for q in shoulders]
                # When the guide's edge straddles the same grid column for the
                # whole span, choose the same side of the grid across the span.
                # This catches a rasterizer flipping on near-ties (~50%).
                grid_tie=(flat and .37<=min(shoulder_cover)
                          and best<=.58 and abs(best-min(shoulder_cover))<=.15)
                if not grid_tie and (best>limit or (votes>6 and best>(.54 if flat else .33))):
                    review.update(row);continue
                remain=set(row)
                valid=True
                for q in row:
                    remains=[(q[0]+a,q[1]+b) for a,b in EIGHT
                             if fg[q[0]+a,q[1]+b] and (q[0]+a,q[1]+b) not in remain]
                    if len(remains)<2 or not intact(remains):valid=False;break
                if not valid:continue
                key=tuple(sorted(row))
                rank=(best,votes, len(row))
                if key not in proposals or rank<proposals[key][0]:
                    proposals[key]=(rank,[pt(t,1) for t in range(lo,hi+1)])
    changed=set()
    for row,(_,targets) in sorted(proposals.items(),key=lambda g:g[1][0]):
        if any(any((y+dy,x+dx) in changed for dy,dx in ((0,0),)+EIGHT) for y,x in row):continue
        if any(q in row for q in targets):continue
        for q in row:
            # A reversed scan can reverse the order of targets; use the closest same-lane sample.
            sample=min(targets,key=lambda a:abs(a[0]-q[0])+abs(a[1]-q[1]))
            result[q]=out[sample]
            changed.add(q)
    for q,src in specks.items():result[q]=out[src]
    return result,{'contour_speck_xy':[[x,y] for y,x in sorted(specks)],
                   'contour_fix_xy':[[x,y] for y,x in sorted(changed)],
                   'contour_review_xy':[[x,y] for y,x in sorted(review-changed)]}
