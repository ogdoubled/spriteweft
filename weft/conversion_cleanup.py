"""Remove edge spill at native scale without a global alpha threshold."""
import numpy as np
from PIL import Image
from weft.shape_audit import FOUR, EIGHT, surfaces
from weft.pixel_audit import exterior

def edge_spill(im):
    raw=np.asarray(im.convert('RGBA'))
    out=raw.copy()
    bg,mode=exterior(raw)
    report={'rgba_fringe_xy':[],'matte_fringe_xy':[]}
    if bg is None:return Image.fromarray(out),report
    terrain=surfaces(raw,bg,mode)
    A=raw[:,:,3]
    rgb=raw[:,:,:3].astype(float)
    h,w=A.shape
    if mode=='transparent':
        points=np.where((A>0)&(A<=152))
        for y,x in zip(*points):
            if not (2<=y<h-2 and 2<=x<w-2):continue
            for dy,dx in EIGHT:
                ax,bx=(y-dy,x-dx),(y+dy,x+dx)
                if A[ax]<238 or A[bx]!=0 or A[y+2*dy,x+2*dx]!=0:continue
                if max(abs(rgb[y,x]-rgb[ax]))>24:continue
                sy,sx=dx,-dy
                # A thin antialias border may run along the edge, but a
                # translucent tip/effect not backed by opaque pixels is kept.
                if not any(A[y-dy+s*sy,x-dx+s*sx]>=238 for s in (-1,1)):continue
                if sum(A[y+uy,x+ux]>=238 for uy,ux in EIGHT)<2:continue
                out[y,x]=(0,0,0,0)
                report['rgba_fringe_xy'].append([int(x),int(y)])
                break
    else:
        Bglobal=np.median(rgb[bg],axis=0)
        # Saturated pigments can also leave a lightly tinted fringe.
        # No manipulation of the separate neutral shadow.
        toward=np.max(np.abs(rgb-Bglobal),axis=2)
        for y,x in zip(*np.where((toward>=4)&(toward<=31)&(terrain!=3))):
            if not (3<=y<h-3 and 3<=x<w-3):continue
            P=rgb[y,x]
            # Do not alter flat background far away from the actual outline.
            if not any(terrain[y-dy,x-dx]==0 and toward[y-dy,x-dx]>=32 for dy,dx in EIGHT):continue
            choices=[]
            for dy,dx in EIGHT:
                inn=(y-dy,x-dx); near=(y+dy,x+dx);far=(y+2*dy,x+2*dx);fur=(y+3*dy,x+3*dx)
                if terrain[inn]!=0 or toward[inn]<34:continue
                if terrain[near] not in (1,2) or terrain[far]!=terrain[near] or terrain[fur]!=terrain[near]:continue
                B=np.median([rgb[near],rgb[far],rgb[fur]],axis=0)
                if np.max(np.ptp([rgb[near],rgb[far],rgb[fur]],axis=0))>5:continue
                V=rgb[inn]-B
                k=float((P-B)@V/(V@V)) if (V@V)>0 else 0
                err=float(np.max(np.abs(P-(B+k*V))))
                if .07<=k<=.39 and err<=3.8:
                    choices.append((err,near))
            if choices:
                _,point=min(choices)
                out[y,x]=raw[point]
                report['matte_fringe_xy'].append([int(x),int(y)])
    return Image.fromarray(out),report

def convert_and_clean(frame, guide):
    from weft.pixel_audit import repair
    stripped,spill=edge_spill(frame)
    output,report=repair(stripped,guide,strict=True)
    report.update(spill)
    from weft.seam_cleanup import finish_seams
    output,seams=finish_seams(output)
    report.update(seams)
    return output,report
