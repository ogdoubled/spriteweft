"""Independent native lattice analysis. A sheet is only an envelope, not a lattice."""
from __future__ import annotations
import numpy as np
from weft.grid_recover import bands, axis_score
from weft.grid_solver import solve_grid

def locked(frame, size):
    w,h=map(int,size)
    if w>frame.width or h>frame.height:
        raise ValueError("Locked native size exceeds the raw crop.")
    vals=[axis_score(bands(frame,axis),n) for axis,n in zip((1,0),(w,h))]
    pitch=[frame.width/w,frame.height/h]
    exact=False
    if frame.width%w==0 and frame.height%h==0:
        a=np.asarray(frame.convert("RGBA"));sy,sx=frame.height//h,frame.width//w
        exact=bool(np.all(a.reshape(h,sy,w,sx,4)==a[::sy,::sx][:,None,:,None]))
    reliable=[bool(exact or (s>=.27 and cov>=.15)) for s,_,cov in vals]
    phase=[0. if exact or not ok else float(v[1]) for v,ok in zip(vals,reliable)]
    return dict(size=[w,h],pitch_px=pitch,offset_px=phase,axis_signal=[float(v[0]) for v in vals],
                coverage=[float(v[2]) for v in vals],phase_reliable=reliable,exact=exact,
                exact_lossless=exact,score=float((vals[0][0]*vals[1][0])**.5))

def solve_frames(frames, layout, sheet_size, *, bounds=(4,1024), size=None):
    rows=[]; c,r=layout; W,H=sheet_size
    for i,frame in enumerate(frames):
        x,y=i%c,i//c
        box=[round(x*W/c),round(y*H/r),round((x+1)*W/c),round((y+1)*H/r)]
        if size:
            chosen=locked(frame,size)
            status="supported" if all(chosen["phase_reliable"]) else "ambiguous"
            result=dict(status=status,confidence="specified_phase" if status=="supported" else "ambiguous",chosen=chosen,candidates=[chosen],tested=1,score_margin=None)
        else:
            try:
                result=solve_grid([frame],bounds,extended_exact=bounds[1]>512,adaptive=True,max_height=bounds[1],allow_rectangular=True,check_harmonics=True)
            except ValueError as exc:
                result=dict(status="ambiguous",confidence="ambiguous",chosen=dict(size=list(size or (1,1)),offset_px=[0,0]),candidates=[],tested=0,error=str(exc))
        row=dict(result["chosen"])
        row.update(frame=i+1,source_box=box,raw_size=list(frame.size),status=result["status"],
                   confidence=result.get("confidence","ambiguous"),score_margin=result.get("score_margin"),tested=result.get("tested",0),
                   candidates=result.get("candidates",[])[:5],shear_audit=result.get("shear_audit",{}))
        rows.append(row)
    slot=[max(z["size"][k] for z in rows) for k in (0,1)]
    unresolved=[z["frame"] for z in rows if z["status"]!="supported"]
    mixed=any(z["size"]!=slot for z in rows)
    return dict(status="ambiguous" if unresolved else "supported",method="strict-per-frame",confidence="ambiguous" if unresolved else "per_frame_supported",
                per_frame=rows,unresolved_frames=unresolved,chosen=dict(size=slot),mixed_sizes=mixed,
                tested=sum(z["tested"] for z in rows),score_margin=None,candidates=[],shear_audit={},
                source_layout=list(layout),storage_slot_only=mixed,locked_native_size=list(size) if size else None)
