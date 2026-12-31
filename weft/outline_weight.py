"""Normalize doubled dark rims on shaded objects with repeated parallel ink."""
import numpy as np
from PIL import Image
from weft.color_space import luma709


def _shift_edge(arr, k):
    """Edge-clamped shift along axis 0 reading (y + k) without wraparound."""
    h = arr.shape[0]
    idx = np.clip(np.arange(h) + k, 0, h - 1)
    return arr[idx]


def _normalize_diagonals(base, result, changed, priority):
    """Optional conservative pass normalizing 2px-thick diagonal dark rims."""
    h, w = base.shape[:2]
    if min(h, w) < 10:
        return 0
    rgb = base[..., :3].astype(np.int16)
    lum = luma709(rgb)
    op = base[..., 3] == 255
    count = 0
    for dy, dx in ((1, 1), (1, -1)):
        # Look for double dark pixels along the normal (-dx, dy) flanking a lighter background.
        ny, nx = -dx, dy
        ys = np.arange(3, h - 3)
        xs = np.arange(3, w - 3)
        gy, gx = np.meshgrid(ys, xs, indexing='ij')
        c = rgb[gy, gx]
        l0 = lum[gy, gx]
        l1 = lum[gy + ny, gx + nx]
        c1 = rgb[gy + ny, gx + nx]
        both_ink = (
            op[gy, gx] & op[gy + ny, gx + nx]
            & op[gy - ny, gx - nx] & op[gy + 2 * ny, gx + 2 * nx]
            & (l0 < 68.0) & (l1 < 68.0)
            & (np.max(np.abs(c - c1), axis=-1) <= 14)
        )
        # Parallel double-rim continuation along diagonal tangent (dy, dx) for >= 3 consecutive steps.
        bg_pos = lum[gy + 2 * ny, gx + 2 * nx]
        bg_neg = lum[gy - ny, gx - nx]
        lit_side = (bg_pos - l1 >= 22.0) & (bg_neg - l0 >= 22.0)
        # Keep the darker/inner pixel; replace outer only if background is flat behind it.
        bg_flat_pos = (
            op[gy + 3 * ny, gx + 3 * nx]
            & (np.max(np.abs(rgb[gy + 2 * ny, gx + 2 * nx] - rgb[gy + 3 * ny, gx + 3 * nx]), axis=-1) <= 10)
        )
        cand = both_ink & lit_side & bg_flat_pos & (priority[gy + ny, gx + nx] < 100) & (~changed[gy, gx])
        # Pad cand for clean tangent run check.
        pad = np.pad(cand, ((1, 1), (1, 1)), mode='constant', constant_values=False)
        run = cand & pad[1 - dy:1 - dy + cand.shape[0], 1 - dx:1 - dx + cand.shape[1]] & pad[1 + dy:1 + dy + cand.shape[0], 1 + dx:1 + dx + cand.shape[1]]
        if not run.any():
            continue
        # Only thin where opposite interior isn't a tiny 1-2px feature (require lit interior >= 2px).
        ry, rx = np.nonzero(run)
        vy, vx = gy[ry, rx], gx[ry, rx]
        # Replace outer pixel (vy+ny, vx+nx) with flat background (vy+2*ny, vx+2*nx).
        result[vy + ny, vx + nx] = base[vy + 2 * ny, vx + 2 * nx]
        changed[vy + ny, vx + nx] = True
        count += len(vy)
    return count


def normalize_rims(frame, priority, *, include_diagonals=False):
    base=np.asarray(frame)
    result=base.copy()
    changed=np.zeros(base.shape[:2],bool)
    for transpose in (False,True):
        a=base.swapaxes(0,1) if transpose else base
        dst=result.swapaxes(0,1) if transpose else result
        marked=changed.T if transpose else changed
        protected=priority.T if transpose else priority
        if min(a.shape[:2])<12:
            continue
        rgb=a[...,:3].astype(np.int16)
        lum=luma709(rgb)
        at=_shift_edge
        # Two similar ink rows flanked by lighter material.
        pair=(lum<68)&(np.max(abs(rgb-at(rgb,1)),2)<=12)
        pair &= (at(lum,-1)-lum>=20)&(at(lum,2)-at(lum,1)>=20)
        for k in (-2,-1,0,1,2,3):
            pair &= at(a[...,3],k)==255
        pair[:3]=pair[-3:]=False
        # Require a second parallel ink band on the lit side. Keep the
        # inner line, extending the quieter background by one pixel.
        for sign in (-1,1):
            outer=1 if sign==1 else 0
            bg=outer+sign
            inner=1-outer
            quiet=np.max(abs(at(rgb,bg)-at(rgb,bg+sign)),2)<=10
            lit=at(lum,inner-sign)-at(lum,bg)>=10
            parallel=np.zeros_like(pair)
            for gap in range(4,11):
                parallel |= at(pair,-sign*gap)&(abs(at(lum,-sign*gap)-lum)<12)
            eligible=pair&quiet&lit
            eligible[:11 if sign==1 else 3]=False
            eligible[-11 if sign==-1 else -3:]=False
            eligible &= (at(protected,outer)<100)&~at(marked,inner)
            for y in np.flatnonzero((eligible&parallel).sum(1)>=6):
                for left,right in np.flatnonzero(np.diff(np.r_[0,eligible[y],0])).reshape(-1,2):
                    if right-left<6 or left<2 or right>a.shape[1]-2:
                        continue
                    if parallel[y,left:right].sum()<max(6,(right-left)*.5):
                        continue
                    if np.ptp(lum[y+bg,left:right])>15:
                        continue
                    # No open ends or junctions through the replacement row.
                    if not all(abs(lum[y+inner,x]-lum[y+inner,max(left,min(right-1,x))])<=14
                               for x in (left-1,right)):
                        continue
                    dst[y+outer,left:right]=a[y+bg,left:right]
                    marked[y+outer,left:right]=True
    diag_changed = _normalize_diagonals(base, result, changed, priority) if include_diagonals else 0
    info = dict(changed=int(changed.sum()), examples_xy=np.argwhere(changed)[:40,::-1].tolist())
    if include_diagonals:
        info['diagonal_changed'] = int(diag_changed)
    return Image.fromarray(result), info
