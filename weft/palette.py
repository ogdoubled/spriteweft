"""Explicit palette preview; no training, no guessed palette, no alpha edits."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image

from weft.color_space import oklab
def snap(image,palette,threshold=.04,margin=.015):
    a=np.array(image.convert('RGBA'))
    out=a.copy()
    colors=np.asarray(palette,dtype=np.uint8)
    if colors.ndim!=2 or colors.shape[1]!=3 or len(colors)<2 or len(colors)>256:raise ValueError('2 a 256 cores RGB')
    if len(np.unique(colors,axis=0))!=len(colors):raise ValueError('Duplicate RGB')
    opaque=a[:,:,3]==255
    shades,ids=np.unique(a[opaque,:3],axis=0,return_inverse=True)
    vectors=oklab(colors)
    edits=[]; remap=shades.copy()
    for start in range(0, len(shades), 2048):
        chunk = shades[start:start+2048]
        scores = np.linalg.norm(oklab(chunk)[:, None] - vectors, axis=2)
        best = scores.argmin(axis=1)
        nearest, second = np.partition(scores, 1, axis=1)[:, :2].T
        gap = second - nearest
        take = (nearest > 1e-7) & (nearest <= threshold) & (gap >= margin)
        for i in np.flatnonzero(take):
            remap[start+i] = colors[best[i]]
            edits.append(dict(before=chunk[i].tolist(), after=colors[best[i]].tolist(),
                              distance=round(float(nearest[i]),6), margin=round(float(gap[i]),6)))
    out[opaque,:3]=remap[ids.ravel()]
    assert np.array_equal(a[:,:,3],out[:,:,3])
    return Image.fromarray(out),edits
def _protect_swatches(palette, colors, inv, priority, limit, train, weights):
    """Spend a bounded fraction of slots on high-contrast, poorly matched details."""
    from scipy.spatial import cKDTree
    from weft.palette_guard import COLOR_SCALE
    scores = np.zeros(len(colors),np.uint8)
    np.maximum.at(scores,inv.ravel(),np.asarray(priority).ravel())
    ids = np.flatnonzero(scores>=84)
    if not len(ids):
        return palette
    def space(rgb):
        return oklab(rgb)*COLOR_SCALE*100
    # Remove the least costly swatches first, estimating how far each
    # assigned source color would move to its second choice.
    size = len(palette)
    if size<2:
        return palette
    initial = space(palette)
    tree = cKDTree(initial)
    d,labels = tree.query(space(train),k=2)
    penalty = np.bincount(labels[:,0],weights=weights*(d[:,1]**2-d[:,0]**2),minlength=size)
    candidates = space(colors[ids])
    distance = tree.query(candidates)[0]
    importance = scores[ids].astype(float)/255
    # A repeated protected tone that is already a good match must not be
    # displaced to rescue a different one.
    near = distance<=1.5
    locked = np.unique(tree.query(candidates[near])[1])
    penalty[locked] = np.inf
    output = palette.copy()
    for slot in np.argsort(penalty,kind='stable')[:max(1,limit//6)]:
        score = distance*importance**2
        i = int(score.argmax())
        if not np.isfinite(penalty[slot]) or score[i]<2.:
            break
        output[slot] = colors[ids[i]]
        distance = np.minimum(distance,np.linalg.norm(candidates-candidates[i],axis=1))
    return output


def indexed_rgb(rgb, limit, priority=None):
    """A shared, deterministic palette of observed colors and pixel indices."""
    rgb = np.ascontiguousarray(rgb.reshape(-1, 3), dtype=np.uint8)
    packed = (rgb[:, 0].astype(np.uint32) << 16) | (rgb[:, 1].astype(np.uint32) << 8) | rgb[:, 2]
    keys, inv, freq = np.unique(packed, return_inverse=True, return_counts=True)
    colors = np.column_stack((keys >> 16, keys >> 8, keys)).astype(np.uint8)
    if len(colors) <= limit:
        return colors, inv.astype(np.uint8)

    from weft.palette_guard import fit_observed, COLOR_SCALE
    from weft.temporal_palette import lab
    from scipy.spatial import cKDTree

    # Bound training cost. Sample the sorted distribution by cumulative mass
    # to avoid locking onto repeating sprite rows or checkerboards.
    train, weights = colors, freq
    if len(colors) > 131072:
        mass = np.cumsum(freq ** .75)
        centers = (np.arange(131072) + .5) * (mass[-1] / 131072)
        subset = np.unique(np.searchsorted(mass, centers))
        train, weights = colors[subset], freq[subset]
    guide = Image.fromarray(train[None, :, :]).quantize(
        colors=limit, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    seeds = np.asarray(guide.getpalette(), dtype=np.uint8).reshape(-1, 3)[np.unique(np.asarray(guide))]
    palette = fit_observed(train, weights, seeds)
    if priority is not None:
        palette = _protect_swatches(palette,colors,inv,priority,limit,train,weights)
    tree = cKDTree(lab(palette) * COLOR_SCALE)
    labels = np.empty(len(colors), np.uint8)
    for start in range(0, len(colors), 65536):
        chunk = colors[start:start+65536]
        labels[start:start+len(chunk)] = tree.query(lab(chunk) * COLOR_SCALE)[1]
    return palette, labels[inv]


def limit_colors(frames, limit, priorities=None):
    """Map all visible pixels of the atlas together, retaining alpha exactly."""
    if not 2 <= limit <= 256:
        raise ValueError('Escolha de 2 a 256 cores.')
    data = np.stack([np.asarray(f.convert('RGBA')) for f in frames])
    mask = data[..., 3] > 0
    rgb = data[mask, :3]
    priority = np.stack(priorities)[mask] if priorities is not None else None
    palette, ids = indexed_rgb(rgb, limit, priority)
    mapped = palette[ids]
    data[mask, :3] = mapped
    info = dict(limit=limit, used_colors=len(palette), common_palette=palette.tolist(),
                changed_pixels=int(np.any(mapped != rgb, axis=1).sum()))
    if priority is not None:
        detail = priority>=84
        info.update(priority_pixels=int(detail.sum()),
                    exact_priority_pixels=int(np.sum(detail & np.all(mapped==rgb,axis=1))))
    return [Image.fromarray(a) for a in data], info


def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    p.add_argument('--palette',type=Path,required=True,help='UTF-8 text: RRGGBB or #RRGGBB per line.')
    a=p.parse_args()
    vals=[tuple(bytes.fromhex(l.strip().lstrip('#'))) for l in a.palette.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    with Image.open(a.source) as im: prev,ch=snap(im,vals)
    a.destination.mkdir(exist_ok=False)
    prev.save(a.destination/'palette-preview.png')
    (a.destination/'palette-suggestions.json').write_text(json.dumps(ch,indent=2),encoding='utf8')
if __name__=='__main__':main()
