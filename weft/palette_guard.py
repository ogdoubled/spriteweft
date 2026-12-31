"""Guard small local color families and settle source-supported stable pixels."""
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from weft.temporal_palette import lab

# Higher weight on chroma to keep warm, cool and neutral ramps distinct.
COLOR_SCALE = np.array((1., 1.8, 1.8))


def fit_observed(unique, freq, seeds, rounds=7):
    """Weighted perceptual fit; derive the final swatches from original pixels."""
    if len(unique) <= len(seeds):
        return unique
    p = lab(unique) * COLOR_SCALE
    seed = lab(seeds) * COLOR_SCALE
    # Soft inverse density balancing: smaller color families are not dictated by the background.
    bucket = np.floor(p / np.array((7., 5., 5.))).astype(int)
    _, families = np.unique(bucket, axis=0, return_inverse=True)
    family_mass = np.bincount(families, weights=freq)
    weights = freq ** .81 / family_mass[families] ** .24
    for _ in range(rounds):
        idx = cKDTree(seed).query(p)[1]
        mass = np.bincount(idx, weights=weights, minlength=len(seed))
        for j in range(3):
            num = np.bincount(idx, weights=weights * p[:, j], minlength=len(seed))
            seed[:, j] = np.divide(num, mass, out=seed[:, j].copy(), where=mass > 0)
    return np.unique(unique[cKDTree(p).query(seed)[1]], axis=0)


def source_consensus(a):
    """Return locked source tones only where the original cycle supports them."""
    opaque = a[..., 3] == 255
    secure = opaque.all(axis=0)
    v = lab(a[..., :3])
    # Bounding-box diagonal is a conservative upper bound on any pair of frames.
    span = np.linalg.norm(np.ptp(v, axis=0), axis=-1)
    motion = np.any(opaque != opaque[0], axis=0) | (span >= 9.0)
    protected = maximum_filter(motion, size=3)
    quiet = secure & (span <= 3.8) & ~protected
    d = np.linalg.norm(v - np.median(v, axis=0), axis=-1)
    yy, xx = np.indices(quiet.shape)
    canonical = a[d.argmin(axis=0), yy, xx]
    b = a.copy()
    b[:, quiet] = canonical[quiet]
    return b, quiet, protected


def protect_families(source, result, palette):
    """Keep the quantized tone if it is plausible in the original color family."""
    valid = source[...,3] == 255
    a = source[valid, :3]
    r = result[valid, :3]
    if not len(a):
        return result, palette, 0
    va, vr = lab(a), lab(r)
    shift = np.linalg.norm(va[:,1:] - vr[:,1:], axis=1)
    # Rescue repeated source tones that are too far from what the shared palette offers.
    # New swatches must recur on several opaque pixels. No semantic or color-specific mask.
    unique, count = np.unique(a, axis=0, return_counts=True)
    uv = lab(unique) * COLOR_SCALE
    p = lab(palette) * COLOR_SCALE
    dist = cKDTree(p).query(uv)[0]
    rank = np.argsort(-(dist * np.log1p(count)**.32), kind='stable')
    tree = cKDTree(uv)
    covered = np.zeros(len(unique),bool)
    add = []
    for j in rank:
        if covered[j] or dist[j] < 2.4 or count[j] < 5:
            continue
        add.append(unique[j])
        covered[tree.query_ball_point(uv[j], 2.25)] = True
        if len(add) >= 96:
            break
    if add:
        palette = np.unique(np.vstack([palette,add]),axis=0)
    # Correct artifacts that have a better source-consistent candidate. Preserve strong
    # contrasts, including intentional colors near glowing elements or moving silhouettes.
    sw = lab(palette)
    outlier = (shift > 1.10) | (np.linalg.norm(va-vr,axis=1)>2.5)
    ids = np.flatnonzero(outlier)
    if not len(ids):
        return result, palette, 0
    tree = cKDTree(sw*COLOR_SCALE)
    cand = tree.query(va[ids]*COLOR_SCALE)[1]
    old = np.linalg.norm((va[ids]-vr[ids])*COLOR_SCALE,axis=1)
    new = np.linalg.norm((va[ids]-sw[cand])*COLOR_SCALE,axis=1)
    take = new + .22 < old
    r[ids[take]] = palette[cand[take]]
    out = result.copy()
    out[valid,:3] = r
    return out, palette, int(take.sum())
