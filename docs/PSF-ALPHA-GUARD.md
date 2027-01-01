# PSF Core transparency correction (RC6)

Two sprites can have identical visible texels and alpha but different RGB bytes stored under fully transparent texels. Ordinary manual-size PSF Core in RC5 could select different visible source colors because local gradients read across invisible boundaries. RC6 corrects this internally when PSF Core samples transparent artwork; there is no new CLI flag or desktop control.

```bash
python spriteweft.py source.png --size 128x128 --reconstruct psf_core --alpha preserve --no-remove-white-bg --out native-restored
```

Use the actual verified native size instead of the illustrative 128x128. Inspect output against the source at equal zoom. The correction does not change output alpha coverage, palette controls, defaults for other estimators, or the opaque reconstruction path. Adaptive, deformable, independent framewise and the separate PSF Color Inverse paths remain unchanged in this candidate. Other finishing stages can still affect the final picture.

**Evidence rules.** Use alpha coverage to identify a silhouette boundary instead of allowing invisible RGB to choose edge contrast. Measure seam softness using visible neighbors. For a fractional cell with visible coverage but no visible texel center, select an observed source RGB by texel overlap times alpha, rather than using hidden color. No learned prior, clean reference, or reconstruction of unseen colors is involved.

The per-frame JSON report can include `alpha_guard.active: true` and `fractional_support_cells`. The latter counts cells requiring a contributing visible sample because no visible texel center was inside the cell. An exact visible sprite with different invisible payloads may report `exact_visible` rather than `exact_lossless`; that is a statement about visible pixels and alpha, not the original hidden RGB payload.

**Limits.** This is a transparency stability correction, not a universal sharpener, opaque-art correction or guarantee of closer fidelity to a clean reference. Recurring color differences in visible artwork may have other causes. Judge appearance on the intended background and inspect native pixels.

**Validation.** Synthetic regression tests vary invisible RGB independently of visible colors and alpha, exercise fractional overlap, exact RGBA and opacity behavior, and invoke the real CLI. The invariant is stable visible reconstruction for identical visible inputs, not proof of recovering a previously unknown original image.

**Technical references:** [PNG specification](https://www.w3.org/TR/png-3/#alpha-data) (unassociated alpha) and [W3C Compositing and Blending](https://www.w3.org/TR/compositing-1/#simplealphacompositing) (source-over). These motivate the invariant, not universal improvements in reconstruction quality.
