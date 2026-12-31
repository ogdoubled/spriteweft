# Experimental PSF Color Inverse: RC5 validation

## Scope

PSF Core is the regular, observed-color reconstruction mode. PSF Color Inverse is a separate experimental and disabled-by-default refinement that may infer RGB values. It fits a separable Gaussian blur model to the source and only applies bounded changes when the forward-projected result is much better supported. It is not a generic deblurring filter, does not alter the grid or alpha, and supports one opaque image with manual dimensions only.

## Known clean reference

In the controlled stress fixture, the mean absolute RGB error (0–255 units) decreased from 0.4643 with guided PSF Core to 0.01875 with Color Inverse. All 35 interior checkerboard cells exactly matched the known clean RGB. The clean reference was used only for evaluation. In 60 additional held-out controlled cases: 8 improved, 52 abstained, 0 regressed; mean error 3.819 to 3.646. Six controlled artistic crops also improved. These are controlled degradations, not untouched generated images.

## Untouched generated-source validation

- Initial 18 native-grid crops: 18 abstained.
- Final validation on 30 December: 14 additional native-grid crops across 5 generated sources (portrait, flat-color head and three red landscape/effect images); 14 abstained. Outputs were checked byte-for-byte at pixel-array level against PSF Core and alpha/size were unchanged.
- A full 2720×1530 source also abstained in earlier CLI testing.

On the 32 real-source crop tests, the stricter Gaussian fit did not justify changing any pixel. No clean ground truth exists for these cases, so absence of new artifacts does not establish restoration accuracy. Do not advertise an improvement on untouched source art from these results. Keep Color Inverse experimental and use PSF Core or the standard estimator as appropriate; compare at native resolution.

## Reproduction

```bash
python -m unittest tests.test_guided_psf_phase tests.test_psf_color_inverse -v
python spriteweft.py input.png --size 40x32 --reconstruct psf_core --psf-color-inverse --no-remove-white-bg --alpha preserve --out restored
```

Replace the sample dimensions with an approved native grid. The report includes `cell_reconstruction.frames[].color_inverse`, fit error, status, and changed count. Inspect PNG or lossless WebP rather than an indexed GIF when evaluating color.
