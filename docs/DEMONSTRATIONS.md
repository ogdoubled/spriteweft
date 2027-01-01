# SpriteWeft demonstration gallery

Comparisons use actual algorithm inputs and outputs, matching framing and display scale. Controlled degradation is explicitly labeled; other examples use generated source artwork. The comparison sliders are rendered demonstrations of the app's comparison concept, not screen recordings. No image is redrawn or retouched for the comparison.

## Grid conversion: full animation

![Synchronized original and converted walking cycle](../demos/mothlyn-before-after.gif)

Original frames: 1752×2336; recovered native cell: 300×400. Same frame order and timing.

## Pixel recovery up close

![Comparison of face and hair](../demos/mothlyn-zoom-face.gif)

![Comparison of wing clusters](../demos/mothlyn-zoom-wings.gif)

![Extreme zoom on garment detail and recovery slider](../demos/mothlyn-detail-slider.gif)

At equal magnification, the original source shows fractional pixel sizes, anti-aliased boundaries and soft color transitions. The recovered result shows the native square grid.

[Lossless WebP of the extreme zoom](../demos/mothlyn-detail-slider.webp) · [Full-color still comparison](../demos/mothlyn-detail-comparison.png)

## Interactive comparison

![Animated illustration of the comparison divider](../demos/mothlyn-comparator.gif)

Move the divider in SpriteWeft to inspect the original versus the converted sprite. The interface supports zoom, frame stepping and animation playback.

## Temporal color stabilization

![Master-referenced color stabilization test](../demos/mothlyn-master-stabilization.gif)

[Lossless animated comparison](../demos/mothlyn-master-stabilization.webp) — recommended when judging color fidelity. The GIF is a convenience preview and has an indexed-palette limitation; use native PNG or lossless WebP to judge the full color result.

The early examples are specific to Mothlyn. They demonstrate how the tool works, not a claim that every AI-generated sprite will recover a perfect grid or that color flicker will disappear completely. See the [grid recovery guide](GRID-RECOVERY.md) and [stabilization guide](MASTER-COLOR-STABILIZATION.md).

The demonstration media are not distributed under the software's MIT license. See [artwork notice](../demos/ARTWORK-NOTICE.md).

## Bastion: motion-compensated color stability

![Bastion walk: before and after Motion Consensus RGB](../demos/bastion-motion-consensus.gif)

The same restored eight-frame walk cycle before and after experimental Motion Consensus RGB with an external master, preserving alpha and geometry. Each native frame is 144 × 144 pixels and lasts 110 ms. This comparison uses the experimental 0.8.7 workflow. [Lossless WebP comparison](../demos/bastion-motion-consensus.webp).

## Deblend, PSF Core and experimental color inversion

![Deblend Conservative on two native-grid landscape crops](../demos/deblend-conservative.gif)

Two real source crops, before and after the Conservative pass at the same native grid. [Lossless WebP](../demos/deblend-conservative.webp). No clean ground truth is available for this source; inspect contours and tone bands.

### 6. PSF Core cell reconstruction (optional)

![Original source and PSF Core reconstruction of the same red eclipse region](../demos/psf-core.gif)

Original source compared with the PSF Core result at the same scene framing, using a 480 × 270 native grid without Deblend. [Lossless WebP](../demos/psf-core.webp). The left crop is the original RAW enlarged only for inspection. This is a visual demonstration on a real source, not measured ground-truth accuracy.

### 7. Experimental PSF Color Inverse

![Controlled blur recovery with a known clean reference](../demos/psf-color-inverse-controlled.gif)

The reference was deliberately enlarged, blurred and shifted to create a controlled input; the clean reference was not provided to the solver. The second crop is derived from pixel artwork. [Lossless WebP](../demos/psf-color-inverse-controlled.webp). This is not evidence of improvement on untouched AI-generated artwork. Color Inverse is opt-in and may leave the result unchanged when its blur model is not sufficiently supported. See [validation and limitations](PSF-VALIDATION.md).
