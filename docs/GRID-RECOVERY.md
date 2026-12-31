# How to determine the native pixel grid

Do not choose a sprite size just because it is a common game resolution. If the source is an enlarged or AI-assisted pixel-art image, first recover the repeating pixel grid from the approved master.

## Desktop workflow

1. Open the original high-resolution master PNG in SpriteWeft. Do not use a compressed chat preview.
2. Set **Method → Detect grid** (Detect grid), then update the preview. Keep the original colors and appropriate transparency.
3. The tool compares repeating horizontal and vertical color boundaries, candidate pixel-block sizes, and sampling-grid positions. If supported, its result shows the proposed native width and height. If it is uncertain, inspect the candidates and compare at the same magnification.
4. Inspect edges, details, and transparent margins. Save the approved native master. The correct native grid is the one supported by the source and consistent with the intended art, not necessarily the smallest or sharpest-looking result.
5. For animation, lock that native size. Every subsequent frame of the same character and scale should be converted to the same **Size per frame**. Keep pose, placement, and transparent cell margins consistent. If a new angle or frame has estimation ambiguity, do not let it drift to a different cell size.

An already-native sprite should use **Keep resolution**, not grid recovery a second time.

## If a conversion looks wrong

Automatic detection is a starting point, not a guarantee. Examine the same area of source and output at equal zoom (for example 800%): eyes, fine outlines, markings and other small features. A valid width and height can still have an incorrect sampling phase, causing doubled or blurred contours.

- Preserve the RAW input. If a known master already exists, retain its cell size and transparent margins. Compare **Adjust irregular grid** in the Quality tab on and off; update the preview after each change. The engine estimates sampling positions; the current UI does not expose a numeric X/Y offset control.
- If the master size is not yet approved, run Auto/diagnose, compare plausible alternative sizes using **Size per frame** / **Target W × H**, or try **Pixel blocks** when the source has integer-sized blocks. Use a fresh output folder per attempt.
- Turn off optional line smoothing, shape or palette refinement for a conservative comparison. Reject a sharper result if it deletes real art details, shifts the silhouette, or invents colors.
- For an animation with one problematic frame, do not change its cell dimensions independently of the approved master. Isolate its RAW image, compare alignment and settings at the locked size, and regenerate the faulty source if necessary. Do not force a low-confidence conversion.

## Where to read the recovered grid

**Desktop:** after clicking **Update preview**, read the bottom status bar: e.g. `300 × 400 px per frame · PNG: 1200 × 800 px`. The first number is the native cell; the second is the exported atlas. **Layout C × R** means columns × rows, not pixel dimensions. The saved folder always includes `report.json`.

**Saved PNG:** at **Export scale 1×**, a single frame's image dimensions are its native cell size. For a sheet, divide the native atlas width by columns and height by rows. At 800%, the preview PNG dimensions are multiplied by eight; use `spritesheet-native.png` (created by Study 800%) or the report instead. Individual frames exported at 800% are also enlarged. Do not use the visible character bounding box as the cell size; include transparent margins.

**Report:** use `slot_size` for uniform native cells, `layout` for columns and rows, `export_scale_percent`, `export_slot_size` and `export_atlas_size` for export dimensions. If `native_boxes` is present, frames may have different native sizes; do not treat the padded slot as a confirmed common master. Inspect each box and the per-frame entries in `grid_search.per_frame` when available. A diagnostic-only report may have only `grid_search.chosen.size` and candidates, not a converted native PNG.

## With an autonomous agent

Diagnose the unmodified source before deciding on a target:

```bash
python spriteweft.py master-raw.png --diagnose --out diagnosis
```

Inspect `report.json`: frame state, chosen size, pitch, offset, and alternatives. When the grid is confidently supported, run a conversion using Auto or that chosen native size, review the preview, then store the resulting master cell dimensions in the project's art-direction reference. If the diagnosis is ambiguous, do not claim an exact result. Compare alternatives visually, or let the artist select the intended native resolution.

### Required agent handoff: Master Grid Lock

When delivering a conversion, always tell the user the source dimensions, recovered/selected **native cell width × height**, whether it is supported, manually selected or still uncertain, the native atlas layout/dimensions if applicable, and which PNG is native versus enlarged. Provide the PNG and its `report.json`. Verify the dimensions against the saved files; do not infer the grid from a zoomed preview.

When establishing an approved master for continued character work, save a small project-local `MASTER-GRID.md` next to the native master and report (not in the shared SpriteWeft installation). Record:

- Native cell width × height, including transparent margins; aspect ratio.
- Status: provisional / approved, evidence and the master PNG/report paths.
- Camera/orientation, scale and placement/anchor if known; never invent missing values.
- Source dimensions and chosen conversion settings; notes about any unresolved sampling issue.

Every later generation prompt for that character/scale must explicitly state the recorded native cell size and aspect ratio, and preserve identity, scale, anchor and camera. Use the same dimensions for subsequent conversions with `--size WxH` or Size per frame. Confirm the actual exported native size before accepting each frame. Do not silently replace or shrink an approved grid; changing it requires a new reviewed master and a deliberate project-wide decision.

Example handoff: **Native grid: 300 × 400 px per frame (3:4), supported and approved. Source: 1752 × 2336 px. Native master: 300 × 400 PNG. Layout 1×1. Use 300 × 400 per frame in subsequent generation prompts and conversions.** For an 8-frame 4×2 atlas, the native atlas is 1200×800; an 800% preview is 9600×6400. These are example values, not presets.

## How the grid is calculated

For an enlarged pixel-art source, the apparent pixel block pitch may be fractional. The tool estimates the repeated spacing in both axes rather than rounding the source to the nearest common resolution. A supported common pitch `p` maps the source width and height to candidate native dimensions:

`native width ≈ source width / p`; `native height ≈ source height / p`.

The sampler also estimates the grid's offset/phase, since a misaligned grid can create blurry or doubled contours even at the correct dimensions. Scores are heuristic measures of grid support, not probabilities or guarantees. A second image should not automatically inherit the first image's dimensions unless it belongs to the same character, scale and intended animation.

## Worked example — Mothlyn

The original December 21 master source measured **1752×2336**. SpriteWeft 0.8.1 first generated a diagnostic report; it rated the common square-pixel pitch **5.84×5.84 source pixels**, which implies:

- 1752 / 5.84 = 300
- 2336 / 5.84 = 400

Measured alternatives from the original report:

| Candidate native grid | Pitch (source px) | Support score |
| --- | --- | ---: |
| **300×400** | **5.84×5.84** | **0.80973** |
| 600×800 | 2.92×2.92 | 0.45836 |
| 299×399 | 5.8595×5.8546 | 0.43393 |

The second master version also independently recovered 300×400, scoring 0.80419. The successful native output then became the production master. Subsequent orientations and animation frames used the 300×400 cell deliberately, rather than guessing a new dimension on each frame.

This is a measured example, not a preset for every character. The native dimensions are chosen from the actual approved master. See [the Mothlyn case study](CASE-STUDY-MOTHLYN.md) for the animation workflow.
