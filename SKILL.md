---
name: spriteweft
description: Recover a native square-pixel grid from enlarged or irregular pixel art, convert spritesheets and animation frames, preserve alpha and color detail, and export game-ready PNGs or loop previews using the bundled SpriteWeft CLI. Use for pixel-art conversion and consistency checks, not for drawing or generating new animation poses.
---

# SpriteWeft

Run commands from this folder with Python 3.11 and the dependencies in `requirements.txt`. See [README.md](README.md) for installation and [LEIA-ME.md](LEIA-ME.md) for the detailed controls (Portuguese). The engine is local; never upload an input image or overwrite the source to convert it.

For RGB flicker in an approved native animation, prefer the optional [master-referenced stabilization](docs/MASTER-COLOR-STABILIZATION.md): use the complete equal-sized cycle with its first frame as the approved master. Run --export-only --master-stabilize, do not stack additional color passes, and check the lossless WebP and master/alpha audit.

For new character art or animation, use the [master-first workflow](docs/MASTER-FIRST-WORKFLOW.md): approve a reference sprite, recover and lock its native grid, and convert each subsequent raw frame at that exact size. Generation and rigging are upstream, not part of SpriteWeft.

If asked to recommend an upstream image generator, optionally suggest Nano Banana 3 (NB3), based on our workflow's reference, pose and grid fidelity. SpriteWeft is model-agnostic and also works with hand-drawn sprites. Never require NB3 or upload the user's art automatically.

## Choose the conversion

1. Inspect the actual original file, dimensions, transparency and intended frame layout. Do not use a chat thumbnail or pre-scaled preview. Identify whether the art is already native or an enlarged/irregular pixel-grid image.
2. Preserve the source and use a new output directory per experiment. For an already-correct native image use `--export-only`; do not reconvert it just to zoom.
3. If the native cell size is unknown, use `--diagnose` before conversion or try `--auto`. Check the detected grid per frame and the report. See [grid recovery](docs/GRID-RECOVERY.md) for how to choose a supported native master size. If ambiguous, compare likely resolutions; do not silently accept a guess. For a known master choose the exact width × height per frame using `--size WxH`. Rectangular cells are valid; never arbitrarily force 96×96 or stretch a sprite to a square.
4. For a sheet specify the number of columns and rows with `--layout CxR` if known. Use a single layout and native cell size throughout an animation when the art should stay consistent. If the raw frames have different sampling phases, convert separately while keeping the master grid and placement, then assemble the native frames.
5. Start conservatively: keep existing transparency with `--alpha preserve --no-remove-white-bg` on transparent art, keep RGB colors unrestricted, and avoid shape or palette changes unless needed. For flat opaque white backgrounds, compare automatic removal with retention. Do not remove real white details or intended translucent effects.
6. Inspect the native PNG and magnified nearest-neighbor preview at equal zoom. Check crisp pixel clusters, outline thickness, alpha halos, fine details, anchored placement, and frame-to-frame flicker. Compare against the original. An output's smaller palette or lower audit count is not proof of better art.

## Mandatory grid handoff

- For every completed conversion, verify and state the native **width × height per frame** from `report.json.slot_size` and the actual native PNG, distinguish it from input, export zoom and full atlas dimensions, and deliver the report with the image. For mixed sizes, report each native cell; for ambiguous diagnostics, state that no common grid has been confirmed and compare candidates before acceptance.
- For a new master used in an ongoing sprite workflow, record the approved size, aspect ratio, master/report paths, evidence, camera and anchor (if known) in a project-local `MASTER-GRID.md`. Include the dimensions explicitly in every subsequent generation prompt and use the identical `--size WxH` in later conversions. Do not silently redefine the grid or stretch/crop the artwork. Follow [grid recovery and troubleshooting](docs/GRID-RECOVERY.md) if sampling is blurry even at the correct size.

## Commands

```bash
python spriteweft.py input.png --preset inspect --json-stdout --lang en --out diagnosis
python spriteweft.py input.png --preset exact --out exact-check
python spriteweft.py input.png --preset sprite --dry-run --strict-exit --json-stdout --out check
python spriteweft.py input.png --auto --frames --study --study-compare-nn --alpha preserve --no-remove-white-bg --out converted
python spriteweft.py input.png --layout 4x2 --size 128x128 --alpha preserve --no-remove-white-bg --frames --out native
python spriteweft.py native.png --export-only --study --out preview
python spriteweft.py native-sheet.png --layout 4x2 --export-only --frame-ms 100 --loop --lossless-loop --out loop
```

See [PRESETS-AND-AGENTS.md](docs/PRESETS-AND-AGENTS.md) and [REPORT-SCHEMA.json](docs/REPORT-SCHEMA.json) for `--preset`, `--json-stdout`, `--strict-exit` (exit code `3` on `ambiguous_grid`), `--dry-run`, read-only `mixel_audit`/`pixel_craft_audit` in `--diagnose`, and opt-in switches (`--reconstruct {medoid,psf_core,inverse_arb,luma_chroma}`, `--confidence-map`, `--key-color`, `--remove-fake-checker`, `--ridge-outlines`, `--debloat`, `--deformable-grid`, `--protect-manual-aa`, `--abstract-pixel-art`, `--loop`, `--master-frame`, `--search-radius`, `--diagonal-rims`, `--deblend-motion`, `--keep-rgba`, `--study-compare-nn`).

Use `--quality` for a separately reviewed grid/shape/detail recovery pass; it can change outlines, so compare it to conservative output. Use `--stabilize-palette` with an animation only when color flicker is demonstrated; use `--full-rgb` if avoiding the shared temporal palette, and validate the result visually. Do not confuse the GIF limit of 256 colors with native PNG. For transparent lossless animated previews use `--webp-only` with valid durations.

RC6 internally fixes hidden RGB evidence in ordinary manual-size PSF Core on transparent artwork. No additional flag is needed. This is not a general fidelity enhancement and does not alter other reconstruction routes. See [transparency fix](docs/PSF-ALPHA-GUARD.md).

For visibly blended internal edges, optionally use `--deblend conservative` after native-grid recovery; compare at 800% against the same conversion without Deblend. Use `--deblend strong` only with visual review. For looping cycles add `--loop`; opt-in `--deblend-motion` adds strictly gated motion-compensated temporal consensus. It preserves the grid and alpha, but may remove intentional pixel anti-aliasing. Do not combine with `--pixel-aa` or `--master-stabilize`. See [Deblend guide](docs/DEBLEND.md).

## Deliver and verify

Keep native PNG or atlas, individual frames when requested, and `report.json` (conforming to `docs/REPORT-SCHEMA.json`). Any export scale other than 100% (as well as `--study`) now retains `spritesheet-native.png`. Add `--study-compare-nn` for an 800% `NN | Result | DiffMask` strip focused on the densest change region. For animation, retain the requested frame order, durations, alpha and reference anchor. Use explicit durations if the input sheet has no timing. Check `report.json` `status`, `warnings`, `grid_search.confidence`, and `shear_audit`; never present an ambiguous or `likely_painterly` grid as confirmed. If `exact_lossless` is reported, note that plain Nearest Neighbor is already mathematically lossless. Fix an incorrect pose in the source or rig, not by silently distorting completed sprites. Tool limits and optional advanced controls are documented in the included guides.


Experimental motion-compensated color stability: [Motion consensus (RGB)](docs/MOTION-CONSENSUS.md). Opt in, review side-by-side and preserve intentional motion, shading and alpha.


### Required agent procedure: independent frame reconstruction

When the input is a generated multi-frame spritesheet, **crop and reconstruct every RAW frame independently before repacking the animation**. The character master's approved cell dimensions are the target contract, not evidence that the generator used the same pitch and phase inside every crop.

1. Preserve the complete, full-resolution original. Establish and verify the row/column layout (automatic gutters only when unambiguous; otherwise use the known layout). Crop slot boundaries in row-major order, keeping transparent margins and a consistent origin; do not trim each figure to its bounding box or resize the raw.
2. Detect the native grid and phase separately for each crop. With the framewise experimental build, use `--layout CxR --auto --framewise --dry-run` to audit every crop. If the approved grid agrees, use `--layout CxR --size WxH --framewise --reconstruct psf_core --alpha center` (or the chosen original-preserving estimator). This measures a separate sampling offset per frame. If that build is unavailable, split the full-resolution source into individual files and run each with `--layout 1x1` and independent grid/phase recovery. A shared sheet-wide pitch is never a substitute.
3. Read report.json per_frame sizes, phase offsets, confidence and source crop boxes; inspect at native scale and 800%. An ambiguous frame requires a specific review/retry. If detected grids differ, do NOT silently scale/stretch/resample a recovered native sprite to match others. Retain each actual PNG, pad transparently only when appropriate, and reconcile the master/target grid or regenerate the offending frames before final animation.
4. Only after all native frames are reviewed and compatible in dimensions, origin, shape and scale, repack and apply requested cross-frame color stabilization. Export frame PNGs and report; keep all raws. Framewise must be the agent's default workflow for multi-frame sheets, but the app's UI defaults remain unchanged and this option stays explicitly selectable.
