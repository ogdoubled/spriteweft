# SpriteWeft | Pixel Restoration

[English](README.md) · [Português (Brasil)](LEIA-ME.md)

**Recover the grid. Preserve the art.**

A local pixel restoration tool for crisp native pixels and consistent sprite animations.

SpriteWeft is a local pixel-art grid recovery and conversion toolkit for game artists, indie developers, and creative agents. It helps turn enlarged and irregular pixel-art images into a consistent native pixel grid without treating every image as an ordinary resize.

Its core use case is recovering crisp sprite pixels from high-resolution artwork, including AI-assisted art, while keeping the character's silhouette, colors and small details as intact as possible.

**Agent-ready · Desktop UI · CLI · No conversion API key required**

Prefer to let your AI agent do the work? Give it the entire SpriteWeft folder and the source sprite. Load [SKILL.md](SKILL.md) using your agent's skill instructions, or ask it to read that file and run the bundled CLI. An agent with file access and a Python execution environment can diagnose the grid, restore frames, stabilize animation colors when appropriate, verify outputs, and return PNGs and reports without manual interaction with the desktop UI.

Try this prompt:

> Use SpriteWeft to restore this sprite. Determine and report the native grid, preserve transparency and color detail, and deliver the native PNG and an 800% comparison. Keep the source unchanged.

**First time using an agent?** Start with [Agent quickstart](AGENT-QUICKSTART.md), then load [SKILL.md](SKILL.md). The quickstart covers local setup, diagnosis, tool selection, verification and delivery.

### Working with an AI assistant

![Simulated agent conversation: Dot uses SpriteWeft locally to restore the Cosmic Eclipse image and export an 800% preview](demos/agent-chat-eclipse.gif)

This is an illustrative, simulated chat showing **Dot, an AI assistant**, calling SpriteWeft locally. SpriteWeft is the conversion tool, not the AI assistant; the displayed RC5 conversion is real (480 × 270 native, 3840 × 2160 export). [Lossless WebP](demos/agent-chat-eclipse.webp) · [Artwork notice](demos/ARTWORK-NOTICE.md).

## See it in action

### 1. Restore the native pixel grid

![Mothlyn walking animation: original versus restored](demos/mothlyn-before-after.gif)

Real Nano Banana 3 source frames (1752 × 2336) restored to a native 300 × 400 grid. Same character, same motion, crisp square pixels. SpriteWeft works with other generators and hand-drawn art too.

[Inspect the pixels at extreme zoom](demos/mothlyn-detail-slider.gif)

### 2. Compare before and after

![Animated illustration of SpriteWeft's interactive comparison divider](demos/mothlyn-comparator.gif)

Import your sprite or animation, choose the native frame size, convert, then inspect the result with the comparison divider, zoom and frame playback. This GIF illustrates the interface's comparison behavior using real image outputs; it is not a screen recording.

### 3. Stabilize animation colors

![Master-referenced color stabilization](demos/mothlyn-master-stabilization.gif)

Reduce frame-to-frame color flicker with an approved master frame while preserving the alpha channel and original animation geometry. [View the lossless comparison](demos/mothlyn-master-stabilization.webp) for full-color detail.

### 4. Animation: motion-compensated color stability

![Bastion walk: before and after Motion Consensus RGB](demos/bastion-motion-consensus.gif)

Bastion's east-facing walk cycle using the same restored frames before and after experimental Motion Consensus RGB with an external master. Both sides preserve the original alpha and geometry: 8 frames, 144 × 144 native pixels per frame, 110 ms per frame. This comparison uses the 0.8.7 experimental workflow. [Open the lossless WebP comparison](demos/bastion-motion-consensus.webp) for full-color detail.

[Full demonstration gallery](docs/DEMONSTRATIONS.md) · [Master-first workflow](docs/MASTER-FIRST-WORKFLOW.md) · [Agent skill](SKILL.md)

### 5. Deblend internal edges (optional)

In Finish → Deblend edges, choose Conservative or Strong to snap narrow, supported mixed-color transitions to a neighboring observed color. This is an opt-in finishing pass, not a new grid, palette reduction, or a guarantee of artistic correctness. Alpha and native dimensions remain unchanged. See [Deblend guide](docs/DEBLEND.md).

![Deblend Conservative on two native-grid landscape crops](demos/deblend-conservative.gif)

Two real source crops, before and after the Conservative pass at the same native grid. [Lossless WebP](demos/deblend-conservative.webp). No clean ground truth is available for this source; inspect contours and tone bands.

### 6. PSF Core cell reconstruction (optional)

![Original source and PSF Core reconstruction of the same red eclipse region](demos/psf-core.gif)

Original source compared with the PSF Core result at the same scene framing, using a 480 × 270 native grid without Deblend. [Lossless WebP](demos/psf-core.webp). The left crop is the original RAW enlarged only for inspection. This is a visual demonstration on a real source, not measured ground-truth accuracy.

### 7. Experimental PSF Color Inverse

![Controlled blur recovery with a known clean reference](demos/psf-color-inverse-controlled.gif)

The reference was deliberately enlarged, blurred and shifted to create a controlled input; the clean reference was not provided to the solver. The second crop is derived from pixel artwork. [Lossless WebP](demos/psf-color-inverse-controlled.webp). This is not evidence of improvement on untouched AI-generated artwork. Color Inverse is opt-in and may leave the result unchanged when its blur model is not sufficiently supported. See [validation and limitations](docs/PSF-VALIDATION.md).


## How it works

1. Import a still image, spritesheet or animation.
2. Detect the native grid or enter the approved frame dimensions.
3. Compare the restored result; optionally stabilize animation colors.
4. Export native PNGs, frames, spritesheets or animation previews.

## Why SpriteWeft?

Artwork that looks like pixel art at 2K can contain inconsistent pixel sizes, displaced grid phases, blurred outlines or noisy colors. Downscaling indiscriminately can erase details or introduce new artifacts. SpriteWeft estimates the native grid, lets you refine it deliberately, and keeps the input intact.

- **Grid recovery:** detect native grid periods and sampling positions, including per-frame differences.
- **Sprite sheets and animation:** split regular atlases, convert frames, preserve or set timing and export previews.
- **Detail-aware conversion:** optional contour, shape and detail recovery; compare variants rather than assuming one is better.
- **Transparency and color control:** preserve RGBA, choose alpha handling, optionally stabilize colors; full-color PNG without an imposed 256-color cap.
- **Auditable results:** native PNG, optional frame PNGs, JSON report, and nearest-neighbor preview up to 1200% (export limits apply).
- **Desktop + CLI + agent skill:** interactive local comparison or repeatable scripts and an accompanying `SKILL.md`.

No API key is required by the conversion engine. SpriteWeft is not an image generator, rig editor or automatic animator: it processes art and animation frames you already have. It cannot recover details that never existed in the source or guarantee a correct grid on ambiguous artwork.

## Which image generator should I use?

SpriteWeft is generator-agnostic: use artwork from any image generator, hand-drawn pixel art or existing sprite sheets. No specific model or API key is required.

**Our current recommendation: Nano Banana 3 (NB3).** In our character-production workflow, it has been the most consistent of the generators we have used at following pixel-art references, intended shapes, pose guides and the requested grid. This reflects our own experience, not a comprehensive benchmark or a requirement. Inspect each RAW result before conversion; approve a master and lock its native cell size for later frames.

## What is new in 0.9.0 RC6?

- **PSF Core transparency fix:** ordinary manual-size PSF Core reconstruction now ignores RGB evidence from fully transparent texels. No separate option is required. Opaque reconstruction is unchanged; this is not a general fidelity improvement. See the [transparency fix details](docs/PSF-ALPHA-GUARD.md).

- **Deblend:** opt-in conservative/strong internal edge cleanup without changing native dimensions or alpha.
- **PSF Core:** opt-in cell reconstruction, complementary to grid recovery and Deblend. Compare against the default estimator before choosing it. RC4 estimates a reliable sub-cell grid origin even with manual dimensions; if evidence is weak, contradictory or already aligned, the corresponding axis stays unchanged. Use `--psf-phase zero` with guided PSF Core to compare the legacy fixed origin. Automatic/framewise/adaptive grid paths retain their existing behavior.
- **Framewise recovery:** independent sampling lattices and phases per crop; uncertain grids are reported rather than silently forced.
- **English and Brazilian Portuguese UI**, plus presets and auditable JSON reports.

See [release notes](CHANGELOG.md), [per-frame grid guide](docs/FRAMEWISE-GRID.md), and [Deblend guide](docs/DEBLEND.md). This is a release candidate; optional experimental modes remain opt-in. No claim of universal superiority.

## Quick start

Use Python 3.11 with pip and, for the desktop UI, Tkinter. For the exact dependency versions verified in a fresh Windows virtual environment, see [requirements-tested.txt](requirements-tested.txt). Dependency notices: [THIRD-PARTY.md](THIRD-PARTY.md).

```bash
python -m pip install -r requirements.txt
python studio.py
```

On Windows you can also run `SpriteWeft.cmd`. The desktop interface supports English and Brazilian Portuguese: use the language selector at the top right to switch without resetting the current preview or conversion settings. English is the default; to start in Portuguese, run `python studio.py --lang pt-BR`. The CLI flags are in English; engine diagnostics and CLI help may be in Portuguese. See the [control glossary](docs/UI-GLOSSARY.md).

### Recover a native grid

```bash
python spriteweft.py original.png --auto --frames --study --out converted
```

Read [how to determine the native pixel grid](docs/GRID-RECOVERY.md) before locking the target size.

The output folder must not already exist. Review `report.json`, the native PNG and the magnified PNG. If auto-detection is uncertain, diagnose or specify the actual native dimensions instead of relying on the guessed grid.

```bash
python spriteweft.py original.png --diagnose --out diagnosis
python spriteweft.py sheet.png --layout 4x2 --size 128x128 --alpha preserve --no-remove-white-bg --frames --out native
```

128×128 is an example, not a required resolution. Keep rectangular native cells if that fits the source.

### Find your native size and reuse it

After conversion, the desktop footer displays the native pixels **per frame** separately from the exported PNG size. The saved `report.json` records `slot_size`, the layout and the export scale. Export at 1× for native pixels, or choose Study 800% to also get `spritesheet-native.png`.

If the result looks blurry, compare candidate sizes and sampling alignment at equal zoom before approving the first master. Once approved, use its native dimensions in subsequent generator prompts and conversions; do not let individual frames drift in size. See [troubleshooting and the required agent handoff](docs/GRID-RECOVERY.md). The skill requires agents to state the verified cell size to the user and save a master-grid reference for ongoing animation work.

### Preview or assemble an already-converted animation

```bash
python spriteweft.py sheet-native.png --layout 4x2 --export-only --frame-ms 100 --lossless-loop --out preview
```

Use `--study` for an 800% pixel-preserving inspection preview and `--webp-only` for an animated preview preserving the full color range and transparency. GIF is a preview format with a 256-color limitation; the PNG is the native asset.

### Stabilize the colors of a finished animation

**Create the animation → approve the master and native grid → pack untouched raw frames into a lossless APNG/WebP → convert and stabilize in one pass → compare → export.** If the animation is already native, use Keep resolution and stabilize without a second conversion.

In the desktop interface, import your native animation, choose **Keep resolution**, then **Quality → Color stability → By master (RGB)**. Use original colors, play the preview, and compare at equal zoom. For the CLI and all preparation steps, see [the general color stabilization guide](docs/MASTER-COLOR-STABILIZATION.md).

### Use with an AI coding agent

This repository contains [SKILL.md](SKILL.md), a self-contained agent workflow. Keep the entire folder together so the agent can run the bundled scripts and read their references. Install or load the folder as a skill in an agent that supports `SKILL.md`, according to that agent's instructions.

Example request:
> Recover the pixel grid of this original sprite, preserve its native transparency and colors, compare the result at 800% and provide the native PNG and report.

## Verification

```bash
python -B -m unittest discover
```

The current engine version is 0.9.0-rc.6 (release candidate, not a final stable release). See [Presets, Automation & Agent Contract](docs/PRESETS-AND-AGENTS.md), [REPORT-SCHEMA.json](docs/REPORT-SCHEMA.json), and [Master-referenced RGB stabilization](docs/MASTER-COLOR-STABILIZATION.md) for the desktop and agent workflows. `0.9.0-rc.1` adds opt-in anti-fake-AI modules: `luma_chroma` JPEG `4:2:0`-guided reconstruction, `--ridge-outlines`, `--debloat {soft,strong}`, `--deformable-grid`, `--remove-fake-checker`, `--protect-manual-aa`, bidirectional `A↔B` motion-comp consensus in `--deblend-motion`, explicit painterly `--abstract-pixel-art WxH --abstract-colors N`, and read-only `mixel_audit` / `pixel_craft_audit` diagnostics in `--diagnose`. Validate each image visually: automated grid and contour scores do not replace artistic judgment.

## Documentation

- [Detailed controls (Portuguese)](LEIA-ME.md)
- [Presets, automation & agent contract](docs/PRESETS-AND-AGENTS.md)
- [Report JSON schema](docs/REPORT-SCHEMA.json)
- [Animation guide (Portuguese)](docs/GUIA-ANIMACAO.md)
- [Agent skill](SKILL.md)


- [Master-first sprite workflow (validated with Mothlyn)](docs/MASTER-FIRST-WORKFLOW.md)

## License

The SpriteWeft software (source, scripts, tests, and agent skill) is provided under the [MIT License](LICENSE).
The Mothlyn, Bastion, landscape and restoration demonstration images and animations are included for illustration only and are **not** licensed under MIT. See [the artwork notice](demos/ARTWORK-NOTICE.md). The original game assets and rig files are not included. Third-party dependencies retain their own licenses; see [THIRD-PARTY.md](THIRD-PARTY.md).


Experimental motion-compensated color stability: [Motion consensus (RGB)](docs/MOTION-CONSENSUS.md). Opt in, review side-by-side and preserve intentional motion, shading and alpha.


## Per-frame grid detection (experimental)

A generated spritesheet may contain multiple sampling lattices, even when all cells look equal. In the desktop **Method** field choose **Detect grid independently** to infer each crop separately, or **Size per frame + local alignment** to keep an already verified native cell size while measuring a different phase for each crop. Set **Layout C × R** when known; Auto only accepts reliable regular gutters. No shared-grid fallback: unresolved crops produce a per-frame diagnostic instead of an unverified atlas. The **report.json** records source rectangles, detected size, pitch, phase, confidence and candidates. Individual PNG files are included. If native sizes differ, the sheet stores them in centered transparent padded slots, not resized pixels; reconcile animation size and origin before temporal stabilization.

Agent workflow:
```powershell
python spriteweft.py RAW.png --layout 2x2 --auto --framewise --dry-run --out grid-audit
python spriteweft.py RAW.png --layout 2x2 --size 128x128 --framewise --reconstruct psf_core --alpha center --no-remove-white-bg --out native-frames
```
Replace 128×128 with the **verified** master size; inspect each crop first. Add `--frames` if using an older version; this mode exports them automatically. Keep the source untouched and stabilize animation colors only after compatible native frames are approved. No unrequested shape edits or rescaling. This is opt-in in the app, recommended by the agent skill for every multi-frame RAW.


### Experimental PSF color inversion (RC5)

For a single opaque RAW at a confirmed manual grid, select **PSF color inverse (exp.)** or pass --reconstruct psf_core --psf-color-inverse --size WxH. This separate opt-in fits blur to the RAW and can estimate RGB not directly observed. It abstains on weak fit, large correction, exact data, transparency, unsupported size, or conflicting grid workflow. The regular PSF Core observed-color contract is unchanged. Inspect cell_reconstruction.frames[].color_inverse in report.json; this is not a universal sharpening filter. Input limit 5 MP and native grid up to 512 per axis / 150,000 cells. Not for animations yet.

## Development and contributions

SpriteWeft is developed with AI-assisted research, prototyping and implementation. Its methods are reviewed, measured and tested. As an evolving open-source project, it explores additional restoration and conversion tools alongside improvements to existing methods. Feedback and contributions are welcome.

Follow the creator on X: [@ogdouble_d](https://x.com/ogdouble_d).
