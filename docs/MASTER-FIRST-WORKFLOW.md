# Master-first sprite workflow

**A repeatable way to keep pixel art consistent across an animation.**

This workflow was validated while developing Mothlyn, an original high-detail game sprite. It separates art direction and animation generation from SpriteWeft's grid recovery. You do not need a specific rig tool to use SpriteWeft; a rig or pose guide is an optional reference for the image-generation stage.

## Recommended generation source (optional)

Use any image generator or draw frames yourself. Our current preference is Nano Banana 3 (NB3), based on shape, pose and grid fidelity in our own character tests. This is optional; SpriteWeft does not depend on NB3. Inspect the RAW output and use another model if it performs better for your art.

## 1. Approve a character WIP

Create a design study. Resolve the silhouette, palette, costume, proportions and important asymmetric details before generating motion. The design study is a reference, not the production sprite.

## 2. Approve and recover the master sprite

Generate one full-body frame in the intended game camera and pixel-art style. Keep the original high-resolution PNG. Examine candidate native grids with SpriteWeft (Auto/diagnose or known grid dimensions). Select the resolution that preserves the actual pixel clusters, edges, transparency and details; it can be rectangular. Save the approved native PNG and its report.

In Mothlyn's case the approved native frame is **300×400 pixels**, including its transparent margins. This is the master cell size, not a universal preset. The final south walking example had original frames measuring 1752×2336, while all eight converted frames measured 300×400.

## 3. Lock the master grid

Use the approved master as a reference for identity and pixel style. Establish:

- Native cell width × height, pixel grid, camera and direction.
- Body scale, position and anchor within the cell, with transparent margins.
- Color detail, silhouette, transparency and physical identity.

Approve a base frame for each new direction before animating that direction. For a walk or attack, the pose can change from idle; the camera, world scale, identity and grid should not. Do not force feet onto an identical bottom row when the rig intentionally moves them.

For agent-assisted work, make the grid lock persistent: save `MASTER-GRID.md` alongside the approved master and its `report.json` and state the exact cell size to the user. Every later prompt must use this recorded size and aspect ratio. See [the required master grid handoff](GRID-RECOVERY.md#required-agent-handoff-master-grid-lock). If later frames look blurred, troubleshoot sampling without changing the master grid.

## 4. Generate the following frames

If you use a generator, give it the approved master/reference and a pose guide that specifies only motion and placement. For a detailed character, generate one frame at a time with the full output canvas. In our Mothlyn south walking test, maintaining the same generation conversation and attaching only each new pose rig after approving the first reference helped preserve the character's identity. That is a tested workflow, not a guarantee for every image model.

Example prompt template (substitute your own character and native cell size):

```text
Render exactly ONE [DIRECTION] [ANIMATION] frame [FRAME ID] in crisp
isometric/orthographic pixel art, using the approved character master
for exact identity, costume, anatomy, palette and pixel style.

The attached pose guide is for pose, orientation, body movement,
camera, placement and spacing only. Do not copy the guide's colors.
Follow this specific motion phase: [describe the motion and limbs].
Preserve the same native [WIDTH]×[HEIGHT] cell grid, square pixels,
body scale, fixed camera and placement. Follow the pose guide,
not the previous frame's position. Do not recenter or rescale.

One full sprite, isolated on transparency if supported.
Use high-resolution output in the native cell's aspect ratio.
No extra frames, labels, grids, backgrounds, shadows or blur.
```

For Mothlyn: `300×400` and 3:4 aspect ratio. Requesting a 2K output does not change the intended native pixel grid. The generator may still drift; check each raw image and regenerate an incorrect pose or design instead of relying on conversion to repair it.

## 5. Convert each raw frame using the master size

**Desktop interface:** open the original PNG, select **Size per frame**, enter the approved width and height, and set alpha to **Preserve** when the original is transparent. Leave colors at **Original colors** for unrestricted color. Compare the preview using the draggable divider. If optional refinements visibly degrade a detail, turn them off and compare again. Save the native result; 800% is for inspection.

**CLI:** repeat separately for each original PNG using the same size and a fresh output folder:

```bash
python spriteweft.py frame-01.png --size 300x400 --alpha preserve --no-remove-white-bg --frames --out frame-01-native
python spriteweft.py frame-02.png --size 300x400 --alpha preserve --no-remove-white-bg --frames --out frame-02-native
```

The 300×400 example is Mothlyn's grid; replace it with your own approved master cell. The conversion should not arbitrarily reduce the sprite to 96×96 or another standard size.

Inspect the pixel grid phase/outline and alpha edges. If one frame has a double or blurred outline, compare its raw source and alternative sampling before accepting it. Optional palette or shape refinement must be evaluated separately; it should not erase genuine movement or detail. Preserve each raw input.

## 6. Assemble and inspect the animation

Assemble the converted PNGs in frame order in equal-sized cells, without resampling the individual native PNGs. Use your editor or atlas-building tool. Mothlyn's accepted south walking cycle used eight frames, 300×400 per frame, an atlas of 1200×800 (4×2), and 100 ms per frame. These are example values, not mandatory animation settings.

With a native atlas assembled, export without re-converting:

```bash
python spriteweft.py atlas.png --layout 4x2 --export-only --frame-ms 100 --lossless-loop --out preview
```

Add `--study` for an 800% nearest-neighbor inspection copy where export size permits it. Native RGBA PNGs remain the production assets. Prefer lossless WebP when the animation requires full color and transparency; GIF is a shareable preview with a limited palette.

For color flicker after approving motion and grid, follow [master-referenced color stabilization](MASTER-COLOR-STABILIZATION.md).

Review the loop: consistent grid, face, palette, body orientation, anatomical limbs, anchoring, intended vertical movement, secondary motion and transition between the last and first frames. Do not alter approved sprite poses by manual warping just to conceal a generation error; correct the source or pose guide instead.

## What SpriteWeft is responsible for

SpriteWeft recovers or converts the pixel grid, controls alpha and optional detail/color refinement, and exports reproducible asset previews. The WIP, pose guide, generation of new frames and artistic approval are upstream work. A separate rig workflow can complement this later, but it is not required to run SpriteWeft.

For the measured method behind selecting the master cell size, see [grid recovery](GRID-RECOVERY.md).
