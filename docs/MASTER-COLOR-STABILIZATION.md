# How to stabilize animation colors in SpriteWeft

SpriteWeft cleans unintended color flicker in an existing pixel-art animation. It does not generate the animation or choose its poses for you. This guide applies to any character, creature, effect, or object whose colors should remain consistent during movement.

## 1. Before opening SpriteWeft

1. Create the animation in your preferred drawing, rendering, or generation tool. Approve its design, poses, and movement first.
2. Choose a representative, approved frame as the **master**. This is the frame whose colors and details you want to preserve. Place it first in the cycle.
3. Use the same native pixel-grid dimensions, camera, scale, and transparent cell margins throughout the animation. Determine the grid from the master, not from an arbitrary standard resolution. A rectangular cell is fine.
4. Save the source images. Assemble the ordered frames into a regular PNG spritesheet (all cells the same size), or export a lossless animated WebP/APNG with the original timings. Do not bake a checkerboard or background into transparent art.

If you generated high-resolution images with irregular pixel blocks, first recover the master’s native grid with SpriteWeft and convert each subsequent frame at the same width and height. Review the extracted frames, then assemble that native atlas. See [master-first sprite workflow](MASTER-FIRST-WORKFLOW.md). This prevents the color pass from disguising a wrong grid or inconsistent frame size.

## 2. Stabilize with the desktop interface

Open SpriteWeft and follow the steps below. The release UI labels are in English; older Portuguese guides have a [control glossary](UI-GLOSSARY.md).

| Step | Control | What to choose |
| --- | --- | --- |
| 1 | **Open PNG, JPEG, GIF or WebP** | Import the complete native spritesheet or lossless animated file. |
| 2 | **Layout C × R** (Columns × Rows) | Enter the actual atlas layout. For example, eight frames arranged in four columns and two rows use `4x2`; use your own layout. An animated file already supplies its frame sequence. |
| 3 | **Method** | **Keep resolution** when your art is already native. This avoids a second conversion. |
| 4 | **Colors** | **Original colors**. |
| 5 | **Quality → Color stability** | Select **By master (RGB)** (Master-referenced RGB). This uses the first frame's colors and matching information from adjacent frames. |
| 6 | **Finish** | Leave **Group tones** and **Smooth lines** disabled. Master RGB already includes conservative grain reduction and temporal RGB stabilization, so don't stack another color pass. |
| 7 | **Time (ms)** / **Loop** | Use the animation's intended timing; specify it for a static sheet. Choose **WebP only** for a full-color, lossless animated preview. |
| 8 | **Update preview** / **Play** | Update and play the preview. Move the comparison divider; zoom into outlines and textured material. |
| 9 | **Save result** | Save to a new output folder. Keep the native PNG at 1×; an 800% study is for inspection, not the master asset. |

For raw high-resolution animation frames in a regular grid, you can also select **Size per frame**, enter the verified native cell width × height, and select **By master (RGB)**. Conversion then precedes stabilization. For the best control, use two stages: confirm the native grid and the animation's shape first, then stabilize through **Keep resolution**.

## 3. Review before exporting

- The character or object must keep the same silhouette, poses, movement, placement, and alpha after the color-only pass.
- The first native frame remains exactly preserved.
- Look for accidental flicker in the same material as it moves: hair, clothing, metal, skin, wing patterns, etc. Also verify genuine intentional shading changes and effects are not flattened.
- Use the lossless animated WebP or native PNGs when judging color fidelity. GIF previews have a 256-color palette limit and can conceal or introduce color variation.

If the result does not improve the animation, compare the original, **Palette v2** (the shared palette), and **By master (RGB)** rather than repeatedly applying filters. A major change of lighting, object identity, or pose cannot be solved by color stabilization alone. Correct the original art first.

## 4. Agent and command-line workflow

When the user wants an autonomous workflow, use the original source, recover and approve the master grid, preserve the native frames, and assemble the sequence first. Apply the stabilizer to the **entire animation**, not to each frame separately.

Example only: an eight-frame, 4×2 native sheet at 100 ms per frame.

```bash
python spriteweft.py native-atlas.png --layout 4x2 --export-only --master-stabilize --frames --frame-ms 100 --webp-only --out stabilized
```

Replace `4x2` and `100` with the actual layout and timing. For varying times, use `--durations` with a comma-separated list. For an appropriate animated WebP/APNG, valid source timing is read automatically. Keep a new output directory.

The output report contains `master_stabilization`, including the number of matched and changed pixels and master/alpha invariants. Check it and compare the native PNG and animated preview. Do not apply the pass a second time to the stabilized result. Do not combine the mode with other temporal palette, color reduction, micrograin, color simplification, or antialiasing passes.

## Technical notes

Master RGB uses conservative grain cleanup, local RGB matching between nearby frames, and confidence-based correspondence of opaque interior patches to the first approved frame. It does not move pixels or modify alpha; the first native RGBA frame and non-opaque pixels remain unchanged. It takes observed colors from the sequence rather than imposing a fixed number of colors.

It requires at least two equal-sized native frames and supports a maximum of 2.5 million native pixels across a cycle. Results depend on the source; this mode reduces supported color variation, not all possible flicker.

For an optional measured example, see [Mothlyn case study](CASE-STUDY-MOTHLYN.md).

## Direct raw animation workflow

Pack the untouched original PNG frames into a lossless APNG (.png) or WebP, with the original resolution, alpha and frame times. Avoid GIF as input when the source exceeds 256 colors. SpriteWeft 0.8.3 supports up to 40 MP of decoded animated input; large inputs wait for the native grid selection rather than eagerly converting. Choose Size per frame, the verified master dimensions, Preserve alpha, and Master RGB; disable optional shape passes for the first comparison. Update preview: the engine converts every frame and then stabilizes the native result in one pass, without an intermediate export/import.
