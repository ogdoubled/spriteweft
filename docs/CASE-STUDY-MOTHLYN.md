# Optional case study — Mothlyn walking

An example of master-referenced color stabilization on a detailed character with a native 300×400 grid. Eight frames in a 4×2 native atlas, 100 ms per frame.

The source had 106,138 distinct opaque RGB values. In the approved experimental E comparison, the master-referenced result retained 67,693 and the matched-interior mean color-distance score fell from 1.048 to 0.538 (about 49% lower). The full native alpha arrays and first frame were unchanged, and SpriteWeft 0.8.2 reproduced the approved result exactly.

This is one example, not a default pixel resolution or a guarantee on other artwork. The package contains presentation comparisons only, not the original game-ready character artwork.

In 0.8.3 the complete raw APNG of all eight original 1752×2336 RGBA frames (32,742,912 decoded pixels) was verified against the original PNGs. A single native conversion and Master RGB pass preserved the first 300×400 frame and all alpha values versus separate conversion, and produced the same opaque RGB values as the approved experimental E result. The difference was only pre-existing detached alpha specks removed in the earlier separate workflow.

See the [original grid diagnosis](GRID-RECOVERY.md) and [demonstration gallery](DEMONSTRATIONS.md).
