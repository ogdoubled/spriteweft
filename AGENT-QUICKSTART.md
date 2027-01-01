# Agent quickstart

Read this first when operating SpriteWeft on an input image. For detailed instructions, load [SKILL.md](SKILL.md) as an agent skill (or read it directly) and consult [the CLI contract](docs/PRESETS-AND-AGENTS.md). No image-generation API key is needed.

## 1. Prepare once

Use Python 3.11 (the RC5 clean Windows validation used 3.11.9). Run from the repository root; create a separate environment rather than modifying the system Python.

```powershell
python --version
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
.venv\Scripts\python.exe spriteweft.py --help
```

On Unix-like systems use `.venv/bin/python` instead. The examples below assume the environment is activated. The exact validated dependency set is in [requirements-tested.txt](requirements-tested.txt).

## 2. Diagnose the actual source

Keep the original unchanged; use a copy if other stages may edit the input. Inspect actual full-resolution file dimensions, transparency, intended pixel grid, frame layout, anchor and timing. Work offline with local files: never upload source artwork to another service without permission. Create a fresh output directory for every run.

```bash
python spriteweft.py input.png --preset inspect --json-stdout --lang en --out diagnosis
```

Read `report.json` (see [schema](docs/REPORT-SCHEMA.json)) and check `status`, `warnings`, `grid_search.confidence`, `shear_audit` and candidate dimensions. Use [grid recovery](docs/GRID-RECOVERY.md) when uncertain. Do not ship a guessed grid; ambiguous or likely painterly results require a reviewed candidate or confirmed native dimensions. Exact integer-grid sources need no extra restoration.

## 3. Recover conservatively

For a single transparent sprite with an unknown grid:

```bash
python spriteweft.py input.png --auto --alpha preserve --no-remove-white-bg --study --strict-exit --json-stdout --out restored
```

`--strict-exit` returns code 3 on ambiguous grid. For an approved master use `--size WxH` instead of `--auto`, with the actual width and height per frame (not the entire sheet). For already-native artwork, use `--export-only` instead; never resize merely to preview.

For a generated sheet with four columns and two rows, for example, diagnose each crop independently and then use its verified master dimensions:

```bash
python spriteweft.py sheet.png --layout 4x2 --auto --framewise --dry-run --strict-exit --out sheet-audit
python spriteweft.py sheet.png --layout 4x2 --size 128x128 --framewise --alpha preserve --no-remove-white-bg --frames --study --out sheet-native
```

The second command illustrates a **confirmed** 128×128 master, not a default size. Framewise recovery is explicitly selectable; seek consent for this experimental workflow where appropriate, or split and diagnose individual RAW crops without rescaling. With mismatched recovered native grids, preserve separate frames and reconcile placement and scale before repacking.

## 4. Choose additional tools only when the image needs them

- Blended internal edges: compare the conservative result with a separate run using `--deblend conservative`. See [Deblend](docs/DEBLEND.md).
- Sampling blur or mixed cell colors: compare an otherwise identical run with `--reconstruct psf_core`; see [PSF validation](docs/PSF-VALIDATION.md). RC6 fixes invisible RGB evidence in ordinary manual-size PSF Core for transparent sprites; no separate flag or configuration is required. See [transparency fix](docs/PSF-ALPHA-GUARD.md).
- Color flicker across an approved native cycle: choose one appropriate stabilization approach. For a chosen master, use `--export-only --master-stabilize` on the equal-size cycle, then inspect the [master RGB audit](docs/MASTER-COLOR-STABILIZATION.md). For general temporal palette/RGB stabilization consult [the animation guide](docs/GUIA-ANIMACAO.md). Do not indiscriminately stack stabilization passes.
- Experimental color inversion, motion consensus, shape changes and other opt-in methods require explicit user approval and a separate comparison. Do not claim the tool can recover information absent from the source.

Consult the [preset and agent contract](docs/PRESETS-AND-AGENTS.md) before applying presets; some opt into additional processing. Use conservative explicit flags for a baseline.

## 5. Verify and deliver

Compare the actual input and native output at matched zoom; inspect the native PNG and magnified study, grid alignment, outlines, tiny details, alpha, palette/color shifts, frame order, placement, duration, and flicker. Check `report.json.slot_size` and the actual PNG dimensions, not export magnification. Identify every changed or speculative reconstruction; re-run when needed. For an approved reusable master, record its verified cell dimensions and anchor in the project, as described in [SKILL.md](SKILL.md).

Deliver the native PNG/sheet, individual frames if requested, a preview, and `report.json` with the verified grid dimensions and any uncertainties. Do not overwrite source files, edit unrelated project assets, or run experimental methods without consent.

## Contributing to SpriteWeft

Using the CLI does not require editing the engine or running all developer tests. For a contribution, read [AGENTS.md](AGENTS.md), make changes on a separate branch, and run:

```bash
python -m pip check
python -B -m unittest discover
```

The [MIT license](LICENSE) covers software; demonstration artwork has separate [rights](demos/ARTWORK-NOTICE.md).

