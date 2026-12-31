# AGENTS.md

## Start here

- **Operating SpriteWeft on artwork:** read [AGENT-QUICKSTART.md](AGENT-QUICKSTART.md), then [SKILL.md](SKILL.md). Follow [PRESETS-AND-AGENTS.md](docs/PRESETS-AND-AGENTS.md) and [REPORT-SCHEMA.json](docs/REPORT-SCHEMA.json).
- **Contributing to the code:** read the relevant guide and existing tests before changing engine behavior. Use Python 3.11 and the requirements in the quickstart. Keep changes focused and run `python -B -m unittest discover` and `python -m pip check` before delivery.

## Safety and quality

- SpriteWeft is a local restoration/conversion engine, not a generator or animator. Never overwrite source artwork or an existing output directory, and never upload an input without authorization.
- Diagnose unknown grids; respect confirmed master dimensions and frame placement. Stop on ambiguous or likely painterly results and report uncertainty.
- Use conservative flags first. Optional reconstruction, finishing and stabilization should respond to observed problems; experimental methods require explicit user approval and separate review.
- Verify output dimensions, transparency, colors, detail, outlines, and animation timing against the original. Preserve and deliver the report, native assets, and necessary previews.
- Do not make unrelated changes, silently switch defaults, or remove tests. Keep new outputs out of committed code; document behavior and add regression coverage for fixes.
- Software is [MIT-licensed](LICENSE). Demo images and animations are not covered by the software license; see [artwork notice](demos/ARTWORK-NOTICE.md) and [third-party notices](THIRD-PARTY.md).

