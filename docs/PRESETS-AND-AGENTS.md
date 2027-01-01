# Presets, Automation & Agent Contract (`0.9.0-rc.6`)

[English](#english) · [Português (Brasil)](#português-brasil)

## English

SpriteWeft exposes a single deterministic CLI (`spriteweft.py`) designed for both humans and autonomous agents. It never modifies the source file, never overwrites an existing output directory, and validates results via `report.json` matching [REPORT-SCHEMA.json](REPORT-SCHEMA.json).

### Safe presets (`--preset`)

Presets fill in sensible defaults without overriding any explicit flag you pass:

| Preset | Default behavior | When to use |
|---|---|---|
| `inspect` | `--diagnose` only (no images written) | First look at an unknown image or sheet |
| `exact` | `--auto --alpha preserve --no-remove-white-bg --study` | Suspected exact integer Nearest Neighbor upscale |
| `sprite` | `--auto --quality --alpha preserve --no-remove-white-bg --deblend conservative --study --study-compare-nn` | Isolated sprite or character RAW |
| `scene` | Same safe flags as `sprite` (compare `Off` vs `conservative` on textured scenes) | Environments, rooms, tilesets, props |
| `anim-cycle` | `--auto-animation --alpha area --loop --study` | Looping multi-frame animation cycles |

### Machine-readable agent contract

```bash
python spriteweft.py input.png --preset inspect --json-stdout --lang en --out diag
python spriteweft.py input.png --preset sprite --dry-run --json-stdout --strict-exit --out check
python spriteweft.py input.png --preset sprite --json-stdout --strict-exit --out result
```

- `--json-stdout`: suppresses human progress text on stdout and prints a single JSON summary line (`schema_version`, `status`, `error_code`, `out`, `mode`, `slot_size`, `confidence`, `warnings`, `recommended_next_step`).
- `--dry-run`: computes grid detection, confidence, shear audit, and warnings into `report.json` without writing PNGs or loops.
- `--strict-exit`: exits with status code **`3`** whenever grid periodicity is ambiguous (`status == "ambiguous_grid"`), so automated pipelines halt safely instead of silently shipping a guessed grid.
- `--lang {pt-BR,en}`: selects the language for CLI summaries.

### Grid confidence taxonomy (`grid_search.confidence`)

| Value | Meaning | Recommended action |
|---|---|---|
| `exact_lossless` | 100% uniform integer blocks (`outlier_edges == 0`) | Keep Nearest Neighbor (`exact_grid_nn_sufficient` warning); do not alter art |
| `exact_noisy` | Integer blocks matching >= 99.2% of transitions (stray border/JPEG pixel) | Compare NN vs unified `medoid` / `psf_core` |
| `periodic_strong` | High periodicity & coverage on both axes | Safe to proceed with visual check at 800% |
| `periodic_moderate` | Usable periodicity with lower contrast or coverage | Inspect 800% comparison vs NN before accepting |
| `regional_irregular` | Local phase drift corrected per band | Review edges and `--shear_audit` risk |
| `likely_painterly` | Very weak grid periodicity | Verify the source is true pixel art or supply explicit `--size WxH` |
| `ambiguous` | Competing or weak grid hypotheses | Review candidates and rerun with explicit `--size WxH` |

### Opt-in experimental flags

All experimental switches default to **Off** (or `medoid` for `--reconstruct`):

- `--reconstruct {medoid,psf_core,inverse_arb,luma_chroma}`: cell estimator on native recovery. `medoid` is the unified default; `psf_core` (flatness-weighted interior medoid) avoids blurred seams and JPEG ringing; `inverse_arb` adds bimodal seam arbitration and compact subcell peak rescue; `luma_chroma` uses sharp OKLab Luma to guide Chroma selection against JPEG `4:2:0` bleed.
- `--confidence-map`: writes `confidence-map.png` (green = exact/flat, cyan = subcell detail, yellow = clear bimodal/chroma-guided seam, red = ambiguous seam) when using `psf_core`, `inverse_arb`, or `luma_chroma`.
- `--remove-fake-checker`: detects and border-flood removes synthetic painted gray/white transparency checkerboards (protects interior white/gray art).
- `--ridge-outlines`: reinforces continuous melted dark outlines from high-res luma valleys using observed dark RAW pixels only.
- `--debloat {soft,strong}`: collapses near-duplicate OKLab micro-shades (best for flat/JPEG-bloated sprites; **caution on soft-shaded animations**, where `soft`/`strong` can posterize gradients and raise frame flicker).
- `--deformable-grid`: fits a regularized 2D local phase field to handle rubber-sheet warp.
- `--protect-manual-aa`: protects crisp 1–2 px deliberate staircase-corner AA midtones during `--deblend`.
- `--abstract-pixel-art WxH --abstract-colors N`: explicit **stylized abstraction** for `likely_painterly` illustrations (labeled `mode: "stylized-abstraction"`, never confused with faithful grid recovery).
- Automatic read-only audits inside `--diagnose`: `mixel_audit` (`mixel_risk`) and `pixel_craft_audit` (`palette_bloat_ratio`, `orphan_noise_count`, `outline_doubles_count`, `slope_jaggies_proxy`, `banding_aligned_pairs`).
- `--key-color {#RRGGBB|auto-border}`: border-flooded solid chroma-key removal with 1px spill suppression (mutually exclusive with `--remove-white-bg`).
- `--loop`: enables cyclic seam stabilization (`last -> first`) in `geometry_temporal`, `internal_deblend`, and `animation_metrics`.
- `--master-frame N` / `--search-radius RXxRY`: configure `--master-stabilize` anchor frame (1-based) and motion search radius (e.g. `8x2` for horizontal dashes).
- `--diagonal-rims`: optional diagonal double-rim thinning inside `--refine-shapes`.
- `--deblend-motion`: optional **bidirectional-verified** (`A↔B`) 3x3 motion-compensated consensus inside `--deblend`.
- `--keep-rgba`: keep RGBA output mode even when every pixel is opaque.
- `--study-compare-nn`: writes `comparison-nn-800.png` (`NN | Result | DiffMask`) centered on the densest change window.

---

## Português (Brasil)

O SpriteWeft expõe uma única CLI determinística (`spriteweft.py`) pensada tanto para uso humano quanto para agentes autônomos. Ela nunca altera o arquivo de origem, nunca sobrescreve uma pasta de saída existente e valida cada execução via `report.json` conforme [REPORT-SCHEMA.json](REPORT-SCHEMA.json).

### Perfis seguros (`--preset`)

Perfis preenchem padrões seguros sem sobrescrever nenhuma flag explícita:

| Perfil | Comportamento padrão | Quando usar |
|---|---|---|
| `inspect` | Apenas `--diagnose` (não grava imagens) | Primeira inspeção de imagem ou spritesheet desconhecido |
| `exact` | `--auto --alpha preserve --no-remove-white-bg --study` | Ampliação inteira exata (Nearest Neighbor) |
| `sprite` | `--auto --quality --alpha preserve --no-remove-white-bg --deblend conservative --study --study-compare-nn` | Sprite ou personagem RAW isolado |
| `scene` | Mesmas flags seguras de `sprite` (compare `Desligado` vs `conservative` em cenários texturizados) | Cenários, salas, tilesets e props |
| `anim-cycle` | `--auto-animation --alpha area --loop --study` | Ciclos de animação em loop |

### Contrato legível por agentes

```bash
python spriteweft.py entrada.png --preset inspect --json-stdout --lang pt-BR --out diag
python spriteweft.py entrada.png --preset sprite --dry-run --json-stdout --strict-exit --out check
python spriteweft.py entrada.png --preset sprite --json-stdout --strict-exit --out resultado
```

- `--json-stdout`: suprime mensagens de progresso humanas no stdout e imprime uma única linha JSON resumida.
- `--dry-run`: calcula grade, confiança, auditoria de cisalhamento e avisos no `report.json` sem exportar PNGs ou loops.
- `--strict-exit`: encerra com código **`3`** quando a grade é ambígua (`status == "ambiguous_grid"`).
- `--lang {pt-BR,en}`: define o idioma do resumo na linha de comando.

### Taxonomia de confiança (`grid_search.confidence`)

- `exact_lossless`: blocos inteiros 100% uniformes — Nearest Neighbor já é sem perda (`exact_grid_nn_sufficient`).
- `exact_noisy`: grade inteira com >= 99,2% das transições alinhadas (ruído isolado/JPEG).
- `periodic_strong` / `periodic_moderate`: periodicidade forte ou moderada nos dois eixos (sempre valide visualmente em 800%).
- `regional_irregular`: variação local de fase corrigida por faixas.
- `likely_painterly`: sinal periódico muito fraco — confirme se é pixel art ou informe `--size LxA`.
- `ambiguous`: hipóteses conflitantes ou fracas — compare candidatos e informe `--size LxA`.

### Flags experimentais opt-in

Todas começam **desligadas** (ou `medoid` em `--reconstruct`): `--reconstruct {medoid,psf_core,inverse_arb,luma_chroma}`, `--confidence-map`, `--key-color`, `--remove-fake-checker`, `--ridge-outlines`, `--debloat {soft,strong}`, `--deformable-grid`, `--protect-manual-aa`, `--abstract-pixel-art WxH --abstract-colors N`, `--loop`, `--master-frame`, `--search-radius`, `--diagonal-rims`, `--deblend-motion`, `--keep-rgba` e `--study-compare-nn`.


### PSF Core transparency fix (RC6)

Ordinary manual-size PSF Core now internally ignores RGB evidence from fully transparent texels, while preserving alpha coverage. No new flag is needed. Adaptive, framewise, deformable and Color Inverse routes remain unchanged. See [transparency fix](PSF-ALPHA-GUARD.md).

### Guided PSF phase (RC4)

For manual `--size` + `--reconstruct psf_core`, conservative automatic sub-cell phase is enabled unless adaptive alignment already handled the grid. One shared phase is used for animation, and weak or conflicting axes abstain. Use `--psf-phase zero` for legacy fixed-origin comparison. Inspect `report.json → cell_reconstruction.guided_phase` for measured signal, coverage, applied offsets and abstentions. No change to target dimensions; not an automatic grid-size detector.


### Experimental PSF color inversion (RC5)

For a single opaque RAW at a confirmed manual grid, select **PSF color inverse (exp.)** or pass --reconstruct psf_core --psf-color-inverse --size WxH. This separate opt-in fits blur to the RAW and can estimate RGB not directly observed. It abstains on weak fit, large correction, exact data, transparency, unsupported size, or conflicting grid workflow. The regular PSF Core observed-color contract is unchanged. Inspect cell_reconstruction.frames[].color_inverse in report.json; this is not a universal sharpening filter. Input limit 5 MP and native grid up to 512 per axis / 150,000 cells. Not for animations yet.
