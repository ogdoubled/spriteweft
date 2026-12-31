# Deblend | Desmesclar bordas

## English
Deblend is an optional native-pixel finishing pass. It identifies narrow mixed-color transitions (including linear-RGB blends and perceptually distinct low-contrast material boundaries) between locally supported opaque color regions or thin dark outlines, snapping each pixel to an observed neighboring RGB color in the same frame. It does not redraw the art, reduce the global palette, invent colors, resize, or change the alpha channel.

- **Off** (default): unchanged SpriteWeft behavior.
- **Conservative**: higher contrast and stability requirements, protects uniform straight 1px midtone bevels and thin bright highlights/moldings, requires connected edge support. Recommended starting point.
- **Strong**: looser thresholds for heavier internal AA; inspect fine highlights, thin moldings, textiles, cast shadows, intentional AA, and gradients closely.

### What the experimental engine adds
- **Symmetric tangent & cross-axis curve connectivity**: fixes the earlier tangent-direction asymmetry on opposite diagonal slopes and keeps curved arches and 2:1 steps connected across normal axes.
- **Asymmetric narrow spans `(1,2)` / `(2,1)` / `(2,2)`**: resolves 2px blur bands directly against cleaner flat plateaus instead of snapping to a still-blended neighbor, while tightening backing checks on wide spans to avoid biting into mottled cast shadows.
- **Perceptual contrast + linear-RGB collinearity**: detects similar-color internal material seams via OKLab ΔE and catches high-contrast blends computed in linear light.
- **Anti-gradient, anti-dither, and thin-highlight guards**: rejects sustained monotonic shading ramps (including steep ramps), checkerboards, Bayer dithering, 1px alternating stripes, and bright 1px highlights/moldings, while still sharpening fringes next to continuous dark outlines.
- **Contour-aware refinement**: applies ambiguity-weighted tangent relaxation, normal-direction monotonicity checks, and strictly near-50% orphan/L-corner cleanup without flipping strong curve steps.
- **Stationary temporal stabilization (+ optional `--loop`, `--protect-manual-aa`, and bidirectional `--deblend-motion`)**: across multi-frame animations, groups contiguous stationary pixels into anchored runs to reduce threshold popping and near-50% A↔B flicker while leaving moving edges and 1-frame glints untouched. `--loop` aligns the closing seam (`last -> first`). `--protect-manual-aa` guards crisp 1–2 px staircase-corner midtones. Opt-in `--deblend-motion` uses bidirectional-verified (`A↔B`) 3×3 patch consensus strictly on ambiguous moving pixels. Every RGB value still comes exclusively from its own frame's observed opaque pixels.
- **High-change warning**: `report.json` emits `high_change_ratio` when Deblend alters more than 15% of opaque pixels in a frame.

- **Intermediate-tone contour protection (RC2)**: vetoes a large, uncertain snap when the original intermediate tone is locally supported and the proposed endpoint has no direct orthogonal source support. Rechecks after temporal consensus. The report's per-frame `midtone_protected` count records vetoed edits, not guaranteed artistic defects.

- **Tonal structure guard (RC3, Conservative)**: protects supported tonal strips and multi-tone junctions only when a 5x5 source neighborhood provides evidence against a simple planar two-color blur. Separate chromatic edges and the Strong profile retain their existing behavior. The guard is heuristic and may preserve ambiguous blur rather than risk erasing authored detail.

### Known limitations
- Pure observed-color snapping cannot unblur a 1px dark outline whose center pixel was already diluted (it restores surrounding fringes, not missing darker ink).
- A strictly uniform straight 1px midtone bevel is locally identical to a 0.5px-shifted blurred H/V edge; Conservative preserves uniform bevels, whereas Strong snaps them.
- In animations where adjacent pixels shift by > 1px between frames (e.g., head-bob or swinging hair), the default 3×3 stationarity check intentionally disables temporal consensus there to avoid ghosting; opt-in `--deblend-motion` only stabilizes unambiguous gradient-matched moving patches within a 3px radius.
- Dense mottled textures (e.g., heavy cast shadows over rough plaster) can still receive occasional snaps in Strong mode.
- The report counts changed opaque RGB pixels and temporal/contour adjustments per frame; it does not certify artistic quality.

Desktop: open your source, confirm native frame dimensions, select **Finish → Deblend edges**, choose Conservative, and update preview. Compare at the same zoom with Off; only use Strong if it improves the art. For an already-native PNG, choose Keep resolution. For animated input, inspect the entire cycle for color flicker. Deblend runs on each frame at native size before any further temporal palette or export processing. No transparency changes occur in the Deblend pass. Do not combine with Smooth lines (opposite goals) or By master (RGB), which protects the approved master.

```bash
python spriteweft.py raw.png --size 300x400 --alpha preserve --no-remove-white-bg --quality --deblend conservative --study --out crisp
python spriteweft.py native.png --export-only --deblend strong --study --out crisp-strong
```

## Português (Brasil)
O Deblend é um acabamento opcional aplicado na grade nativa. Detecta transições estreitas de cores misturadas (inclusive misturas em RGB linear e fronteiras entre materiais de cores semelhantes) entre regiões opacas com suporte local ou contornos escuros finos, escolhendo uma cor RGB vizinha já observada no mesmo quadro. Não redesenha, não reduz a paleta global, não inventa cores, não altera dimensões e não modifica o alfa.

- **Desligado** (padrão): preserva o funcionamento anterior.
- **Conservador**: exige mais contraste, estabilidade e continuidade da borda, e protege chanfros retos uniformes de 1 px e brilhos/frisos finos claros. Ponto de partida recomendado.
- **Forte**: limiares mais permissivos para suavização interna mais forte; revise brilhos finos, frisos, tecidos, sombras projetadas, suavização intencional e gradientes.

### Melhorias nesta versão experimental
- **Simetria tangencial e conectividade entre eixos**: corrige a assimetria anterior entre inclinações diagonais opostas e mantém arcos curvos e degraus 2:1 conectados entre direções normais diferentes.
- **Janelas estreitas assimétricas `(1,2)` / `(2,1)` / `(2,2)`**: resolve faixas borradas de 2 px diretamente contra platôs puros, sem encostar em vizinhos ainda misturados, com checagem mais rígida em sombras texturizadas.
- **Contraste perceptual + colinearidade em RGB linear**: detecta fronteiras entre materiais parecidos usando OKLab ΔE e recupera misturas de alto contraste feitas em luz linear.
- **Guardas contra gradientes, dithering e brilhos finos**: rejeita rampas monotônicas contínuas (mesmo íngremes), xadrez, Bayer, listras alternadas de 1 px e frisos/brilhos finos claros, enquanto ainda limpa franjas ao lado de contornos escuros contínuos.
- **Refinamento espacial de contorno**: usa relaxação tangencial ponderada pela ambiguidade, monotonicidade na normal e limpeza de órfãos/cantos em `L` apenas perto de 50%, sem deformar curvas legítimas.
- **Estabilização temporal estacionária (+ `--loop`, `--protect-manual-aa` e `--deblend-motion` bidirecional opcionais)**: em animações, agrupa pixels estacionários em segmentos ancorados para reduzir liga/desliga no limiar e oscilação A↔B perto de 50%, preservando bordas em movimento e brilhos de 1 quadro. `--loop` fecha a emenda (`último -> primeiro`), `--protect-manual-aa` protege AA manual curto (1–2 px nos cantos) e `--deblend-motion` usa consenso 3×3 com checagem reversa `A↔B` apenas em bordas móveis ambíguas. Cada cor RGB continua vindo exclusivamente de pixels opacos observados no próprio quadro.
- **Aviso de alta taxa de edição**: o `report.json` emite `high_change_ratio` quando o Deblend altera mais de 15% dos pixels opacos de um quadro.

- **Proteção de tons intermediários no contorno (RC2)**: impede uma troca forte e ambígua quando a cor original tem apoio local e a cor proposta não possui apoio ortogonal direto no original. Revalida após consenso temporal. O campo por quadro `midtone_protected` contabiliza edições vetadas, não defeitos artísticos comprovados.

- **Proteção de estrutura tonal (RC3, Conservador)**: protege faixas tonais apoiadas e junções de múltiplas cores quando a vizinhança 5x5 apresenta evidência contra um desfoque planar simples de duas cores. Bordas cromáticas distintas e modo Forte mantêm o comportamento anterior. É uma heurística e pode preservar um desfoque ambíguo para evitar apagar detalhes reais.

### Limitações conhecidas
- Trocar apenas para cores observadas não consegue recuperar a escuridão perdida do miolo de um contorno fino de 1 px já borrado (restaura as franjas ao redor, sem inventar tinta).
- Um chanfro reto uniforme de 1 px em tom médio é localmente idêntico a uma borda H/V deslocada em 0,5 px e borrada; o modo Conservador preserva chanfros uniformes, enquanto o Forte os encaixa.
- Em animações onde a vizinhança 3×3 se move entre quadros (ex.: cabelo ou cabeça balançando), a verificação estacionária padrão desativa o consenso temporal naquele local de propósito para evitar fantasmas; o opt-in `--deblend-motion` atua apenas em patches com gradiente forte e raio de 3 px.
- Texturas muito mosqueadas (ex.: sombras projetadas sobre reboco áspero) ainda podem sofrer ajustes ocasionais no modo Forte.
- O relatório registra pixels opacos alterados e ajustes temporais/de contorno por quadro, mas não certifica a qualidade artística.

Na interface, abra o original, confirme o tamanho nativo e escolha **Acabamento → Desmesclar → Conservador**. Atualize a prévia, compare ao mesmo zoom com Desligado e só use Forte se melhorar. Se já estiver na grade nativa, use Manter resolução. Na animação, confira todo o ciclo. O passe roda antes de outros tratamentos temporais e da ampliação. Não combine com Suavizar linhas (objetivo oposto) nem Por mestre (RGB), que protege o mestre aprovado.

Os comandos acima também servem para uso por agentes; substitua o tamanho pelo da sua arte.
