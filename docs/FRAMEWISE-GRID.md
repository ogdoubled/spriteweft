

## Per-frame grid detection (experimental)

A generated spritesheet may contain multiple sampling lattices, even when all cells look equal. In the desktop **Method** field choose **Detect grid independently** to infer each crop separately, or **Size per frame + local alignment** to keep an already verified native cell size while measuring a different phase for each crop. Set **Layout C × R** when known; Auto only accepts reliable regular gutters. No shared-grid fallback: unresolved crops produce a per-frame diagnostic instead of an unverified atlas. The **report.json** records source rectangles, detected size, pitch, phase, confidence and candidates. Individual PNG files are included. If native sizes differ, the sheet stores them in centered transparent padded slots, not resized pixels; reconcile animation size and origin before temporal stabilization.

Agent workflow:
```powershell
python spriteweft.py RAW.png --layout 2x2 --auto --framewise --dry-run --out grid-audit
python spriteweft.py RAW.png --layout 2x2 --size 128x128 --framewise --reconstruct psf_core --alpha center --no-remove-white-bg --out native-frames
```
Replace 128×128 with the **verified** master size; inspect each crop first. Add `--frames` if using an older version; this mode exports them automatically. Keep the source untouched and stabilize animation colors only after compatible native frames are approved. No unrequested shape edits or rescaling. This is opt-in in the app, recommended by the agent skill for every multi-frame RAW.


## Detecção de grade quadro a quadro (experimental)

Uma spritesheet gerada pode conter grades diferentes, mesmo quando os quadros parecem iguais. Em **Método**, escolha **Detectar grade quadro a quadro** para detectar cada recorte separadamente, ou **Tamanho fixo + alinhamento por quadro** para manter uma resolução nativa já verificada e detectar o deslocamento individual da grade. Informe **Grade C × L** quando conhecida; Automático só aceita divisões com margens confiáveis. Não há retorno silencioso a uma grade compartilhada: quadros incertos geram diagnóstico, não um atlas não verificado. O **report.json** registra recortes da fonte, tamanho detectado, passo, fase, confiança e candidatos por quadro. PNGs individuais são exportados automaticamente. Quadros com grades nativas diferentes recebem margens transparentes somente para armazenamento no atlas, sem redimensionamento; reconcilie o tamanho e a origem antes de estabilizar a animação.

Fluxo para agentes:
```powershell
python spriteweft.py RAW.png --layout 2x2 --auto --framewise --dry-run --out auditoria-grade
python spriteweft.py RAW.png --layout 2x2 --size 128x128 --framewise --reconstruct psf_core --alpha center --no-remove-white-bg --out quadros-nativos
```
Substitua 128×128 pela grade **verificada** do mestre. Confira cada quadro antes de montar o loop. Preserve o RAW e aplique estabilidade cromática somente depois que as grades nativas estiverem compatíveis. O modo permanece opcional na interface, mas é a regra para agentes que convertam spritesheets RAW.
