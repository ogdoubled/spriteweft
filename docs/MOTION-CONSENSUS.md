# Motion consensus (RGB) — experimental

This optional color-only mode stabilizes frame-to-frame tone changes across matching moving pixels. It matches original RGBA patches in both directions, links reciprocal matches into tracks with at most one pixel per frame, and selects one observed RGB tone per confident track. The original alpha and native coordinates remain identical. No palette cap or interpolation. When no external master is selected, the designated frame remains byte-for-byte intact.

## UI
Import the native animation, select **Keep resolution**, choose **Quality → Color stability → Motion consensus (RGB)**. Optionally choose an approved native PNG master of exactly the frame size (not a 2K raw). Keep original colors and turn off Deblend/Group tones/Smooth lines. Write a separate result; compare the animated lossless WebP. Time and layout remain configurable. This mode automatically omits optional shape/edge alterations from its command.

## CLI / agent
\`\`\`sh
python spriteweft.py native.png --layout 2x2 --export-only --motion-consensus --loop --reference-master-file master-native.png --frames --frame-ms 170 --webp-only --out motion-result
\`\`\`
Omit the external reference to lock the first frame; use \`--master-frame N\` for another. Inspect the report's \`motion_consensus\` block. Keep existing master grid (e.g. Bastion 128×128). Do not stack color or shape passes. Use only on unwanted flicker, not intentional VFX, lighting changes, or transitions. The correspondence is approximate and may incorrectly lock subtle intentional gradients; compare details and motion. Limits: 2–32 frames, 2 million native pixels across frames; long clips match nearby phases only. The original art and previous builds are not modified.

PT-BR: importe a animação nativa, selecione **Manter resolução**, **Qualidade → Estab. de cores → Consenso por movimento (RGB)**. Escolha opcionalmente um PNG mestre já nativo e do mesmo tamanho. Mantenha cores originais, sem Deblend nem outras alterações. Compare em WebP sem perdas; preserve o PNG original.
