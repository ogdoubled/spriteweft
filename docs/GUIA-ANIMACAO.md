# SpriteWeft 0.7.1 — Conversão de animações

> A interface desta prévia pública está em inglês; consulte o [glossário dos controles](UI-GLOSSARY.md) para os nomes citados em português.

Em estudos, use `--study` para exportar a prancha e o loop em 800% por vizinho mais próximo. Mantenha a prancha nativa junto da versão ampliada. Se a entrada já está em resolução nativa, use `--export-only --study`. Para uma animação sem perda de cor, acrescente `--webp-only`.

Aceita até 128 quadros e 40 megapixels de entrada no total. Para reduzir tremulação, use `--quality` com um tamanho de conversão ou habilite **Estabilizar formas** na aba **Qualidade**. A verificação usa a entrada de três quadros consecutivos e só revê mudanças isoladas em regiões ambíguas. O relatório `geometry_temporal.changed_per_frame` mostra as contagens. Zero é esperado em grades exatas. O limite da estabilização é 2,5 megapixels nativos no ciclo. Para converter sequências maiores, use `--adaptive-grid --refine-shapes --protect-details` sem estabilização.

Use `--refine-shapes` para avaliar a geometria com a grade de cada quadro antes de estabilizar as cores. Use `--compare-shapes` para conferir as pranchas antes e depois desse passe. As decisões de forma são independentes por quadro. Confira o loop para detectar oscilações em brilhos ou traços finos.

Abra `SpriteWeft.cmd` para comparar e reproduzir os quadros ou use os comandos abaixo. O [guia principal](../LEIA-ME.md) descreve a instalação e os controles da interface.

GIF, WebP animado e APNG podem ser abertos diretamente. O conversor lê os quadros compostos, exclui a capa separada do APNG e preserva os tempos válidos em milissegundos. Para esses arquivos, `--layout` define a organização da saída e deve comportar exatamente o número de quadros. Deixe essa opção de fora para calcular o arranjo. Use `--frame-ms 80` para substituir os tempos por um intervalo uniforme e `--frames` para exportar os PNGs individuais.

```powershell
python spriteweft.py movimento.gif --export-only --frames --lossless-loop --out Quadros
```

## Um comando a partir do original

Use o PNG baixado do gerador (não a cópia da prévia). Para um arquivo que veio de outro chat, confira a resolução; um ZIP com o PNG evita a troca pela prévia na transferência. Instale as dependências do projeto com `python -m pip install -r requirements.txt`.

Cinco quadros na horizontal, conversão com estabilização e dois formatos de loop:
```
python spriteweft.py original.png --out teste --layout 5x1 --auto-animation --durations 1400,150,180,150,350 --export-scale 100 --lossless-loop
```

- `--layout` informa a organização da prancha. Sem encolher ou esticar as células, o Weft só completa a margem da célula menor quando o original não divide exatamente.
- `--auto-animation` procura a grade e já roda a estabilização. Se a entrada tiver um intervalo de tamanhos conhecido, use `--recover-grid mínimo:máximo --animation-refine`. `--recover-grid` informa o intervalo de larguras plausíveis, não a resolução da imagem inteira. Com `--recover-grid`, o tamanho do pixel é comum e o encaixe é medido por quadro. O `--auto-animation` também aceita grades diferentes quando todos os quadros têm evidência forte. Nesse caso, centraliza as imagens em espaços iguais com margem transparente, mantém os tamanhos individuais em `--frames` e pula a estabilização geométrica. Se houver salto de escala no loop, fixe `--size` para todo o ciclo. A largura e a altura nativas podem ser diferentes. Para informar um tamanho verificado, troque o intervalo por `--size LxA`.
- Em caso de sinal ambíguo, o padrão do conversor é entregar o diagnóstico, não fingir que encontrou a grade. `--preview-grid` pede uma tentativa explícita.
- `--animation-refine` faz conversão, recuperação de pequenos contornos com evidência no original, análise de traços entre posições próximas, uma paleta calculada com todos os quadros, estabilização local e verificação de variação isolada. Não congela todas as cores nem corrige deslocamentos reais na animação. A estabilização de cor não altera silhueta. O alvo nativo continua limitado a 512 por eixo; para animações grandes, use um ciclo por vez.
- `--stabilize-palette` pode ser usado sozinho, por exemplo com `--export-only` numa prancha nativa. O PNG mantém RGBA. Quando há pixels semitransparentes, eles permanecem como estavam; a paleta comum vale para a parte opaca.
- `--export-scale` aceita de 100% a 1200% em passos inteiros de 100, sem interpolação. Saídas muito grandes têm limite de memória. Para ampliar depois, rode `--export-only --layout 5x1 --export-scale 1200` a partir da prancha nativa.
- `--durations` recebe um tempo em milissegundos por quadro, em múltiplos de 10. No GIF, existe uma única tabela de até 256 cores para todo o loop. Use `--lossless-loop` para também gerar WebP sem perda de cor. O ritmo e a ordem são os mesmos. Encoders podem juntar quadros consecutivos idênticos sem alterar a duração total.
- O relatório lista o tamanho, a confiança da grade, o deslocamento por quadro, as bordas recuperadas e os ajustes de cor. O arquivo `paleta.gpl` documenta as cores escolhidas; grandes paletas podem não caber em formatos indexados.

O reteste da maga usa o PNG de 4096×1024. A grade detectada foi 204×255 por quadro. O modo não usa coordenadas específicas da maga. Mudanças sutis podem ser estabilizadas; efeitos intensos e mudanças de forma não são congelados. Confira uma animação diferente antes de usar como padrão do projeto.

### Cores em partes móveis (opcional)
Acrescente `--match-materials` à conversão de animação ou à exportação do
spritesheet já convertido. A opção ativa a paleta temporal e compara pequenos
grupos de pixels, procurando o mesmo desenho até 3 pixels de distância no
primeiro quadro. Se as cores e a textura forem compatíveis, reaplica a cor já
existente naquela região no quadro de referência; não reaproveita recortes,
altera alpha ou corrige erros de desenho. Use um primeiro quadro representativo.
Prefira o WebP sem perda para examinar cor fora do limite de 256 cores do GIF.

### Paleta v2 (padrão do estabilizador)
`--stabilize-palette` e `--auto-animation` usam a paleta compartilhada v2
e correspondência de materiais. Isso não força 256 cores no PNG, não aplica
o teste de oito tons da capa e não ganha contraste artificial. `--full-rgb`
é uma alternativa explícita, sem paleta global. Para preservar a cor no preview,
use `--webp-only` com as durações em ms.

### Limpeza leve de granulado (opcional)
`--micrograin` usa grupos de pixels vizinhos em áreas quase planas
para reduzir variações isoladas de baixo contraste. Não usa blur nem
paleta fixa. Preserva alfa, fortes contrastes e padrões quadriculados.
Combine com `--stabilize-palette` quando precisar estabilizar entre quadros.
