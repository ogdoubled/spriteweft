# SpriteWeft 0.9.0-rc.6 | Pixel Restoration

**Recupere a grade. Preserve a arte.**

Ferramenta local de restauração de pixels para recuperar grades nativas nítidas e estabilizar as cores de animações de sprites.

[English](README.md) · [Português (Brasil)](LEIA-ME.md)

**Agent-ready · Interface desktop · CLI · Sem chave de API para conversão**

Prefere que seu agente de IA faça o trabalho? Forneça a pasta completa do SpriteWeft e o sprite original. Carregue o [SKILL.md](SKILL.md) conforme as instruções do seu agente, ou peça que leia esse arquivo e execute os comandos da ferramenta. Com acesso aos arquivos e a um ambiente Python, ele pode diagnosticar a grade, restaurar os quadros, estabilizar as cores quando apropriado, verificar os resultados e entregar PNGs e relatórios sem precisar operar a interface manualmente.

Experimente este prompt:

> Use o SpriteWeft para restaurar este sprite. Identifique e informe a grade nativa, preserve a transparência e os detalhes de cor e entregue o PNG nativo com uma comparação a 800%. Não altere o original.

**Primeira vez usando um agente?** Comece pelo [guia rápido para agentes (em inglês)](AGENT-QUICKSTART.md) e carregue [SKILL.md](SKILL.md). O guia explica a preparação local, o diagnóstico, a escolha das ferramentas, a verificação e a entrega.

### Usando um assistente de IA

![Conversa simulada: Dot usa o SpriteWeft localmente para restaurar a imagem Cosmic Eclipse e exportar uma prévia a 800%](demos/agent-chat-eclipse.gif)

Esta é uma demonstração ilustrativa, com uma conversa simulada mostrando **Dot, um assistente de IA**, executando o SpriteWeft localmente. O SpriteWeft é a ferramenta de conversão, não o assistente de IA; a conversão do RC5 exibida é real (480 × 270 nativo, exportação de 3840 × 2160). [WebP sem perdas](demos/agent-chat-eclipse.webp) · [Aviso sobre as artes](demos/ARTWORK-NOTICE.md).

## Veja como funciona

### 1. Restaure a grade nativa

![Mothlyn: animação original e restaurada](demos/mothlyn-before-after.gif)

Quadros reais do Nano Banana 3 (1752 × 2336) restaurados para uma grade nativa de 300 × 400. A mesma personagem e o mesmo movimento, com pixels quadrados e nítidos. A ferramenta também funciona com outros geradores e arte desenhada manualmente.

[Veja os pixels em zoom extremo](demos/mothlyn-detail-slider.gif)

### 2. Compare antes e depois

![Ilustração animada do comparador do SpriteWeft](demos/mothlyn-comparator.gif)

Importe a arte, escolha o tamanho nativo por quadro, converta e inspecione com o divisor de comparação, zoom e reprodução. O GIF ilustra o funcionamento do comparador usando resultados reais, não é uma gravação da interface.

### 3. Estabilize as cores da animação

![Estabilização de cores por mestre](demos/mothlyn-master-stabilization.gif)

Reduza a oscilação de cores entre quadros usando um mestre aprovado, preservando transparência e geometria da animação. [Compare em WebP sem perdas](demos/mothlyn-master-stabilization.webp).

### 4. Animação: estabilidade de cores compensada por movimento

![Caminhada do Bastion antes e depois do Motion Consensus RGB](demos/bastion-motion-consensus.gif)

Ciclo de caminhada do Bastion para leste com os mesmos quadros restaurados antes e depois do Motion Consensus RGB experimental, com mestre externo. Ambos os lados preservam o canal alfa e a geometria originais: 8 quadros, 144 × 144 pixels nativos por quadro, 110 ms por quadro. A comparação usa o fluxo experimental 0.8.7. [Abra o comparativo em WebP sem perdas](demos/bastion-motion-consensus.webp) para avaliar as cores.

[Galeria completa](docs/DEMONSTRATIONS.md) · [Fluxo com sprite mestre](docs/MASTER-FIRST-WORKFLOW.md) · [Skill para agentes](SKILL.md)

### 5. Desmesclar bordas internas (Deblend)

Em Acabamento → Desmesclar, selecione Conservador ou Forte para substituir misturas estreitas de cores por uma cor vizinha observada, preservando a grade e o alfa. O recurso é opcional; veja o [guia Deblend](docs/DEBLEND.md).

![Deblend Conservador em dois recortes de paisagem](demos/deblend-conservative.gif)

Dois recortes de uma arte real, antes e depois do passe Conservador na mesma grade nativa. [WebP sem perdas](demos/deblend-conservative.webp). Não há referência limpa conhecida; revise contornos e faixas tonais.

### 6. Reconstrução de células PSF Core (opcional)

![Fonte original e reconstrução PSF Core na mesma região de um eclipse vermelho](demos/psf-core.gif)

Recorte da fonte original comparado ao resultado PSF Core na mesma região, com grade nativa de 480 × 270, sem Deblend. [WebP sem perdas](demos/psf-core.webp). A fonte à esquerda é a RAW original ampliada apenas para inspeção. Demonstração visual de fonte real, sem referência limpa conhecida para medir a fidelidade.

### 7. PSF Color Inverse experimental

![Recuperação de desfoque controlado com referência limpa conhecida](demos/psf-color-inverse-controlled.gif)

A referência foi ampliada, borrada e deslocada deliberadamente para criar uma entrada controlada; a referência limpa não foi fornecida ao algoritmo. O segundo recorte deriva de uma arte em pixels. [WebP sem perdas](demos/psf-color-inverse-controlled.webp). Não comprova melhora em arte gerada sem degradação artificial. O recurso é opcional e pode manter o resultado inalterado se o modelo de desfoque não tiver suporte suficiente. Consulte a [validação e limitações](docs/PSF-VALIDATION.md).


## Novo no RC6: correção de transparência no PSF Core

A reconstrução PSF Core com grade manual agora ignora o RGB armazenado sob texels totalmente transparentes, evitando que cores invisíveis influenciem pixels visíveis. A correção é interna, não uma ferramenta ou configuração nova; arte opaca mantém o comportamento anterior. Consulte [os detalhes e limites (em inglês)](docs/PSF-ALPHA-GUARD.md).

```bash
python spriteweft.py entrada.png --size 128x128 --reconstruct psf_core --alpha preserve --no-remove-white-bg --out resultado
```

Substitua 128×128 pelas dimensões nativas verificadas. A correção não altera os caminhos adaptativo, deformável, quadro a quadro ou PSF Color Inverse.

## Como usar

1. Importe uma imagem, spritesheet ou animação.
2. Detecte a grade nativa ou informe o tamanho aprovado dos quadros.
3. Compare a restauração e, se necessário, estabilize as cores.
4. Exporte os PNGs nativos, quadros, spritesheets ou prévias animadas.

> A interface está disponível em inglês e português brasileiro. Use o seletor no canto superior direito para trocar de idioma sem perder os ajustes ou a prévia. O inglês é o padrão; para iniciar em português, use `python studio.py --lang pt-BR`. O [glossário de controles](docs/UI-GLOSSARY.md) compara as duas versões.

Novo (`0.9.0-rc.1`): [perfis seguros, contrato para agentes e flags experimentais](docs/PRESETS-AND-AGENTS.md), [REPORT-SCHEMA.json](docs/REPORT-SCHEMA.json), diagnósticos somente leitura de *mixels*/bloat/doubles/banding/órfãos no `--diagnose`, e módulos opt-in contra arte falsa de IA (`--reconstruct luma_chroma`, `--ridge-outlines`, `--debloat {soft,strong}`, `--deformable-grid`, `--remove-fake-checker`, `--protect-manual-aa`, fluxo bidirecional `A↔B` em `--deblend-motion`, e estilização explícita `--abstract-pixel-art`).

Em **Refinar formas e traços** (`--quality` ou `--refine-shapes`), o Weft pode reduzir contornos escuros duplos em trechos retos com linhas paralelas, metal ou outra superfície iluminada por dentro e fundo uniforme por fora. Esse acabamento pode simplificar uma linha já grossa na fonte. Veja `outline_weight` no relatório. Para manter a espessura original, desligue o refinamento de formas. Ampliações exatas e traços ancorados por `--snap-outline` ficam de fora desse ajuste.

Converta uma ilustração, um spritesheet ou uma animação em pixel art. O processamento é local. A imagem de entrada permanece intacta.

## Novidades da 0.9.0 RC1

Deblend conservador/forte, PSF Core, recuperação da grade por quadro e interface bilíngue. Os recursos são opcionais: compare com a conversão padrão e revise os quadros. Esta é uma candidata ao lançamento, não a versão estável final. Consulte as [notas da versão](CHANGELOG.md), o [guia Deblend](docs/DEBLEND.md) e o [guia quadro a quadro](docs/FRAMEWISE-GRID.md).

## Qual gerador de imagem devo usar?

O SpriteWeft independe do gerador: pode processar imagens de qualquer IA, pixel art desenhada à mão ou spritesheets existentes. Nenhum modelo específico ou chave de API é necessário.

**Nossa recomendação atual: Nano Banana 3 (NB3).** No nosso fluxo de produção de personagens, foi o mais consistente entre os geradores que usamos em respeitar referências de pixel art, formas, poses e a grade solicitada. Essa é uma recomendação baseada na nossa experiência, não um teste comparativo abrangente nem um requisito. Confira cada RAW antes da conversão, aprove um sprite mestre e mantenha sua grade nos quadros seguintes.

## Grade por quadro e proteção dos contornos

Na interface, use **Detectar grade** e deixe **Grade C × L** em **Auto**. Em pranchas estáticas, o Weft procura faixas uniformes entre painéis regulares. Quando os painéis estão colados, também testa mudanças fortes no passo dos pixels em duas, três ou quatro divisões iguais por eixo. Só aceita o corte se as grades individuais tiverem apoio suficiente. Se souber a disposição, informe por exemplo `3x1`. Use `1x1` para manter a cena inteira.

```powershell
python spriteweft.py prancha.jpg --auto --quality --frames --study --out Estudo
python spriteweft.py poses.png --auto --layout 3x1 --quality --frames --study --out Poses
```

O Auto mede o tamanho e a posição da grade por quadro. Se a evidência individual for fraca, testa uma grade compartilhada. Com tamanhos diferentes, a prancha centraliza os quadros em espaços iguais com margem transparente. Os PNGs de `--frames` conservam cada resolução individual, multiplicada pela escala de exportação. As caixas nativas ficam em `native_boxes` no relatório. A estabilização geométrica entre quadros é pulada quando as grades têm tamanhos diferentes. Para manter a mesma escala visual ao longo de uma animação, especifique `--size` se as dimensões nativas variarem demais.

O Auto já ajusta divisórias locais. Para desligar essa etapa, use `--no-adaptive-grid`. O Auto e o refinamento de formas também agrupam regiões vizinhas por cor e transparência. Conferem pequenas pontas de um ou dois pixels nos dois lados do contorno contra a fonte, preservando pontas sustentadas e traços protegidos. Só alteram a silhueta binária no modo `--alpha area`. A análise é geométrica, sem identificar semanticamente os objetos. Em superfícies opacas com pequeno deslocamento, o Auto também pode escolher outra amostra próxima da própria célula para reduzir erro de cor. Veja `grid_search.per_frame`, `object_contours` e `surface_colors` no relatório.

## Qualidade no Dot e no terminal

**Para o Dot e para todos os estudos visuais, exporte sempre em 800%**, inclusive cada lado de um comparativo e cada quadro de uma animação. Inclua `--study` no comando. O Weft grava `spritesheet.png` em 8× por vizinho mais próximo e `spritesheet-native.png` na resolução de trabalho. Na interface, escolha **Ampliação → Estudo 800%**. A escala é aplicada uma única vez, no fim.

```powershell
python spriteweft.py original.jpg --auto --quality --study --out Estudo
python spriteweft.py nativa.png --export-only --study --out Visualizacao
python spriteweft.py ciclo.gif --size 320x240 --quality --webp-only --study --out EstudoAnimado
```

Para comparar formas, `--compare-shapes` já ativa esse modo por padrão. Entregue os arquivos `before-shapes-800.png` e `after-shapes-800.png` para inspeção. Os PNGs sem esse sufixo preservam a grade de trabalho. Se o conjunto exceder o limite de 110 megapixels, divida os quadros em lotes para visualização em 800%. Uma escala explícita diferente continua disponível para outros usos.

Para converter com o perfil novo, use **`--quality`**. Ele liga o ajuste de grade, o refinamento de formas e a proteção de detalhes. Em sequências com pelo menos três quadros também verifica oscilações geométricas. O agrupamento de tons e o antialiasing são opcionais porque mudam o estilo. Esses dois efeitos começam desligados.

```powershell
python spriteweft.py arte.jpg --auto --quality --out Recuperada
python spriteweft.py arte.jpg --size 256x256 --quality --colors 32 --art-colors soft --pixel-aa soft --out Reduzida
python spriteweft.py ciclo.gif --size 320x240 --quality --webp-only --export-scale 100 --out Movimento
```

Na interface, a aba **Qualidade** reúne as opções de grade, formas, detalhes e estabilização. Em **Acabamento**, escolha a intensidade de **Agrupar tons** e **Suavizar linhas**. Para ter o comportamento anterior, desligue o ajuste de grade, a proteção de detalhes e a estabilização de formas. A opção antiga `--refine-shapes` continua disponível sozinha.

| Controle | Efeito e limite |
| --- | --- |
| `--adaptive-grid` | Compara posições de amostragem nos dois eixos e mede bordas em faixas locais. Corrige a leitura de blocos irregulares com deslocamentos de até 0,46 célula. A grade de saída permanece uniforme. Abaixo de 2,4 px por célula, mantém a amostragem original. Se a busca automática for inconclusiva, especifique `--size`. |
| `--remove-white-bg` / `--no-remove-white-bg` | Detecta e remove fundo branco plano, halos de JPEG e vãos fechados na conversão de originais opacos (automático por padrão). Preserva PNGs já transparentes, fundos coloridos/cinzas, traços finos e detalhes brancos legítimos; use `--no-remove-white-bg` para manter o fundo branco opaco. |
| `--art-colors soft` ou `strong` | Compartilha tons observados entre superfícies lisas de cores próximas em OKLab. Protege traços, padrões e degradês contínuos. Usa contraste e vizinhança, sem reconhecer objetos. |
| `--protect-details` | Prioriza pontos de luz e traços durante os ajustes de cor e na escolha da paleta do PNG e do GIF. Reserva uma parte das cores para detalhes mal representados. Uma paleta pequena pode perder alguns tons. |
| `--pixel-aa soft` ou `strong` | Suaviza o lado claro de degraus internos usando apenas cores opacas presentes no quadro. Mantém a transparência. Se faltar uma cor intermediária adequada, pula a alteração. |
| `--stabilize-shapes` | Compara o quadro anterior, o atual e o próximo com as respectivas fontes. Corrige oscilações isoladas em bordas ambíguas. Mantém o primeiro e o último quadros. Só pode alterar a máscara binária com `--alpha area`. Limite de 2,5 megapixels nativos no conjunto. |

O relatório registra as decisões em `adaptive_grid`, `shape_refinement`, `protected_details`, `geometry_temporal`, `art_colors` e `pixel_aa`, conforme as opções ativas. A contagem de alterações não mede qualidade visual. Use `--export-only` sem o perfil para reampliar arte já pronta.

## Abrir e comparar

No Windows, abra **SpriteWeft.cmd** com dois cliques ou arraste uma imagem para esse arquivo. Também funciona pelo comando `python studio.py`. Em outra máquina, instale Python 3.11 com Tkinter e rode `python -m pip install -r requirements.txt` na pasta extraída.

1. Abra um PNG, JPEG, GIF, WebP ou APNG. Em um spritesheet, preencha **Grade C × L** com colunas e linhas, por exemplo `4x3`. Para arquivos animados o programa calcula a montagem.
2. Escolha o método. **Detectar grade** procura blocos repetidos. **Blocos de pixels** com 2 reduz cada eixo à metade. **Tamanho por quadro** aceita, por exemplo, `192x144`. Use **Manter resolução** se a arte já tiver o tamanho correto. **Animação automática** procura a grade, recupera bordas e estabiliza as cores de dois ou mais quadros.
3. Para limitar a paleta, escolha um número em **Cores**. Para preservar todas as cores do resultado, deixe **Originais**. Confira a imagem antes de ativar limpeza de bordas em brilhos e sombras translúcidas.
4. Clique em **Atualizar prévia** ou pressione Enter. Arraste a linha verde para comparar, use a roda do mouse para ampliar e arraste com o botão direito para navegar. Se a grade for incerta, especifique o tamanho ou o bloco.
5. Em **Tempo (ms)**, informe um valor uniforme como `100` ou uma lista como `100,120,80`. Deixe vazio para usar os tempos do arquivo animado. Para tempos como 33 ms, escolha **Só WebP** em **Loop**. Sem tempos e com **Automático**, a reprodução na tela usa 120 ms por quadro e o programa salva apenas imagens estáticas.
6. Clique em **Salvar resultado** e escolha a pasta de destino. O programa cria uma subpasta e acrescenta um número se o nome já existir. Ao fechar a janela, prévias que não foram salvas são descartadas.

## Onde conferir a grade nativa

Depois de **Atualizar prévia**, o rodapé informa os pixels **por quadro** e separadamente o tamanho do PNG exportado. **Grade C × L** é a quantidade de colunas e linhas, não a resolução. Depois de salvar, a pasta contém `report.json` com `slot_size` (tamanho nativo por quadro), `layout` e `export_scale_percent`. Use **Ampliação 1×** para obter o PNG nativo; **Estudo 800%** também inclui `spritesheet-native.png`, sem ampliação. O contorno visível do personagem não é o tamanho do quadro: as margens transparentes fazem parte dele.

Se a primeira conversão ficar borrada, compare com zoom e verifique **Ajustar grade irregular** na aba Qualidade. Para um mestre ainda não aprovado, teste tamanhos candidatos em **Tamanho por quadro** / **Alvo L × A** e compare os detalhes; não escolha apenas a imagem menor. Uma grade pode ter o tamanho correto e uma posição de amostragem inadequada. Quando o mestre estiver aprovado, mantenha o tamanho nos prompts e em todos os quadros seguintes; corrija a amostragem de um RAW problemático sem alterar sozinho o tamanho desse quadro.

Se um agente fizer a conversão, ele deve informar a grade nativa verificada junto com o PNG e o relatório. Para um personagem em produção, deve registrar a grade do mestre, sua proporção e referências no arquivo de projeto `MASTER-GRID.md` e reutilizá-las nos prompts. Veja [o guia de recuperação de grade](docs/GRID-RECOVERY.md).

## Refinar formas e traços

A opção começa ligada na interface para conversões. Para comparar, desmarque **Refinar formas e traços** e atualize a prévia. **Manter resolução** pula o passe. No terminal e no Dot, acrescente `--refine-shapes` ao comando de conversão. Comandos antigos mantêm o comportamento anterior deste passe.

```powershell
python spriteweft.py arte.jpg --auto --refine-shapes --out Nativa
python spriteweft.py arte.jpg --size 122x157 --compare-shapes --out Comparacao
```

`--compare-shapes` já liga o refinamento e salva `before-shapes.png` e `after-shapes.png` com as mesmas dimensões, antes da ampliação. Esses arquivos isolam o efeito do passe. O `spritesheet.png` inclui também os ajustes posteriores que você pedir, como contraste, redução de granulado, paleta temporal e limite de cores.

- O motor usa a posição da grade em cada quadro para coletar amostras do original. Em áreas lisas, escolhe uma cor representativa do centro. Em bordas, compara os dois tons e a área ocupada por cada um.
- Para corrigir um degrau, estima o trajeto da curva a partir de oito seções vizinhas. Para afinar um trecho, procura um traço paralelo que continua dos dois lados. Padrões repetidos e cantos fortes restringem a correção.
- O passe procura traços e vãos que atravessam várias células, limpa pequenas manchas de baixo contraste em grupos de cor e recupera acentos compactos, inclusive reflexos divididos entre células. Cada cor proposta vem de uma amostra do original ou de um vizinho próximo.
- Os modos de alfa `preserve` e `center` mantêm a máscara recebida pelo passe. Com `area`, ele também pode reabrir canais transparentes ou recuperar um traço opaco na máscara binária. Ampliações inteiras exatas alinhadas são preservadas. O passe precisa de pelo menos 5×5 células e redução de pelo menos 1,5× nos dois eixos.
- O campo `shape_refinement.frames` do relatório inclui contagens, exemplos de coordenadas e a avaliação. O programa compara o quadro inicial e as propostas, somando erros de cor, contraste entre vizinhos e perdas estruturais. Mantém apenas regiões com redução do custo. Os números de custo servem para comparar alternativas do mesmo quadro e tamanho. A avaliação visual continua importante, sobretudo para reflexos, texturas finas e animações.

## Comandos rápidos

```powershell
# Descobrir a resolução de uma imagem ampliada por vizinho mais próximo
python spriteweft.py ampliada.png --auto --out Recuperada

# Reduzir uma ilustração e compartilhar até 64 cores, com ampliação final de 3 vezes
python spriteweft.py arte.png --period 3 --colors 64 --export-scale 300 --out PixelArt

# Converter uma animação preservando tempos válidos e exportar cada quadro
python spriteweft.py ciclo.webp --period 2 --frames --lossless-loop --out Ciclo

# Gerar prévias a partir de uma prancha pronta
python spriteweft.py atlas.png --layout 4x3 --export-only --frame-ms 80 --lossless-loop --out Previa
```

O arquivo `spritesheet.png` segue a ordem por linhas. O `report.json` registra tamanhos, transparência, opções de paleta e tempos. A pasta `frames` contém PNGs numerados quando solicitados. A pasta de destino do terminal precisa ser nova. O programa publica a conversão só depois de concluir todas as gravações.

## Qualidade e limites

- Em `--size` e `--period`, `--alpha preserve` calcula a cobertura exata de cada célula, inclusive em reduções fracionárias. Para recorte binário, use `area` ou `center`. A amostragem escolhe cores observadas e pondera os votos pela opacidade. O refinamento de animação usa `area` por padrão e aceita `--alpha preserve` explícito.
- `--colors 2` até `--colors 256` limita os tons visíveis do conjunto depois dos retoques. Preserva o alfa e grava `paleta.gpl`. A opção `--palette` continua disponível separadamente para aproximar tons de uma lista hexadecimal.
- Uma imagem estática ou prancha pode ter até 24 megapixels. Arquivos animados aceitam até 40 megapixels no total e 128 quadros. Cada eixo da imagem de entrada ou quadro animado pode ter até 6000 px. O alvo manual comum aceita até 1024 px por eixo. O refinamento de animação continua limitado a 512. O modo `--auto` testa grades de até 1024 células por eixo. O intervalo de `--recover-grid` vai até 512. Uma grade ambígua gera só o relatório, salvo pedido explícito de `--preview-grid`.
- Os tempos da entrada são arredondados para milissegundos inteiros. Quando o ritmo não cabe no GIF do programa, o loop automático sai em WebP. Para tempos manuais de 1 a 60000 ms fora dos múltiplos de 10 a partir de 20 ms, use `--webp-only`. Quadros sem duração válida exigem um tempo explícito para criar o loop. O GIF usa um fundo escuro. Para ver transparência, prefira PNG ou WebP sem perda.
- A prévia do terminal usa 200% quando a escala não é especificada. Na interface, a ampliação escolhida se aplica ao PNG e aos loops. O limite de exportação é 110 megapixels.

Veja também o [guia de animação](docs/GUIA-ANIMACAO.md). Para rodar os testes, use `python -B -m unittest discover`. Se o SciPy estiver apenas na pasta local `.deps`, rode antes `$env:PYTHONPATH = (Resolve-Path .deps).Path` no PowerShell.

## Histórico de versões

### 0.4.1 — Estabilização de paleta por evidência da fonte

Os modos de animação que acionam estabilização temporal agora comparam os quadros
antes da redução de paleta. Um tom de origem só vira referência fixa onde o ciclo
sustenta uma diferença pequena e longe de um contorno móvel. O estabilizador
protege matizes distintos (por exemplo, pele ilhada entre cabelo e armadura) sem
regras de personagem, máscaras manuais, blur, deslocamentos ou mudanças de alfa.

O PNG e o WebP sem perda conservam a paleta comum da conversão. O GIF usa a mesma
paleta quando couber em 256 cores; acima disso, cria uma única tabela perceptual
para todo o loop, sem dither. O relatório mostra `source_consensus_sites` e
`palette_family_repairs` para auditoria.

### SpriteWeft 0.1

Nome de trabalho do conversor novo e independente. O aplicativo PixelLab original e as pastas de pesquisa anteriores continuam intactos. CPU, Python 3 com NumPy e Pillow. Não é instalador nem versão final.

- Diagnosticar sem converter: python -B spriteweft.py entrada.png --layout 4x2 --diagnose --out Diagnostico
- Converter com grade comum de 3 px: python -B spriteweft.py entrada.png --layout 4x2 --period 3 --alpha center --out Conversao
- Alvo explícito, sem inferir origem: troque --period 3 por --size 109x152.
- --alpha preserve mantém alfa de área fornecido pelo amostrador; --alpha area produz máscara binária por cobertura; --alpha center produz máscara binária por amostra central.
- --palette arquivo.txt é opcional. Use uma cor RGB hexadecimal por linha. O arquivo não é adivinhado.
- --durations 110,100,100,100,110,100,100,100 grava GIF de visualização. GIF pode mesclar quadros idênticos; o spritesheet sempre preserva todos os slots.

A saída PNG não move cada pose, não inventa tempo e não tenta recuperar o desenho que já foi perdido na origem. Grade manual é conversão guiada, não reconstrução exata. O relatório registra ordem, alfa e dimensões.

## Exportar em escala (0.1.1, edição portátil)

Use `--export-scale 800%` para exportar a 8× com vizinho mais próximo, sem mudar a grade, a paleta ou a transparência do PNG. Aceita de 100% a 1200%, em passos de 100%. O alvo de conversão guiada agora aceita até 512 px por eixo. O GIF é uma prévia de até 256 cores numa tabela comum ao loop; use o PNG para a arte sem perda.

Para exportar sem reconverter um spritesheet já pronto:

```powershell
python spriteweft.py "spritesheet-360.png" --layout 4x3 --export-only --export-scale 800% --durations "60,60,60,60,60,60,60,60,60,60,60,60" --out "Export-800"
```

O relatório separa a resolução de trabalho da resolução exportada. Sem `--export-scale`, o PNG sai no tamanho nativo e o GIF mantém a escala de prévia de 200%.


## Auditoria de bordas (0.1.2, experimental)

Aplique na grade nativa, antes de ampliar:
```
python spriteweft.py sprite-216.png --export-only --audit-edges report --out Diagnostico
python spriteweft.py sprite-216.png --export-only --audit-edges fix --out Revisado
```
O relatório guarda as células propostas no sistema de cada quadro. `report` não modifica os pixels; `fix` aplica a proposta. Não usa coordenadas específicas de nenhum personagem. O passe procura franjas de mistura com o fundo e contornos escuros espessos apoiados por uma cor interna, respeitando a ligação diagonal quando afina. Precisa de fundo opaco homogêneo ou transparência bem definida nas bordas. Se não reconhecer um fundo, registra o motivo e não altera a arte. Não corrige todo antialiasing interno, geométrico, paletas nem filetes dourados. Confira a animação antes de aplicar nos quadros em lote.


### 0.1.3: franja fraca com fundo opaco

Uma segunda leitura olha a borda já afinada, incluindo células cinzas que o reconhecimento inicial do fundo tolerava. Só substitui uma célula por RGB já observado no fundo quando existe tinta adjacente ou até três células para dentro, fundo local estável e um gradiente compatível com mistura. Não acrescenta transparência em PNG opaco. O tratamento de alfa real continua separado.


### 0.1.4: vãos, sombra de chão e forma guiada pelo original

A auditoria pode tratar vãos cinza fechados e sombras neutras, baixas e largas como superfícies separadas no contorno. Não apaga o chão; usa os tons locais quando afina a linha escura. O novo modo opcional `--shape-reference` aceita o PNG original alinhado (mesmo enquadramento e grade de quadros, resolução maior). Só corta um saliente escuro quando o centro da célula tem pouco apoio no original e ele não liga outros pedaços da ponta. Não alinhe referências com proporções ou recortes diferentes.

```
python spriteweft.py sprite-216.png --export-only --audit-edges fix --shape-reference mestre.png --export-scale 800% --out Revisado
```
A detecção de sombras é conservadora e não cobre direção de luz arbitrária. As marcações e contagens são registradas por quadro.


### 0.1.5: checagem local de pontas, degraus e clusters

Com `--shape-reference`, uma segunda leitura compara o contorno com as células projetadas do PNG-mestre. O passe só corrige formas pequenas sem apoio suficiente e cuja remoção não quebra a ligação local. Candidatos de forma ambíguos ficam em `micro_review_xy`. O aviso `cluster_review_xy` não altera nenhum pixel: marca apenas células isoladas de cor sem confirmação suficiente no mestre. Use `report` antes de aplicar em material novo, especialmente sequências. Não reorganiza clusters inteiros nem substitui revisão visual.

### 0.1.6: trechos de contorno e pontos separados

Com `--shape-reference`, o auditor avalia sobras de um ou dois pixels
comparando as duas extremidades do trecho com o PNG-mestre alinhado.
Os candidatos ambíguos saem em `contour_review_xy`. Pontos realmente
separados, perto da silhueta e sem suporte no mestre, têm diagnóstico separado.
`--audit-edges report` não modifica o PNG. Não exige coordenadas manuais.

### 0.1.7: contorno estrito (opcional)

Use `--audit-edges fix --strict-outline --shape-reference mestre.png`
para priorizar uma silhueta limpa em vez de reproduzir todos os detalhes
do mestre. Encurta só a sobra de contorno, libera o vão estreito entre
formas e tenta resolver candidatos já marcados pelo auditor. Não passa
um filtro de erosão sobre o sprite inteiro. Compare com o perfil padrão
antes de aplicar a um lote. Use `--audit-edges report` para diagnóstico
sem alterar o PNG de saída (salvo a ampliação escolhida).

### 0.1.8: limpeza durante a conversão

```
python spriteweft.py mestre.png --size 216x216 --clean-pixel-art --export-scale 800% --out resultado
```

O próprio PNG de entrada é usado como guia, quadro a quadro. Na grade final,
o perfil busca transparência verdadeira na borda e halos já misturados
ao fundo de cor sólida. Depois aplica a limpeza de contorno, sem editar
o original e antes de montar/ampliar o atlas. O relatório distingue
`rgba_fringe_xy`, `matte_fringe_xy` e as correções de geometria.
Não é um corte global de transparência. Desative o perfil se transparência
ou franjas fizerem parte do estilo. Ele não é um modo para reexportar um PNG
já convertido: passe a arte de entrada em alta resolução.

### 0.1.9: material, sombra e pontas de dobra

A opção `--clean-pixel-art` também limpa misturas na transição interna de
materiais (`internal_blend_xy`), franjas sobre uma sombra sólida
(`shadow_spill_xy`) e saliências de tinta isoladas na ponta de uma dobra
(`contour_nib_xy`). Os preenchimentos usam uma amostra real do vizinho.

### 0.2.0: contraste por grupos de pixels

`--cluster-contrast soft` separa sombras e luzes já presentes no interior
das formas. O perfil `bold` permite um contraste maior; comece pelo
`soft`. Só reutiliza cores vizinhas da mesma família, mantém alfa,
evita as bordas da silhueta e descarta alterações que produziriam um
pixel isolado. Pode ser usado durante a conversão, em conjunto com
`--clean-pixel-art`, ou isoladamente em um PNG já convertido.

### 0.2.1: recuperação experimental de grade

```
python spriteweft.py mestre.png --recover-grid 190:242 --out teste
```

A busca testa larguras inteiras em células e deriva a altura pelo aspecto
do quadro. Usa o acordo das bordas em faixas da imagem para encontrar
tamanho e posição da grade. A reconstrução escolhe cores amostradas,
não a média do quadrado inteiro. Com `--recover-grid`, um spritesheet usa a mesma grade
nos quadros, sem alterar a quantidade de slots. Grades com suporte
insuficiente produzem só `report.json`; `--preview-grid` autoriza uma
prévia, marcada como tal no relatório. Prévia não substitui um alvo
fixo já aprovado. Não presume que toda imagem de IA tenha grade real.

### 0.2.2: avaliação experimental de detalhes

`--recover-grid 215:216 --rank-details` inclui uma segunda nota no relatório:
quanto a grade reproduz relevos finos, claros e escuros, comparados dos
dois lados no PNG-mestre. A nota é diagnóstica; não resolve divergências
visuais por conta própria e não contorna o bloqueio de uma grade ambígua.
O intervalo é dado em colunas, e a altura deriva da proporção do quadro.
Exemplo: para um mestre 384×768, `--recover-grid 59:69 --rank-details`
pode recuperar a grade 64×128 com células quadradas de 6×6.

### 0.2.3: recuperação opcional de detalhes

Use `--restore-details` na conversão do PNG-mestre, com `--size`,
`--period` ou `--recover-grid`. Pode combinar com `--clean-pixel-art`.
Procura acentos compactos, linhas interrompidas e vãos comprimidos,
sempre verificando a região do mestre que ocupa a mesma célula.
O alinhamento e a grade não mudam. A cor aplicada é uma amostra, não
uma média inventada. O relatório lista as coordenadas por tipo.
O modo continua opcional: uma área ambígua pode ficar como está.

### 0.2.4: continuidade em vez de pontinhos

O modo `--restore-details` não promove mais uma pequena mancha fora do
centro a um pixel isolado por si só. Para recuperar um traço escuro
interrompido, pede duas âncoras no desenho e um caminho conectado entre
elas no mestre. Essas alterações saem em `restored_trace_xy`.
O modo continua experimental; não força os detalhes que ficaram ambíguos.

### 0.2.5: diagonal e paleta do próprio traço

A recuperação reconhece escadas em que pixels do traço tocam pela
diagonal. Ao fechar a falha, escolhe uma cor já usada pelas extremidades
daquela linha. Não pinta por cima de um detalhe isolado quando sua cor
já tem apoio no mestre (ex.: dourado ao lado de couro marrom).

### 0.2.6: projetar o contorno antes do acabamento

`--snap-outline` lê a cobertura do traço fino no mestre sobre a grade
fixa, inclusive quando o traço não passa pelo centro da célula. Pode
combinar com `--clean-pixel-art` e `--restore-details`. Uma célula só
recebe contorno se houver um caminho contínuo no mestre e traço nos
dois lados da falha. Usa uma cor já presente nessa linha. Também
protege trechos contínuos que a limpeza teria removido. O perfil é
experimental e não fecha lacunas sem apoio no mestre.

### 0.2.7: falhas de duas células

Com `--snap-outline`, o Weft testa também um caminho curto de duas células
na grade final. As duas extremidades e as duas células intermediárias
precisam apontar para o mesmo contorno conectado no mestre. Se já houver
um caminho alternativo desenhado, não adiciona um segundo contorno.

### 0.2.8: traços parcialmente misturados com o fundo

O perfil de projeção faz uma revisão após a limpeza. A amostra fina pode
ser confirmada mesmo se parte do caminho estiver misturada ao fundo,
desde que a cor intermediária seja compatível com a tinta do contorno e
a cor do fundo, e ainda exista tinta no próprio trecho. A cor aplicada
continua vindo das pontas do contorno, não da franja.

O relatório separa `source_guard_xy`, `last_pass_xy` e
`paired_gaps_xy`. Sem evidência de caminho contínuo, mantém a lacuna.

### 0.2.9: escadas de um pixel

Com `--snap-outline`, a revisão final observa a continuidade dos dois
lados do degrau. Só afina o cotovelo quando os vizinhos continuam unidos
pela diagonal e existe no mestre suporte para o fundo ou o preenchimento
que ficará no lugar. Cantos de verdade, sem continuação em escada, não
são tratados como sobra. Consulte `stair_trim_xy` no relatório.

### 0.3.0: escada em trecho curvo

O acabamento também reconhece a sobra em um degrau cercado de dois
trechos que seguem em diagonal. A regra exige pouco apoio para a sobra
no mestre e preserva os dois vizinhos que já mantêm o contorno conectado.

## 0.4: animações
Veja [GUIA-ANIMACAO.md](docs/GUIA-ANIMACAO.md) para paleta entre quadros, reconstrução opcional e ampliação até 1200%.


Estabilidade de cores com compensação de movimento (experimental): [Consenso RGB por movimento](docs/MOTION-CONSENSUS.md). Recurso opcional; compare os resultados preservando movimento, sombras e alfa.


## Detecção de grade quadro a quadro (experimental)

Uma spritesheet gerada pode conter grades diferentes, mesmo quando os quadros parecem iguais. Em **Método**, escolha **Detectar grade quadro a quadro** para detectar cada recorte separadamente, ou **Tamanho fixo + alinhamento por quadro** para manter uma resolução nativa já verificada e detectar o deslocamento individual da grade. Informe **Grade C × L** quando conhecida; Automático só aceita divisões com margens confiáveis. Não há retorno silencioso a uma grade compartilhada: quadros incertos geram diagnóstico, não um atlas não verificado. O **report.json** registra recortes da fonte, tamanho detectado, passo, fase, confiança e candidatos por quadro. PNGs individuais são exportados automaticamente. Quadros com grades nativas diferentes recebem margens transparentes somente para armazenamento no atlas, sem redimensionamento; reconcilie o tamanho e a origem antes de estabilizar a animação.

Fluxo para agentes:
```powershell
python spriteweft.py RAW.png --layout 2x2 --auto --framewise --dry-run --out auditoria-grade
python spriteweft.py RAW.png --layout 2x2 --size 128x128 --framewise --reconstruct psf_core --alpha center --no-remove-white-bg --out quadros-nativos
```
Substitua 128×128 pela grade **verificada** do mestre. Confira cada quadro antes de montar o loop. Preserve o RAW e aplique estabilidade cromática somente depois que as grades nativas estiverem compatíveis. O modo permanece opcional na interface, mas é a regra para agentes que convertam spritesheets RAW.


### PSF Core com grade manual (RC4)

A fase subpixel pode ser estimada automaticamente quando ha evidencia confiavel e distribuida; uma grade ja alinhada, ambigua ou contraditoria permanece sem deslocamento. O tamanho informado nao muda. Use `--psf-phase zero` para comparar o modo anterior com origem fixa. Os caminhos automatico, independente por quadro e adaptativo mantem o comportamento existente.


### Inversão de cor PSF (experimental)

Opção separada para uma imagem opaca, com grade manual. O modelo estima a mistura causada pelo desfoque, testa se o resultado explica a RAW e só então corrige contrastes. Pode estimar RGB não observado; o PSF Core anterior permanece intacto. Não altera o alfa ou a grade. Se a evidência for insuficiente, mantém o PSF Core. Não indicado ainda para animações ou transparência.

## Desenvolvimento e contribuições

O SpriteWeft é desenvolvido com auxílio de IA na pesquisa, na prototipagem e na implementação. Seus métodos são revisados, medidos e testados. Como projeto de código aberto em evolução, explora novas ferramentas de restauração e conversão, além de melhorias nos métodos existentes. Feedback e contribuições são bem-vindos.

Acompanhe o criador no X: [@ogdouble_d](https://x.com/ogdouble_d).
