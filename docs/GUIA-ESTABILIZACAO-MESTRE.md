# Como estabilizar as cores de uma animação no SpriteWeft

> A interface desta prévia pública está em inglês; consulte o [glossário dos controles](UI-GLOSSARY.md) para os nomes citados em português.

Use esta ferramenta no final da produção da animação, para reduzir a oscilação involuntária de cor entre os quadros sem alterar a geometria já aprovada. Funciona com personagens, objetos, criaturas e efeitos que devem manter uma identidade cromática consistente.

## Antes de abrir o programa

1. Crie a animação na ferramenta que preferir, com IA ou desenhando manualmente. Confira as poses, o movimento e o design.
2. Escolha um **frame mestre** que represente as cores e os detalhes corretos. Ele deve ser o primeiro quadro da sequência.
3. Defina a resolução **nativa por quadro** com base nesse mestre. Pode ser 64×64, 128×96, 300×400 ou qualquer dimensão adequada ao seu sprite. Todos os quadros precisam ter a mesma grade, escala, câmera e margens de transparência.
4. Salve os arquivos originais. Organize os frames em um spritesheet PNG, em células iguais e na ordem da animação, ou exporte uma animação WebP/APNG sem perdas.

Se os frames vieram em alta resolução, com a grade pixelada irregular, converta primeiro cada frame no Weft usando **Tamanho por quadro** e a resolução nativa do mestre. Confira o resultado antes de montar a animação nativa. Não aplique a estabilização de cor em cada frame isoladamente.

## Na interface do SpriteWeft

| Controle | O que fazer |
| --- | --- |
| Abrir PNG, JPEG, GIF ou WebP | Abra o spritesheet nativo completo ou a animação sem perdas. |
| Grade C × L | Coloque as colunas e linhas reais da prancha. Exemplo: 4×2 = oito quadros; use o seu próprio arranjo. |
| Método | **Manter resolução**, se já converteu os frames para a grade nativa. |
| Cores | **Originais**. |
| Qualidade → Estab. de cores | **Por mestre (RGB)**. |
| Acabamento | Deixe Agrupar tons e Suavizar linhas desligados. A opção por mestre já inclui redução conservadora de granulado e estabilização temporal RGB. |
| Tempo (ms) | Use os tempos da animação. Exemplo: 100 para 100 ms por quadro, não uma regra fixa. |
| Loop | **Só WebP**, para analisar as cores sem a limitação do GIF. |
| Atualizar prévia / Reproduzir | Compare antes/depois com a divisória, zoom e reprodução. |
| Salvar resultado | Salve em uma nova pasta. 1× para o asset real; Estudo 800% para conferir detalhes. |

Se preferir processar a imagem bruta e estabilizar em uma etapa, selecione **Tamanho por quadro**, informe o tamanho nativo correto e escolha **Por mestre (RGB)**. Mas recomendamos primeiro aprovar a conversão nativa e só depois estabilizar, assim conseguimos isolar o efeito da cor.

## Como saber se ficou bom

A animação deve manter exatamente a forma e o movimento aprovados. Procure redução da tremulação de tons no cabelo, roupa, pele e outros materiais sem perder detalhes reais. O primeiro quadro nativo e os valores de alfa não mudam. Caso o resultado não melhore, compare com o original e com Paleta v2, em vez de repetir a estabilização. O modo não resolve erros de desenho, anatomia ou pose.

## Para agentes (CLI)

Exemplo de um atlas com oito quadros, 4×2 e 100 ms por frame:

```bash
python spriteweft.py atlas-nativo.png --layout 4x2 --export-only --master-stabilize --frames --frame-ms 100 --webp-only --out estabilizado
```

Troque grade e tempos pelos da animação. Processe o ciclo completo; o primeiro frame é o mestre. Confira o campo `master_stabilization` do relatório, os PNGs nativos e o loop WebP. Não limite a paleta nem aplique o modo duas vezes. O limite é 2,5 milhões de pixels nativos totalizados no ciclo, com pelo menos dois quadros de dimensões iguais.

O algoritmo usa cores observadas em regiões correspondentes do mestre e da animação, sem impor uma paleta de 256 cores. O resultado varia conforme a arte de entrada.

## Fluxo direto de RAW

Agrupe os PNGs RAW originais numa animação APNG (extensão .png) ou WebP sem perdas, preservando a resolução e o alfa. Evite GIF de entrada se a fonte tiver mais de 256 cores. No Weft 0.8.3, a entrada animada aceita até 40 MP no total; importações grandes aguardam a escolha da grade em vez de converter automaticamente. Use Tamanho por quadro, dimensões do mestre, Preservar e Por mestre (RGB), com refinamentos opcionais de forma desativados no primeiro teste. Clique Atualizar prévia: o Weft converte cada quadro e estabiliza o resultado nativo automaticamente, em uma única passagem. Não exporte e reimporte a mesma animação.
