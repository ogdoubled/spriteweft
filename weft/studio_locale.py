"""Desktop translations; canonical settings and CLI flags never depend on display language."""

LANGUAGES = {"en": "English", "pt-BR": "Português (BR)"}

PT_BR = {'Detect grid independently': 'Detectar grade quadro a quadro',
 'Size per frame + local alignment': 'Tamanho fixo + alinhamento por quadro',
 'Independent grids: {sizes}': 'Grades independentes: {sizes}',
 'Uncertain frames: {frames}. Review the report or specify a confirmed native size.': 'Quadros incertos: {frames}. Revise o relatório ou informe uma grade nativa confirmada.',
 'Pixel blocks': 'Blocos de pixels',
 'Size per frame': 'Tamanho por quadro',
 'Detect grid': 'Detectar grade',
 'Keep resolution': 'Manter resolução',
 'Auto animation': 'Animação automática',
 'Automatic': 'Automático',
 'Preserve': 'Preservar',
 'Area cutoff': 'Recortar por área',
 'Center cutoff': 'Recortar pelo centro',
 'Open PNG, JPEG, GIF or WebP…': 'Abrir PNG, JPEG, GIF ou WebP…',
 'Layout C × R': 'Grade C × L',
 'Method': 'Método',
 'Block size (px)': 'Bloco em px',
 'Target W × H': 'Alvo L × A',
 'Alpha': 'Alfa',
 'Colors': 'Cores',
 'Original colors': 'Cores originais',
 'Quality': 'Qualidade',
 'Finish': 'Acabamento',
 'Adjust irregular grid': 'Ajustar grade irregular',
 'Refine shapes and strokes': 'Refinar formas e traços',
 'Protect palette details': 'Proteger detalhes na paleta',
 'Stabilize shapes (3+ frames)': 'Estabilizar formas (3+ quadros)',
 'Color stability': 'Estab. de cores',
 'Off': 'Desligado',
 'Palette v2': 'Paleta v2',
 'By master (RGB)': 'Por mestre (RGB)',
 'Motion consensus (RGB)': 'Consenso por movimento (RGB)',
 'Master PNG (optional)': 'Mestre PNG (opcional)',
 'Choose native master PNG': 'Escolher PNG mestre nativo',
 'Remove opaque white background': 'Remover fundo branco (opaco)',
 'Clean edges and halos': 'Limpar bordas e franjas',
 'Recover fine details': 'Recuperar detalhes finos',
 'Reduce grain': 'Reduzir granulado',
 'Group tones': 'Agrupar tons',
 'Deblend edges': 'Desmesclar',
 'Cell estimator': 'Estimador de célula',
 'Medoid': 'Medoide',
 'PSF core': 'Núcleo PSF',
 'PSF color inverse (exp.)': 'PSF inversão de cor (exp.)',
 'PSF color inverse requires Size per frame without local grid alignment.': 'A inversão de cor PSF exige Tamanho por quadro sem ajuste local da grade.',
 'Inverse arb': 'Inverso (exp.)',
 'Grid': 'Grade',
 'Diff': 'Dif.',
 'A/B': 'A/B',
 'Deblend and Smooth lines cannot be combined.': 'Deblend e Suavizar linhas não podem ser combinados.',
 'Deblend and master RGB stability cannot be combined.': 'Deblend e estabilidade por mestre (RGB) não podem ser combinados.',
 'Conservative': 'Conservador',
 'Smooth lines': 'Suavizar linhas',
 'Soft': 'Leve',
 'Strong': 'Forte',
 'EXPORT': 'EXPORTAÇÃO',
 'Export scale': 'Ampliação',
 'Study 800%': 'Estudo 800%',
 'Time (ms)': 'Tempo (ms)',
 'Save individual PNGs': 'Salvar PNGs individuais',
 'WebP only': 'Só WebP',
 'Save result…': 'Salvar resultado…',
 'Update preview': 'Atualizar prévia',
 'Comparison': 'Comparação',
 'Fit': 'Ajustar',
 'Open an image to begin.': 'Abra uma imagem para começar.',
 'Play': 'Reproduzir',
 'Pause': 'Pausar',
 'Support the project': 'Apoiar o projeto',
 'Settings changed. Update the preview before saving.': 'Ajustes alterados. Atualize a prévia antes de '
                                                        'salvar.',
 'Images': 'Imagens',
 'Could not open': 'Não foi possível abrir',
 'Large RAW animation. Enter the native frame size and update the preview.': 'Animação RAW grande. Informe a '
                                                                             'grade nativa e atualize a '
                                                                             'prévia.',
 'Conversion cancelled.': 'Conversão cancelada.',
 'Converting and verifying output…': 'Convertendo e verificando a saída…',
 'Cancel': 'Cancelar',
 'Conversion failed.': 'Falha na conversão.',
 'Could not open the preview. {detail}': 'Falha ao abrir a prévia. {detail}',
 'Uncertain grid. Best candidate: {guess} px. Set Size per frame or use Pixel blocks.': 'Grade incerta. '
                                                                                        'Melhor hipótese: '
                                                                                        '{guess} px. Informe '
                                                                                        'o tamanho por '
                                                                                        'quadro ou use '
                                                                                        'blocos.',
 '   ·   {changes} shape and color adjustments': '   ·   {changes} ajustes de forma e cor',
 '{w} × {h} px per frame': '{w} × {h} px por quadro',
 '{count} frames with different grids': '{count} quadros com grades diferentes',
 '{count} panels of {w} × {h} px': '{count} painéis de {w} × {h} px',
 '{grid}   ·   PNG: {output} px{summary}\nDrag the divider to compare. Right-click and drag to pan.': '{grid}   '
                                                                                                      '·   '
                                                                                                      'PNG '
                                                                                                      'de '
                                                                                                      '{output} '
                                                                                                      'px{summary}\n'
                                                                                                      'Arraste '
                                                                                                      'a '
                                                                                                      'divisória '
                                                                                                      'para '
                                                                                                      'comparar. '
                                                                                                      'Use o '
                                                                                                      'botão '
                                                                                                      'direito '
                                                                                                      'para '
                                                                                                      'mover '
                                                                                                      'o '
                                                                                                      'zoom.',
 'Choose where to save the result folder': 'Escolha onde criar a pasta do resultado',
 'Could not save': 'Falha ao salvar',
 'Saved to {folder}': 'Salvo em {folder}',
 'Result': 'Resultado'}

SUPPORT_COPY = {'en': 'If SpriteWeft helped you recover your sprites, consider supporting its development with a voluntary donation. SpriteWeft stays free and open source. Donation details will be added when available. You can also help through feedback, bug reports and sharing the project.', 'pt-BR': 'Se o SpriteWeft ajudou a recuperar seus sprites, considere apoiar seu desenvolvimento com uma contribuição voluntária. O SpriteWeft continua gratuito e de código aberto. Os dados para doação serão adicionados quando estiverem disponíveis. Você também pode ajudar enviando sugestões, relatando erros e divulgando o projeto.'}

def translate(text, language="en"):
    return PT_BR.get(text, text) if language == "pt-BR" else text
