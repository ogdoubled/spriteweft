"""SpriteWeft: standalone conversion with explicit shared grid and alpha intent."""
from __future__ import annotations
import argparse, hashlib, json, sys, tempfile
from weft.sources import read_source
from pathlib import Path
import numpy as np
from PIL import Image
from weft.grade import sampled_cut, valid, inspect
from weft.palette import snap, indexed_rgb, limit_colors

VERSION='0.9.0-rc.6'
R=Image.Resampling.NEAREST
def size(text):
    try:
        w,h=map(int,text.lower().split('x'))
        if min(w,h)<1:raise ValueError()
        return w,h
    except ValueError as e:raise argparse.ArgumentTypeError('Use LxA (por exemplo 4x2).') from e
def grid_range(text):
    try:
        lo,hi=map(int,text.split(':'))
        if not 4<=lo<=hi<=512:raise ValueError()
        return lo,hi
    except ValueError as e:raise argparse.ArgumentTypeError('Use mínimo:máximo em células de largura, entre 4 e 512.') from e
def split(image,layout):
    c,r=layout
    if c*r>128 or image.width<c or image.height<r:raise ValueError('Grade de quadros incompatível.')
    return [image.crop((round(x*image.width/c),round(y*image.height/r),
                        round((x+1)*image.width/c),round((y+1)*image.height/r))) for y in range(r) for x in range(c)]
def convert_frame(im,target,alpha_mode):
    valid(im,target)
    raw=np.asarray(im.convert('RGBA'))
    base=np.array(sampled_cut(raw,target).convert('RGBA'))
    if alpha_mode=='preserve':return Image.fromarray(base)
    a=base[:,:,3]>=128
    if alpha_mode=='center':
        pick=np.asarray(im.convert('RGBA').resize(target,R))
        use=pick[:,:,3]>=128
        # Only newly retained edge pixels take RGB from the center sample.
        base[use&~a,:3]=pick[use&~a,:3]
        a=use
    base[a,3]=255
    base[~a]=0
    return Image.fromarray(base)
def prep(image,layout,target,period,alpha_mode,palette=None,outline_plans=None,align=None,key_frame=None):
    fs=split(image.convert('RGBA'),layout)
    if period is not None:
        if period<2 or period>16:raise ValueError('Período manual entre 2 e 16.')
        # Padding, not a stretch: all cut frames keep their own top-left at the same logical phase.
        sw=((max(m.width for m in fs)+period-1)//period)*period
        sh=((max(m.height for m in fs)+period-1)//period)*period
        pad=[]
        for im in fs:
            p=Image.new('RGBA',(sw,sh));p.paste(im,(0,0));pad.append(p)
        fs=pad;target=(sw//period,sh//period)
    changed_colors=0; result=[]
    for i,im in enumerate(fs):
        valid(im,target)
        if align is not None:
            im=fs[i]=align(im,target,(0.,0.))
        if key_frame is not None:
            im=fs[i]=key_frame(im,target)
        if outline_plans is not None:
            from weft.outline_projection import ink_plan
            outline_plans.append(ink_plan(im,target,(0.,0.)))
        a=convert_frame(im,target,alpha_mode)
        if palette:
            a,edits=snap(a,palette)
            changed_colors+=len(edits)
        result.append(a)
    return result,fs,target,changed_colors
def combine(frames,layout):
    from weft.scene_grid import centered_box
    w,h=max(f.width for f in frames),max(f.height for f in frames)
    c,r=layout
    out=Image.new('RGBA',(w*c,h*r))
    for i,m in enumerate(frames):
        x,y,_,_=centered_box(m.size,(w,h))
        out.paste(m,(i%c*w+x,i//c*h+y))
    return out
def details(frames):
    items=[]
    for i,im in enumerate(frames):
        a=np.asarray(im); mask=a[:,:,3]>=128; y,x=np.where(mask)
        items.append(dict(index=i+1,visible=int(mask.sum()),last_visible_y=int(y.max()) if len(y) else None,
                          alpha_levels=sorted(map(int,np.unique(a[:,:,3]))),
                          bbox=im.getbbox()))
    return items
def export_scale(text):
    try:
        n=int(text.removesuffix('%'))
        if n not in range(100, 1201, 100):
            raise ValueError()
        return n
    except ValueError as e:
        raise argparse.ArgumentTypeError('Use 100% a 1200%, em passos de 100%.') from e

def scale_export(im, zoom):
    if zoom == 1:
        return im
    return im.resize((im.width*zoom, im.height*zoom), R)

def check_export(atlas_width, atlas_height, zoom, *, frames, slot, gif_zoom=None):
    if atlas_width * atlas_height * zoom**2 > 110_000_000:
        raise ValueError('PNG de exportação acima de 110 megapixels. Use uma escala menor.')
    if gif_zoom is not None and frames * slot[0] * slot[1] * gif_zoom**2 > 110_000_000:
        raise ValueError('GIF de exportação acima do limite. Reduza a escala ou exporte apenas o PNG.')

def render_gif(dest,frames,durations,zoom=2,priorities=None):
    settled=[]
    for im in frames:
        pad=Image.new('RGBA',im.size,'#293243');pad.alpha_composite(im)
        settled.append(pad.convert('RGB'))
    joined=np.concatenate([np.asarray(im).reshape(-1,3) for im in settled])
    pal,index=indexed_rgb(joined,256,np.stack(priorities) if priorities is not None else None)
    ims=[]
    for pixels,im in zip(index.reshape(len(settled),settled[0].height,settled[0].width),settled):
        p=Image.fromarray(pixels)
        p.putpalette(pal.flatten().tolist())
        ims.append(scale_export(p,zoom))
    ims[0].save(dest,save_all=True,append_images=ims[1:],duration=durations,loop=0,disposal=2,optimize=False)
    with Image.open(dest) as a:return a.n_frames
def search_radius(text):
    try:
        rx,ry=map(int,text.lower().split('x'))
        if not (0<=rx<=16 and 0<=ry<=16):raise ValueError()
        return rx,ry
    except ValueError as e:raise argparse.ArgumentTypeError('Use RXxRY (0 a 16, ex.: 6x6).') from e

def main(argv=None):
    cli=argparse.ArgumentParser(description='SpriteWeft: reconstrução de spritesheets, com mudanças explícitas e sem sobrescrever a fonte.')
    cli.add_argument('input',type=Path);cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--layout', type=size, help='Colunas x linhas do atlas. Para animações, define a montagem de saída.')
    cli.add_argument('--preset',choices=['exact','sprite','scene','anim-cycle','inspect'],help='Perfil seguro de opções (não sobrescreve flags explícitas).')
    mode=cli.add_mutually_exclusive_group(required=False)
    mode.add_argument('--diagnose',action='store_true',help='Examina a grade e grava apenas o relatório.')
    mode.add_argument('--export-only',action='store_true',help='Mantém a resolução nativa. Retoques são opcionais.')
    mode.add_argument('--size',type=size,help='Largura x altura por quadro, até 1024 px por eixo.')
    mode.add_argument('--period',type=int,help='Lado do bloco em pixels, de 2 a 16.')
    mode.add_argument('--auto',action='store_true',help='Detecta painéis e grades por quadro até 1024 células por eixo.')
    mode.add_argument('--auto-animation',action='store_true',help='Detecta grade, recupera bordas e estabiliza a paleta automaticamente.')
    mode.add_argument('--recover-grid',type=grid_range,help='Compara grades e a posição inicial em um intervalo de larguras.')
    mode.add_argument('--abstract-pixel-art',type=size,help='Estilização explícita (não é recuperação de grade): abstrai arte pictórica para WxH usando superpixels OKLab.')
    cli.add_argument('--abstract-colors',type=int,default=24,help='Número de cores (2–256) para --abstract-pixel-art (padrão: 24).')
    cli.add_argument('--animation-refine',action='store_true',help='Converte animação com fase por quadro, recupera bordas sustentadas e estabiliza uma paleta comum.')
    cli.add_argument('--motion-consensus',action='store_true',help='Experimental: stabilize RGB by reciprocal motion-correspondent pixel tracks.')
    cli.add_argument('--reference-master-file',type=Path,help='Optional approved native RGBA PNG, same frame size, for motion consensus.')
    cli.add_argument('--master-stabilize',action='store_true',help='Estabiliza cores RGB por correspondencia com o primeiro quadro mestre (sem limite de paleta).')
    cli.add_argument('--stabilize-palette',action='store_true',help='Estabiliza tons e paleta entre quadros; não altera suas formas.')
    cli.add_argument('--match-materials',action='store_true',help='Estabiliza tons de regiões correspondentes, inclusive quando elas se deslocam um pouco.')
    pal_mode=cli.add_mutually_exclusive_group()
    pal_mode.add_argument('--full-rgb',action='store_true',help='Usa RGB completo sem paleta global. Opcional; o padrão é a paleta compartilhada v2.')
    pal_mode.add_argument('--legacy-temporal-palette',action='store_true',help='Alias explícito da paleta v2, o padrão do estabilizador.')
    cli.add_argument('--micrograin',action='store_true',help='Reduz granulado irregular em áreas planas, sem restringir o número de cores.')
    cli.add_argument('--webp-only',action='store_true',help='Exporta o loop apenas em WebP sem perda, sem passar pelo GIF de 256 cores.')
    cli.add_argument('--lossless-loop',action='store_true',help='Com --durations, gera também um loop WebP sem perda.')
    cli.add_argument('--rank-details',action='store_true',help='Avalia o detalhe das finalistas; registra a comparação sem forçar uma escolha ambígua.')
    cli.add_argument('--preview-grid',action='store_true',help='Exporta a melhor tentativa mesmo sem grade confirmada.')
    cli.add_argument('--alpha',choices=['preserve','area','center'],help='Transparência contínua ou recorte binário por área ou centro.')
    cli.add_argument('--remove-white-bg',action=argparse.BooleanOptionalAction,
                     help='Remove fundo branco plano, halos de JPEG e vãos fechados. Automático na conversão de originais opacos com fundo branco; preserva PNGs transparentes por padrão.')
    cli.add_argument('--palette',type=Path,help='Opcional: uma cor RGB hex por linha.')
    cli.add_argument('--colors', type=int, help='Limita a 2–256 cores observadas, compartilhadas pelos quadros.')
    cli.add_argument('--frames', action='store_true', help='Também salva cada quadro em PNG numerado.')
    timing=cli.add_mutually_exclusive_group()
    timing.add_argument('--frame-ms', type=int, help='Duração uniforme em ms para o loop.')
    timing.add_argument('--durations',help='Duração em ms por quadro, separada por vírgulas. Gera GIF.')
    cli.add_argument('--export-scale',type=export_scale,metavar='PERCENTUAL',
                     help='Escala inteira do PNG e GIF (100%%–1200%%), sem suavização.')
    cli.add_argument('--study',action='store_true',help='Estudo visual a 800%% com uma cópia nativa do PNG.')
    cli.add_argument('--snap-outline',action='store_true',help='Projeta traços finos do mestre nas células antes da limpeza.')
    cli.add_argument('--restore-details',action='store_true',help='Recupera detalhes finos presentes no mestre, sem mudar a grade.')
    cli.add_argument('--refine-shapes',action='store_true',help='Refina curvas, espessura, vãos, detalhes e grupos de cor com apoio na fonte.')
    cli.add_argument('--quality',action='store_true',help='Ajusta a grade, refina formas e protege detalhes. Em sequências, verifica oscilações geométricas.')
    cli.add_argument('--adaptive-grid',action=argparse.BooleanOptionalAction,help='Ajusta a grade localmente. Ativo por padrão no Auto.')
    cli.add_argument('--protect-details',action='store_true',help='Prioriza brilhos e traços na paleta final e no GIF.')
    cli.add_argument('--art-colors',choices=['soft','strong'],help='Agrupa tons de superfícies coerentes em OKLab.')
    cli.add_argument('--pixel-aa',choices=['soft','strong'],help='Suaviza degraus internos com tons da própria paleta.')
    cli.add_argument('--deblend',choices=['conservative','strong'],help='Remove misturas de cor estreitas em bordas internas opacas, sem mudar alfa ou grade.')
    cli.add_argument('--stabilize-shapes',action='store_true',help='Revê oscilações isoladas em contornos quase estáticos a partir de três quadros.')
    cli.add_argument('--compare-shapes',action='store_true',help='Compara o refinamento de formas. Por padrão salva o estudo a 800%% e as pranchas nativas.')
    cli.add_argument('--cluster-contrast',choices=['soft','bold'],help='Contraste localizado dentro dos grupos de cor, sem alterar a silhueta.')
    cli.add_argument('--clean-pixel-art',action='store_true',help='Detecta franjas e pixels soltos na conversão usando a entrada como guia.')
    cli.add_argument('--strict-outline',action='store_true',help='Limpeza estilizada de pontas e reentrâncias do contorno.')
    cli.add_argument('--audit-edges',choices=['report','fix'],
                     help='Diagnostica bordas ou aplica acabamento conservador antes de ampliar.')
    cli.add_argument('--shape-reference',type=Path,help='PNG original alinhado ao sprite/atlas, para proteger a silhueta.')
    cli.add_argument('--key-color',help='Chave sólida opcional para remover fundo (#RRGGBB ou auto-border).')
    cli.add_argument('--reconstruct',choices=['medoid','psf_core','inverse_arb','luma_chroma','mrf'],default='medoid',
                     help='Estimador de célula na recuperação nativa (padrão: medoid unificado; psf_core, inverse_arb, luma_chroma e mrf são experimentais).')
    cli.add_argument('--psf-phase', choices=['auto','zero'], default='auto',
                     help='Manual PSF Core grid origin: conservative automatic phase (default) or zero for legacy comparison.')
    cli.add_argument('--psf-color-inverse',action='store_true',help='Experimental: infer color from a fitted blur model with guided PSF Core; may estimate unobserved RGB.')
    cli.add_argument('--mrf-lambda',type=float,default=0.45,help='Peso de continuidade espacial do Potts/MRF (padrão: 0.45).')
    cli.add_argument('--mrf-temp-lambda',type=float,default=0.35,help='Peso temporal estacionário do Potts/MRF em animações (padrão: 0.35).')
    cli.add_argument('--confidence-map',action='store_true',help='Salva confidence-map.png ao usar --reconstruct psf_core, inverse_arb, luma_chroma ou mrf.')
    cli.add_argument('--remove-fake-checker',action='store_true',help='Experimental: detecta e remove fundo xadrez falso pintado em RGB (sem alfa real).')
    cli.add_argument('--deformable-grid',action='store_true',help='Experimental: estima campo de fase 2D suave para corrigir warp/grade mole.')
    cli.add_argument('--ridge-outlines',action='store_true',help='Experimental: projeta cristas escuras finas da fonte para reforçar contornos derretidos.')
    cli.add_argument('--debloat',choices=['soft','strong'],help='Experimental: funde micro-variações quase idênticas em OKLab usando cores observadas.')
    cli.add_argument('--protect-manual-aa',action='store_true',help='Experimental: protege caudas curtas de AA manual (1–2 px nos cantos) durante --deblend.')
    cli.add_argument('--loop',action='store_true',help='Trata a animação como ciclo fechado (emenda último -> primeiro quadro).')
    cli.add_argument('--master-frame',type=int,default=1,help='Quadro mestre 1-based para --master-stabilize (padrão: 1).')
    cli.add_argument('--search-radius',type=search_radius,help='Raio RXxRY para --master-stabilize (padrão: 3x7).')
    cli.add_argument('--diagonal-rims',action='store_true',help='Experimental: normaliza contornos escuros duplos diagonais em --refine-shapes.')
    cli.add_argument('--deblend-motion',action='store_true',help='Experimental: consenso temporal compensado por movimento no Deblend.')
    cli.add_argument('--keep-rgba',action='store_true',help='Mantém o atlas final em RGBA mesmo quando todos os pixels são opacos.')
    cli.add_argument('--study-compare-nn',action='store_true',help='Salva comparison-nn-800.png (NN | Resultado | Máscara) na mesma grade.')
    cli.add_argument('--framewise',action='store_true',help='Split the sheet and estimate each frame grid or locked-grid phase independently; never fall back to a shared grid.')
    cli.add_argument('--dry-run',action='store_true',help='Executa diagnóstico, grade e avisos em report.json sem exportar PNGs/loops.')
    cli.add_argument('--strict-exit',action='store_true',help='Retorna código 3 quando a grade é ambígua (útil para automação por agentes).')
    cli.add_argument('--json-stdout',action='store_true',help='Imprime resumo JSON estruturado em stdout ao concluir.')
    cli.add_argument('--lang',choices=['pt-BR','en'],default='pt-BR',help='Idioma do resumo de linha de comando.')
    args=cli.parse_args(argv)
    has_mode = any((args.diagnose, args.export_only, args.size, args.period, args.auto, args.auto_animation, args.recover_grid, args.abstract_pixel_art))
    if args.preset:
        if args.preset == 'inspect' and not has_mode:
            args.diagnose = True; has_mode = True
        elif args.preset == 'exact':
            if not has_mode: args.auto = True; has_mode = True
            if args.alpha is None: args.alpha = 'preserve'
            if args.remove_white_bg is None: args.remove_white_bg = False
            args.study = True
        elif args.preset in ('sprite', 'scene'):
            if not has_mode: args.auto = True; has_mode = True
            if not args.refine_shapes and not args.export_only: args.quality = True
            if args.alpha is None: args.alpha = 'preserve'
            if args.remove_white_bg is None: args.remove_white_bg = False
            if args.deblend is None: args.deblend = 'conservative'
            args.study = True
            args.study_compare_nn = True
        elif args.preset == 'anim-cycle':
            if not has_mode: args.auto_animation = True; has_mode = True
            if args.alpha is None: args.alpha = 'area'
            args.loop = True
            args.study = True
    def msg(pt_text, en_text):
        return en_text if args.lang == 'en' else pt_text
    if not has_mode:
        cli.error(msg('Informe um modo (--diagnose, --export-only, --size, --period, --auto, --auto-animation, --recover-grid) ou --preset.',
                      'Specify a mode (--diagnose, --export-only, --size, --period, --auto, --auto-animation, --recover-grid) or --preset.'))
    destination=args.out
    try:
        if destination.exists():
            raise ValueError(msg('Use uma pasta de saída nova.', 'Use a new output directory.'))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.spriteweft-') as stage:
            args.out=Path(stage)/'result'
            result_meta = run(args, cli)
            if destination.exists():
                raise ValueError(msg('A pasta de saída já existe.', 'The output directory already exists.'))
            args.out.rename(destination)
        if args.json_stdout:
            summary = {
                'schema_version': result_meta.get('schema_version'),
                'status': result_meta.get('status'),
                'error_code': result_meta.get('error_code'),
                'out': str(destination),
                'mode': result_meta.get('mode'),
                'slot_size': result_meta.get('slot_size'),
                'confidence': (result_meta.get('grid_search') or {}).get('confidence'),
                'warnings': [w['code'] for w in result_meta.get('warnings', [])],
                'recommended_next_step': result_meta.get('recommended_next_step'),
            }
            print(json.dumps(summary, ensure_ascii=False))
        else:
            status_tag = f" [{result_meta.get('status')}]" if args.lang == 'en' and result_meta.get('status') not in (None, 'ok') else ''
            print(f'SpriteWeft {VERSION} - {destination}{status_tag}')
        if args.strict_exit and result_meta.get('status') == 'ambiguous_grid':
            raise SystemExit(3)
    except ModuleNotFoundError as exc:
        cli.error(msg(f'Falta {exc.name}. Execute python -m pip install -r requirements.txt',
                      f'Missing {exc.name}. Run python -m pip install -r requirements.txt'))
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        cli.error(str(exc))


def run(args, cli):
    source_hash=hashlib.sha256(args.input.read_bytes()).hexdigest()
    if args.framewise and (not (args.auto or args.size or args.recover_grid) or args.animation_refine):
        cli.error('--framewise requires --auto, --size, or --recover-grid without --animation-refine.')
    if args.framewise:args.frames=True
    infer_layout = (args.framewise or (args.auto and not (args.durations or args.frame_ms is not None))) and args.layout is None
    image,args.layout,source_times=read_source(args.input,args.layout)
    from weft.scene_grid import panel_layout, pitch_layout, independent_grid, centered_box
    auto_decision = None
    if infer_layout and source_times is None and args.framewise:
        proposed = panel_layout(image)
        if proposed == (1,1):
            cli.error('Could not reliably detect individual frame boundaries. Specify --layout CxR (1x1 for one frame).')
        args.layout=proposed
        layout_method='regular-gutters'
    elif infer_layout and source_times is None:
        proposed = panel_layout(image)
        layout_method = 'regular-gutters'
        if proposed==(1,1):
            proposed = pitch_layout(image)
            layout_method = 'pitch-breaks'
        if proposed!=(1,1):
            auto_decision = independent_grid(split(image,proposed))
            if auto_decision and layout_method=='pitch-breaks' and not auto_decision['mixed_sizes']:
                auto_decision=None
            if auto_decision:
                args.layout=proposed
    detected_panels = auto_decision is not None or (args.framewise and infer_layout and source_times is None)
    count=args.layout[0]*args.layout[1]
    if count > 128:
        cli.error('O limite é de 128 quadros.')
    if args.quality:
        args.refine_shapes=args.protect_details=True
        if args.adaptive_grid is None:
            args.adaptive_grid=True
        if count>=3 and not detected_panels:
            args.stabilize_shapes=True
    if args.adaptive_grid is None:
        args.adaptive_grid = (args.auto or args.auto_animation) and not args.framewise and args.audit_edges!='report'
    if args.psf_color_inverse and (not args.size or args.reconstruct != 'psf_core' or args.framewise or args.adaptive_grid or args.animation_refine or count != 1):
        cli.error('--psf-color-inverse requires one image, manual --size, --reconstruct psf_core and no adaptive/framewise grid.')
    if args.stabilize_shapes and count<3:
        cli.error('--stabilize-shapes exige pelo menos três quadros.')
    if args.master_frame < 1 or args.master_frame > count:
        cli.error('--master-frame fora do número de quadros.')
    if args.key_color and args.remove_white_bg is True:
        cli.error('Use --key-color ou --remove-white-bg, não ambos.')
    if args.remove_fake_checker and (args.key_color or args.remove_white_bg is True):
        cli.error('Use --remove-fake-checker sem --key-color ou --remove-white-bg.')
    if args.confidence_map and args.reconstruct == 'medoid':
        cli.error('--confidence-map exige --reconstruct psf_core, inverse_arb, luma_chroma ou mrf.')
    if args.protect_manual_aa and not args.deblend:
        cli.error('--protect-manual-aa exige --deblend.')
    if args.deblend_motion and not args.deblend:
        cli.error('--deblend-motion exige --deblend.')
    if args.ridge_outlines and (args.export_only or args.diagnose or args.audit_edges=='report'):
        cli.error('--ridge-outlines exige conversão a partir da imagem de origem.')
    if args.deformable_grid and (args.export_only or args.diagnose or args.audit_edges=='report' or args.animation_refine):
        cli.error('--deformable-grid exige conversão de origem (use --size, --period ou --auto).')
    if args.debloat and (args.diagnose or args.audit_edges=='report'):
        cli.error('--debloat altera cores; use conversão ou --export-only, não diagnóstico.')
    if args.diagonal_rims and not args.refine_shapes:
        cli.error('--diagonal-rims exige --refine-shapes.')
    if (args.stabilize_shapes or args.adaptive_grid) and args.export_only:
        cli.error('Ajustar a grade e estabilizar formas exige conversão do original.')
    if args.deblend and (args.diagnose or args.audit_edges=='report'):
        cli.error('--deblend altera cores; use conversão ou --export-only, não diagnóstico.')
    if args.deblend and args.pixel_aa:
        cli.error('--deblend e --pixel-aa têm objetivos opostos; escolha apenas um.')
    if (args.diagnose or args.audit_edges=='report') and (args.adaptive_grid or args.stabilize_shapes or args.art_colors or args.pixel_aa or args.protect_details or args.remove_white_bg):
        cli.error('Aplique os ajustes de qualidade na conversão, fora do modo de diagnóstico.')
    if args.diagnose and (args.durations or args.frame_ms is not None or args.frames or args.micrograin or args.palette):
        cli.error('Use os ajustes e a exportação de quadros ao converter.')
    if args.frame_ms is not None:
        args.durations=','.join([str(args.frame_ms)]*count)
    if source_times and not args.diagnose and args.durations is None:
        times=[round(t) for t in source_times]
        if all(1 <= t <= 60000 for t in times):
            args.durations=','.join(map(str,times))
            if any(t%10 or t<20 for t in times):
                args.webp_only=True
        else:
            if not args.json_stdout:
                print('Durações ausentes ou inválidas. Use --frame-ms para gerar um loop.')
    if args.colors is not None:
        if not 2 <= args.colors <= 256 or args.palette or args.diagnose:
            cli.error('--colors aceita 2 a 256 cores, sem --palette ou --diagnose.')
    if args.auto or (args.framewise and args.size):
        args.recover_grid=(4,1024)
    if args.match_materials or args.legacy_temporal_palette or args.full_rgb:
        args.stabilize_palette=True
    if args.auto_animation:
        args.animation_refine=True
        args.recover_grid=(4,512)
    if args.reference_master_file and not args.motion_consensus:
        cli.error('--reference-master-file requires --motion-consensus.')
    if args.motion_consensus:
        if count<2 or args.diagnose or args.master_stabilize or args.animation_refine or args.stabilize_palette or args.micrograin or args.colors is not None or args.palette or args.art_colors or args.pixel_aa or args.cluster_contrast or args.deblend:
            cli.error('--motion-consensus requires 2+ frames, original colors, and no additional color passes.')
        if args.stabilize_shapes or args.refine_shapes or args.snap_outline or args.clean_pixel_art or args.restore_details:
            cli.error('--motion-consensus preserves geometry: disable optional shape/edge/detail alterations.')
    if args.master_stabilize:
        if count<2 or args.diagnose or args.animation_refine or args.stabilize_palette:
            cli.error('--master-stabilize exige dois ou mais quadros e nao combina com outro estabilizador.')
        if args.micrograin or args.colors is not None or args.palette or args.art_colors or args.pixel_aa or args.cluster_contrast or args.deblend:
            cli.error('--master-stabilize inclui micrograin e RGB; mantenha cores originais, sem outros passes cromaticos.')
    if args.animation_refine and (args.diagnose or args.export_only or args.period or args.palette or args.rank_details or args.snap_outline or args.restore_details or args.clean_pixel_art or args.audit_edges):
        cli.error('--animation-refine usa --size ou --recover-grid e já aplica recuperação conservadora de bordas; outros retoques não entram neste modo.')
    alpha_explicit=args.alpha is not None
    if args.alpha is None:args.alpha='area' if args.animation_refine else 'preserve'
    if args.compare_shapes:
        args.refine_shapes=True
        if args.export_scale is None:
            args.study=True
    if args.study:
        if args.export_scale not in (None,800):
            cli.error('O modo de estudo usa 800%. Remova --export-scale ou escolha 800%.')
        args.export_scale=800
    if args.refine_shapes and (args.export_only or args.diagnose or args.audit_edges=='report'):
        cli.error('--refine-shapes exige conversão a partir da imagem de origem.')
    if (args.animation_refine or args.stabilize_palette) and (args.palette or args.diagnose or args.layout[0]*args.layout[1]<2):
        cli.error('A paleta temporal precisa de pelo menos dois quadros, sem --palette ou --diagnose.')
    if args.webp_only: args.lossless_loop=True
    if args.lossless_loop and not args.durations:cli.error('Informe --durations ou --frame-ms para gerar o loop.')
    if args.snap_outline and (args.diagnose or args.export_only or args.audit_edges):
        cli.error('--snap-outline requer conversão; combine com --clean-pixel-art em vez de auditoria separada.')
    if args.restore_details and (args.diagnose or args.export_only or args.audit_edges=='report'):
        cli.error('--restore-details requer conversão do mestre, não só diagnóstico ou reexportação.')
    if args.rank_details and not args.recover_grid:cli.error('--rank-details exige --recover-grid.')
    if args.preview_grid and not args.recover_grid:cli.error('--preview-grid exige --recover-grid.')
    if args.cluster_contrast and (args.diagnose or args.audit_edges=='report'):
        cli.error('--cluster-contrast altera o PNG: escolha um modo de exportação ou conversão.')
    if args.clean_pixel_art and (args.export_only or args.diagnose):
        cli.error('--clean-pixel-art exige conversão com --size ou --period.')
    if args.clean_pixel_art and (args.shape_reference or args.strict_outline or args.audit_edges):
        cli.error('--clean-pixel-art usa o próprio PNG de entrada como referência; não combine com a auditoria separada.')
    if args.strict_outline and not args.shape_reference:cli.error('--strict-outline exige --shape-reference.')
    if args.shape_reference and not args.audit_edges:cli.error('--shape-reference exige --audit-edges.')
    if args.diagnose and args.audit_edges:cli.error('Use a auditoria em um PNG convertido ou durante a conversão.')
    if args.diagnose and args.export_scale is not None:cli.error('Escala só se aplica ao exportar.')
    if args.export_only and (args.palette or (alpha_explicit and args.alpha != 'preserve')):cli.error('Exportação direta não altera cores ou alfa.')
    matte_rgb=None; white_bg_meta=None; key_spec=None; key_meta=None; checker_meta=None
    if args.remove_fake_checker:
        from weft.fake_checker_bg import detect_fake_checkerboard, remove_fake_checkerboard
        cspec = detect_fake_checkerboard(image)
        if cspec is not None and not args.diagnose and args.audit_edges!='report':
            image, checker_meta = remove_fake_checkerboard(image, cspec)
            if not alpha_explicit:
                args.alpha='area'
        else:
            checker_meta = {'status':'skipped','reason':'no-periodic-gray-checkerboard'}
    if args.key_color:
        from weft.chroma_key import parse_key_color, detect_border_key, remove_chroma_key
        parsed_key = parse_key_color(args.key_color)
        key_spec = detect_border_key(image) if isinstance(parsed_key, str) else parsed_key
        if key_spec is not None and not args.diagnose and args.audit_edges!='report':
            image, key_meta = remove_chroma_key(image, key_spec)
            if not alpha_explicit:
                args.alpha='area'
        elif isinstance(parsed_key, str):
            key_meta = {'status':'skipped','reason':'non-uniform-border'}
    want_white_bg=(not args.key_color) and (not args.remove_fake_checker) and ((args.remove_white_bg is True) or (
        args.remove_white_bg is None and not args.diagnose and not args.export_only and args.audit_edges!='report'
    ))
    if want_white_bg:
        from weft.white_bg import detect_white_background
        matte_rgb,white_bg_info=detect_white_background(image)
        if matte_rgb is not None:
            white_bg_meta=dict(white_bg_info,status='removed',empty_frames=0,enclosed_gaps=0,
                               source_unmixed_px=0,thin_strokes_restored=0,
                               residual_halo_removed=0,residual_rgb_unmixed=0,residual_gaps_removed=0,
                               frames=[])
            if not alpha_explicit:
                args.alpha='area'
        elif args.remove_white_bg is True:
            white_bg_meta=white_bg_info
    meta={'schema_version':'1.0','app':'SpriteWeft','version':VERSION,'source_sha256':source_hash,
          'layout':list(args.layout),'read_order':'row-major','input_dimensions':list(image.size),
          'preset':args.preset,'status':'ok','error_code':None,'recommended_next_step':None,
          'native_file':None,'pipeline_steps':[],'warnings':[]}
    if key_meta is not None:
        meta['chroma_key']=key_meta
        meta['pipeline_steps'].append({'step':'chroma_key','status':'applied' if key_meta.get('status')=='removed' else 'skipped','changed':key_meta.get('removed_pixels',0)})
    if checker_meta is not None:
        meta['fake_checkerboard']=checker_meta
        meta['pipeline_steps'].append({'step':'fake_checkerboard','status':'applied' if checker_meta.get('status')=='removed' else 'skipped','changed':checker_meta.get('removed_pixels',0)})
    if detected_panels:
        meta['layout_detection']=layout_method
    if source_times is not None:
        meta.update(source_duration_ms=source_times, source_frame_size=[image.width//args.layout[0], image.height//args.layout[1]])
        if any(t <= 0 for t in source_times):
            meta['source_duration_warning'] = True
    def finalize_report(status='ok', error_code=None, next_step=None):
        from weft.metrics import collect_warnings
        meta['status'] = status
        meta['error_code'] = error_code
        meta['warnings'] = collect_warnings(meta)
        if meta['status'] == 'ok' and meta['warnings']:
            meta['status'] = 'warning'
        if next_step is not None:
            meta['recommended_next_step'] = next_step
        elif status == 'ambiguous_grid':
            meta['recommended_next_step'] = 'inspect_candidates_and_rerun_with_size'
        elif any(w['code'] == 'exact_grid_nn_sufficient' for w in meta['warnings']):
            meta['recommended_next_step'] = 'keep_exact_nearest_neighbor'
        elif any(w['code'] == 'likely_painterly' for w in meta['warnings']):
            meta['recommended_next_step'] = 'verify_art_is_pixel_art_or_specify_size'
        else:
            meta['recommended_next_step'] = 'visually_inspect_at_800_percent'
        (args.out/'report.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        return meta
    if args.diagnose:
        from weft.grid_solver import solve_grid, shear_audit
        from weft.pixel_diagnostics import detect_mixels, audit_pixel_craft
        data=[]
        for n,m in enumerate(split(image,args.layout),1):
            g=inspect(m);g.pop('image',None)
            if g['state']=='needs_review' and min(m.size)>=10:
                try:
                    shared = solve_grid([m],(4,1024),extended_exact=True,adaptive=True,max_height=1024,allow_rectangular=True,check_harmonics=True)
                except ValueError:
                    shared = None
                if shared and shared['status']=='supported':
                    best = shared['chosen']
                    g.update(state='supported',chosen=best,candidates=shared['candidates'][:3],
                             confidence=shared['confidence'],shear_audit=shared['shear_audit'],
                             reason='Grade comum apoiada pelas bordas nos dois eixos.')
                elif shared:
                    g['confidence'] = shared.get('confidence', 'ambiguous')
                    g['shear_audit'] = shared.get('shear_audit', {})
            elif g.get('chosen'):
                g['shear_audit'] = shear_audit(m, g['chosen']['size'])
                g['confidence'] = 'exact_lossless' if g['state']=='exact' else ('periodic_strong' if g['state']=='supported' else 'ambiguous')
            if g.get('chosen'):
                csz = g['chosen']['size']
                gp = (m.width / csz[0], m.height / csz[1])
                g['mixel_audit'] = detect_mixels(m, gp)
                if n == 1:
                    meta['mixel_audit'] = g['mixel_audit']
            if n == 1 and m.width * m.height <= 4_000_000:
                g['pixel_craft_audit'] = audit_pixel_craft(m)
            data.append({'frame':n,**g})
        meta.update(mode='diagnostic-only',frames=data)
        meta['pipeline_steps'].append({'step':'diagnose','status':'applied','changed':0})
        args.out.mkdir()
        if source_hash!=hashlib.sha256(args.input.read_bytes()).hexdigest():
            raise ValueError('A entrada mudou durante a conversão. Repita a operação.')
        return finalize_report(status='diagnostic_only', next_step='run_conversion_with_confirmed_size_or_auto')
    else:
        pal=None
        if args.palette:
            try:
                pal=[tuple(bytes.fromhex(l.strip().removeprefix('#'))) for l in args.palette.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
            except ValueError:
                cli.error('Paleta inválida. Use uma cor hexadecimal RRGGBB por linha.')
            if len(pal)<2 or len(pal)>256 or len(set(pal))!=len(pal) or any(len(x)!=3 for x in pal):cli.error('Paleta deve ter 2 a 256 cores RGB distintas.')
        try:duration=[int(t) for t in args.durations.split(',')] if args.durations else None
        except ValueError:cli.error('Use durações inteiras em ms.')
        if duration and (len(duration)!=count or not all(1<=n<=60000 for n in duration)):
            cli.error('Informe uma duração de 1 a 60000 ms por quadro.')
        if duration and not args.webp_only and any(n<20 or n%10 for n in duration):
            cli.error('GIF exige múltiplos de 10 ms a partir de 20. Para outros tempos, use --webp-only.')
        plans=[]
        def _should_auto_area_alpha(frames_in, choices_in):
            if alpha_explicit or args.animation_refine or not frames_in:
                return False
            if choices_in and all(bool(c.get('exact')) for c in choices_in):
                return False
            # Inspect up to 4 frames for non-exact crisp transparent cutouts where preserve
            # fabricates a semi-transparent ghost outline along resampled silhouette cells.
            sample_frames = frames_in[:4]
            has_trans = False
            total_vis = 0
            total_mid = 0
            for fr in sample_frames:
                al = np.asarray(fr.convert('RGBA'))[..., 3]
                if int(al.min()) < 255:
                    has_trans = True
                vis = al >= 24
                total_vis += int(vis.sum())
                total_mid += int((vis & (al <= 231)).sum())
            if not has_trans or total_vis < 10_000:
                return False
            mid_frac = total_mid / total_vis
            if mid_frac < 0.05:
                meta['alpha_auto_choice'] = {'chosen': 'area', 'reason': 'crisp-cutout-non-integer-grid', 'mid_alpha_fraction': round(mid_frac, 4)}
                return True
            return False
        conf_maps=[]
        offsets=[(0.,0.)]*count
        mixed=False
        surface_guides=None
        raw_guides=[]
        def align(frame,target,offset):
            if not args.adaptive_grid:
                return frame
            from weft.adaptive_grid import align_sampling
            guide,info=align_sampling(frame,target,offset)
            meta.setdefault('adaptive_grid',[]).append(info)
            return guide
        def key_frame(frame,dims):
            raw_guides.append(frame)
            if matte_rgb is None:
                return frame
            from weft.white_bg import key_white_frame
            keyed,info=key_white_frame(frame,matte_rgb,dims,allow_empty=(count>1))
            white_bg_meta['empty_frames']+=int(info['empty'])
            white_bg_meta['enclosed_gaps']+=int(info['enclosed_gaps'])
            white_bg_meta['source_unmixed_px']+=int(info['unmixed_px'])
            return keyed
        def restore_thin(frame,keyed,raw,offset):
            if matte_rgb is None:
                return frame
            from weft.white_bg import recover_thin_strokes
            fixed,n=recover_thin_strokes(frame,keyed,raw,matte_rgb,offset,args.alpha)
            white_bg_meta['thin_strokes_restored']+=n
            return fixed
        try:
            if args.animation_refine:
                from weft.animation_refine import frame_grid,pad_slots,recover
                from weft.grid_recover import extract
                from weft.grid_solver import classify_confidence, shear_audit
                source_frames=pad_slots(split(image,args.layout))
                if args.auto_animation:
                    auto_decision=independent_grid(source_frames,512)
                decision=auto_decision if auto_decision and auto_decision['mixed_sizes'] else frame_grid(source_frames,bounds=args.recover_grid,size=args.size)
                mixed=decision.get('mixed_sizes',False)
                if 'confidence' not in decision:
                    decision['confidence'] = classify_confidence(decision)
                if 'shear_audit' not in decision and decision.get('chosen'):
                    decision['shear_audit'] = shear_audit(source_frames[0], decision['chosen']['size'])
                offsets=[entry['offset_px'] for entry in decision['per_frame']]
                decision['used_as_preview']=decision['status']=='ambiguous' and args.preview_grid and not args.framewise
                meta['grid_search']=decision
                meta['pipeline_steps'].append({'step':'animation_refine','status':'applied' if decision['status']=='supported' else 'warning','changed':0})
                if decision['status']=='ambiguous' and (not args.preview_grid or args.framewise):
                    meta.update(mode='grid-diagnostic-only')
                    args.out.mkdir()
                    if not args.json_stdout:
                        print('Ambiguous grid. Only report.json was saved; artwork was not converted.' if args.lang == 'en' else 'Grade ambígua. Só o relatório foi salvo; a arte não foi convertida.')
                    return finalize_report(status='ambiguous_grid', error_code='ambiguous_grid')
                target=tuple(decision['chosen']['size'])
                if args.dry_run:
                    meta.update(mode='dry-run', slot_size=list(target))
                    args.out.mkdir()
                    return finalize_report(status='ok', next_step='rerun_without_dry_run_to_export')
                if len(source_frames)*target[0]*target[1]>8_000_000:raise ValueError('Animação grande demais para estabilizar em um só ciclo.')
                converted=[];added_counts=[]
                for i,(slot,phase) in enumerate(zip(source_frames,decision['per_frame'])):
                    dims=tuple(phase.get('size',target))
                    aligned_raw=align(slot,dims,phase['offset_px'])
                    slot=source_frames[i]=key_frame(aligned_raw,dims)
                    params=dict(size=dims,offset_px=phase['offset_px'])
                    native=extract(slot,params,args.alpha)
                    native=restore_thin(native,slot,aligned_raw,phase['offset_px'])
                    pix,added=recover(slot,np.asarray(native),dims,phase['offset_px'])
                    added_counts.append(int(added.sum()));converted.append(Image.fromarray(pix))
                meta['source_supported_edge_cells_added']=added_counts
                updated=0
            elif args.export_only:
                c,r=args.layout
                if image.width%c or image.height%r:
                    raise ValueError('Na exportação direta, todos os slots têm de ter o mesmo tamanho.')
                converted=split(image,args.layout)
                target=converted[0].size
                if matte_rgb is not None:
                    converted=[key_frame(m,m.size) for m in converted]
                    source_frames=converted
                updated=0
            elif args.recover_grid:
                from weft.grid_recover import extract
                from weft.grid_solver import solve_grid, classify_confidence, shear_audit
                source_frames=split(image,args.layout)
                if args.framewise:
                    from weft.framewise_grid import solve_frames
                    auto_decision=solve_frames(source_frames, args.layout, image.size, bounds=args.recover_grid, size=args.size)
                elif args.auto and count>1 and not auto_decision:
                    auto_decision=independent_grid(source_frames)
                if args.auto and not auto_decision and len({m.size for m in source_frames})>1:
                    from weft.animation_refine import pad_slots
                    source_frames=pad_slots(source_frames)
                decision=auto_decision or solve_grid(source_frames,args.recover_grid,extended_exact=args.auto,
                                                     adaptive=args.auto or args.adaptive_grid,
                                                     max_height=1024 if args.auto else 512,
                                                     allow_rectangular=args.auto,check_harmonics=args.auto)
                if 'confidence' not in decision:
                    decision['confidence'] = classify_confidence(decision)
                if 'shear_audit' not in decision and decision.get('chosen'):
                    decision['shear_audit'] = shear_audit(source_frames[0], decision['chosen']['size'])
                mixed=decision.get('mixed_sizes',False)
                if args.framewise and mixed and (args.motion_consensus or args.master_stabilize or args.stabilize_palette or args.stabilize_shapes or args.deblend_motion):
                    cli.error('Independent frames have different native grid sizes. Review their individual reports before temporal stabilization; convert without temporal passes first.')
                if args.rank_details and auto_decision:
                    from weft.detail_rank import rerank
                    decision['detail_review']={'per_frame':[rerank([f],dict(chosen=c,candidates=[c]))
                                  for f,c in zip(source_frames,decision['per_frame'])]}
                elif args.rank_details:
                    from weft.detail_rank import rerank
                    ranked=rerank(source_frames,decision)
                    decision['detail_review']={'basis':'two-sided local contrast, not visual acceptance',
                                               'candidates':ranked}
                decision['used_as_preview']=decision['status']=='ambiguous' and args.preview_grid and not args.framewise
                meta['grid_search']=decision
                if args.framewise:meta['framewise']=True
                meta['pipeline_steps'].append({'step':'grid_search','status':'applied' if decision['status']=='supported' else 'warning','changed':0})
                if decision['status']=='ambiguous' and (not args.preview_grid or args.framewise):
                    meta.update(mode='grid-diagnostic-only')
                    args.out.mkdir()
                    if not args.json_stdout:
                        print('Ambiguous grid. Only report.json was saved; artwork was not converted.' if args.lang == 'en' else 'Grade ambígua. Só o relatório foi salvo; a arte não foi convertida.')
                    return finalize_report(status='ambiguous_grid', error_code='ambiguous_grid')
                if args.dry_run:
                    meta.update(mode='dry-run', slot_size=list(decision['chosen']['size']))
                    args.out.mkdir()
                    return finalize_report(status='ok', next_step='rerun_without_dry_run_to_export')
                candidate=decision['chosen']
                target=tuple(candidate['size'])
                choices=decision.get('per_frame',[candidate]*count)
                offsets=[c['offset_px'] for c in choices]
                if _should_auto_area_alpha(source_frames, choices):
                    args.alpha = 'area'
                if matte_rgb is None and args.auto and not args.framewise and not pal and not args.audit_edges and not args.snap_outline and not args.restore_details:
                    surface_guides=source_frames
                source_frames=[key_frame(align(m,tuple(c['size']),c['offset_px']),tuple(c['size'])) for m,c in zip(source_frames,choices)]
                if args.snap_outline:
                    from weft.outline_projection import ink_plan
                    plans=[ink_plan(m,tuple(c['size']),c['offset_px']) for m,c in zip(source_frames,choices)]
                if args.deformable_grid:
                    from weft.deformable_grid import reconstruct_deformable
                    def_stats=[]; converted=[]
                    for m,r,c in zip(source_frames,raw_guides,choices):
                        nat, dst = reconstruct_deformable(m, c['size'], offset=c['offset_px'], alpha_mode=args.alpha)
                        def_stats.append(dst)
                        converted.append(restore_thin(nat, m, r, c['offset_px']))
                    meta['deformable_grid'] = {'frames': def_stats}
                    meta['pipeline_steps'].append({'step':'deformable_grid','status':'applied','changed':0})
                elif args.reconstruct == 'mrf':
                    from weft.mrf_reconstruct import reconstruct_mrf_frames
                    mrf_out = reconstruct_mrf_frames(
                        source_frames, tuple(choices[0]['size']), offsets=[c['offset_px'] for c in choices],
                        alpha_mode=args.alpha, lam=args.mrf_lambda, lam_temp=args.mrf_temp_lambda,
                        loop=args.loop, return_confidence_map=args.confidence_map,
                    ) if not mixed else None
                    if mixed or mrf_out is None:
                        converted=[]; rec_stats=[]
                        for m,r,c in zip(source_frames,raw_guides,choices):
                            ro = reconstruct_mrf_frames([m], c['size'], offsets=[c['offset_px']], alpha_mode=args.alpha,
                                                        lam=args.mrf_lambda, lam_temp=0.0, return_confidence_map=args.confidence_map)
                            if args.confidence_map:
                                nats, rsts, cmaps = ro; conf_maps.append(cmaps[0])
                            else:
                                nats, rsts = ro
                            rec_stats.append(rsts[0]); converted.append(restore_thin(nats[0], m, r, c['offset_px']))
                    else:
                        if args.confidence_map:
                            nats, rec_stats, conf_maps = mrf_out
                        else:
                            nats, rec_stats = mrf_out
                        converted = [restore_thin(nat, m, r, c['offset_px']) for nat, m, r, c in zip(nats, source_frames, raw_guides, choices)]
                    meta['cell_reconstruction'] = {'method':'mrf', 'frames':rec_stats}
                    meta['pipeline_steps'].append({'step':'cell_reconstruction','status':'applied','changed':sum(s.get('mrf_switched',0) for s in rec_stats)})
                elif args.reconstruct in ('psf_core','inverse_arb','luma_chroma'):
                    rec_stats=[]
                    converted=[]
                    for m,r,c in zip(source_frames,raw_guides,choices):
                        if args.reconstruct == 'luma_chroma':
                            from weft.chroma_guided import reconstruct_luma_chroma
                            res_out = reconstruct_luma_chroma(m, c['size'], offset=c['offset_px'], alpha_mode=args.alpha, return_confidence_map=args.confidence_map)
                        else:
                            from weft.cell_reconstruct import reconstruct_cells
                            res_out = reconstruct_cells(m, c['size'], offset=c['offset_px'], alpha_mode=args.alpha,
                                                        method=args.reconstruct, return_confidence_map=args.confidence_map)
                        if args.confidence_map:
                            nat, rst, cmap = res_out; conf_maps.append(cmap)
                        else:
                            nat, rst = res_out
                        rec_stats.append(rst)
                        converted.append(restore_thin(nat, m, r, c['offset_px']))
                    meta['cell_reconstruction'] = {'method':args.reconstruct, 'frames':rec_stats}
                    meta['pipeline_steps'].append({'step':'cell_reconstruction','status':'applied','changed':0})
                else:
                    converted=[restore_thin(extract(m,c,args.alpha),m,r,c['offset_px'])
                               for m,r,c in zip(source_frames,raw_guides,choices)]
                if decision.get('chosen') and source_frames:
                    from weft.pixel_diagnostics import detect_mixels
                    csz = decision['chosen']['size']
                    meta['mixel_audit'] = detect_mixels(source_frames[0], (source_frames[0].width / csz[0], source_frames[0].height / csz[1]))
                updated=0
                if pal:
                    cleaned=[snap(m,pal) for m in converted]
                    converted=[m for m,_ in cleaned]
                    updated=sum(len(q) for _,q in cleaned)
            else:
                if args.abstract_pixel_art:
                    from weft.pixel_abstract import abstract_to_pixel_art
                    source_frames=split(image.convert('RGBA'),args.layout)
                    target=tuple(args.abstract_pixel_art)
                    raw_guides=list(source_frames)
                    converted=[]; ab_stats=[]
                    for m in source_frames:
                        nat, ast = abstract_to_pixel_art(m, target, colors=args.abstract_colors, alpha_mode=args.alpha)
                        converted.append(nat); ab_stats.append(ast)
                    meta['abstraction'] = {'frames': ab_stats}
                    meta['pipeline_steps'].append({'step':'stylized_abstraction','status':'applied','changed':0})
                    updated=0
                elif args.deformable_grid and args.size:
                    from weft.deformable_grid import reconstruct_deformable
                    source_frames=split(image.convert('RGBA'),args.layout)
                    target=tuple(args.size)
                    raw_guides=list(source_frames)
                    converted=[]; def_stats=[]
                    for m in source_frames:
                        nat, dst = reconstruct_deformable(m, target, offset=(0.,0.), alpha_mode=args.alpha)
                        converted.append(nat); def_stats.append(dst)
                    meta['deformable_grid'] = {'frames': def_stats}
                    meta['pipeline_steps'].append({'step':'deformable_grid','status':'applied','changed':0})
                    updated=0
                elif args.reconstruct == 'mrf' and args.size:
                    from weft.mrf_reconstruct import reconstruct_mrf_frames
                    source_frames=split(image.convert('RGBA'),args.layout)
                    target=tuple(args.size)
                    if args.adaptive_grid:
                        source_frames=[align(m,target,(0.,0.)) for m in source_frames]
                    if matte_rgb is not None:
                        source_frames=[key_frame(m,target) for m in source_frames]
                    else:
                        raw_guides=list(source_frames)
                    mrf_out = reconstruct_mrf_frames(
                        source_frames, target, offsets=[(0.,0.)]*len(source_frames),
                        alpha_mode=args.alpha, lam=args.mrf_lambda, lam_temp=args.mrf_temp_lambda,
                        loop=args.loop, return_confidence_map=args.confidence_map,
                    )
                    if args.confidence_map:
                        nats, rec_stats, conf_maps = mrf_out
                    else:
                        nats, rec_stats = mrf_out
                    converted = [restore_thin(nat, m, r, (0.,0.)) for nat, m, r in zip(nats, source_frames, raw_guides)]
                    meta['cell_reconstruction'] = {'method':'mrf', 'frames':rec_stats}
                    meta['pipeline_steps'].append({'step':'cell_reconstruction','status':'applied','changed':sum(s.get('mrf_switched',0) for s in rec_stats)})
                    updated=0
                elif args.reconstruct in ('psf_core','inverse_arb','luma_chroma') and args.size:
                    source_frames=split(image.convert('RGBA'),args.layout)
                    target=tuple(args.size)
                    if args.adaptive_grid:
                        source_frames=[align(m,target,(0.,0.)) for m in source_frames]
                    if matte_rgb is not None:
                        source_frames=[key_frame(m,target) for m in source_frames]
                    else:
                        raw_guides=list(source_frames)
                    phase=(0.,0.)
                    phase_report=None
                    if args.reconstruct == 'psf_core':
                        if args.psf_phase == 'auto' and not args.adaptive_grid:
                            from weft.grid_recover import guided_psf_phase
                            phase,phase_report=guided_psf_phase(source_frames, target)
                        else:
                            phase_report={'mode': args.psf_phase, 'offset_px': [0.,0.],
                                          'status': 'adaptive_already_aligned' if args.adaptive_grid else 'manual_zero'}
                        offsets=[phase]*len(source_frames)
                    converted=[]; rec_stats=[]
                    for m,r in zip(source_frames,raw_guides):
                        if args.reconstruct == 'luma_chroma':
                            from weft.chroma_guided import reconstruct_luma_chroma
                            res_out = reconstruct_luma_chroma(m, target, offset=(0.,0.), alpha_mode=args.alpha, return_confidence_map=args.confidence_map)
                        else:
                            from weft.cell_reconstruct import reconstruct_cells
                            res_out = reconstruct_cells(m, target, offset=phase, alpha_mode=args.alpha,
                                                        alpha_guard=(args.reconstruct == 'psf_core' and not args.adaptive_grid and not args.psf_color_inverse),
                                                        method=args.reconstruct, return_confidence_map=args.confidence_map)
                        if args.confidence_map:
                            nat, rst, cmap = res_out; conf_maps.append(cmap)
                        else:
                            nat, rst = res_out
                        if args.psf_color_inverse:
                            from weft.psf_color_inverse import refine_frame
                            nat, inverse_report=refine_frame(m,nat,phase,rst)
                            rst['color_inverse']=inverse_report
                        rec_stats.append(rst)
                        converted.append(restore_thin(nat, m, r, phase))
                    meta['cell_reconstruction'] = {'method':args.reconstruct, 'frames':rec_stats}
                    if phase_report is not None:
                        meta['cell_reconstruction']['guided_phase']=phase_report
                    meta['pipeline_steps'].append({'step':'cell_reconstruction','status':'applied','changed':0})
                    updated=0
                else:
                    if not alpha_explicit and not args.abstract_pixel_art and (args.size or args.period):
                        _probe_fs = split(image.convert('RGBA'), args.layout)
                        _is_exact = False
                        if args.size and all(f.width % args.size[0] == 0 and f.height % args.size[1] == 0 for f in _probe_fs):
                            try:
                                _is_exact = all(
                                    np.all(np.asarray(f).reshape(args.size[1], f.height // args.size[1], args.size[0], f.width // args.size[0], 4)
                                           == np.asarray(f)[::f.height // args.size[1], ::f.width // args.size[0]][:, None, :, None])
                                    for f in _probe_fs
                                )
                            except Exception:
                                _is_exact = False
                        if not _is_exact and _should_auto_area_alpha(_probe_fs, None):
                            args.alpha = 'area'
                    converted,source_frames,target,updated=prep(
                        image,args.layout,args.size,args.period,args.alpha,pal,
                        plans if args.snap_outline else None,align,key_frame if matte_rgb is not None else None)
                if matte_rgb is not None:
                    converted=[restore_thin(f,m,r,(0.,0.)) for f,m,r in zip(converted,source_frames,raw_guides)]
                    if pal:
                        cleaned=[snap(m,pal) for m in converted]
                        converted=[m for m,_ in cleaned]
                        updated+=sum(len(q) for _,q in cleaned)
                if args.dry_run:
                    meta.update(mode='dry-run', slot_size=list(target))
                    args.out.mkdir()
                    return finalize_report(status='ok', next_step='rerun_without_dry_run_to_export')
            c,r=args.layout
            zoom=(args.export_scale or 100)//100
            gif_zoom=zoom if args.export_scale is not None else 2
            check_export(c*target[0],r*target[1],zoom,frames=len(converted),slot=target,
                         gif_zoom=gif_zoom if duration else None)
        except ValueError as e:
            cli.error(str(e))
        if args.snap_outline:
            from weft.outline_projection import project
            phase=offsets[0] if all(p==offsets[0] for p in offsets) else offsets
            # Build the outline assignment from the high-resolution guides
            # before the finishing stage. The selected grid does not move.
            projected=[project(frame,plan) for frame,plan in zip(converted,plans)]
            converted=[frame for frame,_ in projected]
            meta['outline_projection']={'grid_offset_px':phase,'frames':[r for _,r in projected]}
        if args.clean_pixel_art:
            from weft.conversion_cleanup import convert_and_clean
            checked=[convert_and_clean(frame,guide) for frame,guide in zip(converted,source_frames)]
            converted=[f for f,_ in checked]
            meta['edge_audit']={'mode':'conversion-cleanup','strict_outline':True,'frames':[r for _,r in checked]}
        if args.audit_edges:
            from weft.pixel_audit import repair
            guides=[None]*len(converted)
            if args.shape_reference:
                with Image.open(args.shape_reference) as ref:
                    if ref.format!='PNG':cli.error('Use PNG como referência de forma.')
                    valid(ref)
                    guides=split(ref,args.layout)
            checked=[repair(frame,guide,args.strict_outline) for frame,guide in zip(converted,guides)]
            meta['edge_audit']={'mode':args.audit_edges,'strict_outline':args.strict_outline,'frames':[r for _,r in checked]}
            if args.audit_edges=='fix':
                converted=[frame for frame,_ in checked]
        if args.restore_details:
            from weft.restore_details import restore
            phase=offsets[0] if all(p==offsets[0] for p in offsets) else offsets
            restored=[restore(frame,guide,p,pal) for frame,guide,p in zip(converted,source_frames,offsets)]
            converted=[frame for frame,_ in restored]
            meta['detail_restoration']={'grid_offset_px':phase,'frames':[r for _,r in restored]}
        if args.snap_outline and args.clean_pixel_art:
            # Preserve the exact anchored ink tone through cleanup.
            # The whole feature has independent evidence in the source.
            for i,(seed,proj) in enumerate(projected):
                proj['cleanup_protected_xy']=[]
                for x,y in proj['seeds_xy']+proj['anchor_xy']:
                    tone=seed.getpixel((x,y))
                    if converted[i].getpixel((x,y))!=tone:
                        if [x,y] in proj['anchor_xy']:proj['cleanup_protected_xy'].append([x,y])
                        converted[i].putpixel((x,y),tone)
        if args.snap_outline and args.clean_pixel_art:
            from weft.outline_source_guard import retain_thin_rim
            for i,(start,meta_proj) in enumerate(projected):
                converted[i],guards=retain_thin_rim(start,converted[i],plans[i])
                meta_proj['source_guard_xy']=guards
        if args.snap_outline:
            from weft.short_outline import gap_pairs
            for i,plan in enumerate(plans):
                fixed,weak=project(converted[i],plan,soft=True)
                trial=np.array(fixed.convert('RGBA'))
                gaps=gap_pairs(trial,plan,soft=True) if plan is not None else []
                if weak['seeds_xy']:converted[i]=fixed
                meta['outline_projection']['frames'][i]['last_pass_xy']=weak['seeds_xy']
                if gaps:converted[i]=Image.fromarray(trial)
                meta['outline_projection']['frames'][i]['paired_gaps_xy']=gaps
        if args.snap_outline:
            from weft.stair_guard import thin_steps
            for i,plan in enumerate(plans):
                converted[i],steps=thin_steps(converted[i],plan)
                meta['outline_projection']['frames'][i]['stair_trim_xy']=steps
        priorities=[np.zeros(f.size[::-1],np.uint8) for f in converted]
        if args.refine_shapes:
            from weft.shape_refine import refine_shapes
            if args.compare_shapes:
                baseline = combine(converted,args.layout)
            reports = []
            for i,(frame,guide) in enumerate(zip(converted,source_frames)):
                converted[i],report = refine_shapes(frame,guide,offsets[i],args.alpha,pal,priorities[i])
                reports.append(report)
            meta['shape_refinement'] = dict(frames=reports,changed=sum(r['changed'] for r in reports))
            meta['pipeline_steps'].append({'step':'shape_refinement','status':'applied','changed':meta['shape_refinement']['changed']})
        if ((args.auto and not args.framewise) or args.auto_animation or args.refine_shapes) and args.audit_edges!='report':
            from weft.object_contours import guard_contours,fit_surface_colors
            guards=[]
            for i,(frame,guide) in enumerate(zip(converted,source_frames)):
                fitted=0
                if surface_guides and not choices[i].get('exact'):
                    frame,fitted=fit_surface_colors(frame,surface_guides[i],offsets[i],priorities[i])
                converted[i],stats=guard_contours(frame,guide,offsets[i],args.alpha,priorities[i])
                stats['surface_colors']=fitted
                guards.append(stats)
            meta['object_contours']=dict(frames=guards,changed=sum(g['changed'] for g in guards))
            meta['surface_colors']=sum(g['surface_colors'] for g in guards)
            meta['pipeline_steps'].append({'step':'object_contours','status':'applied','changed':meta['object_contours']['changed']+meta['surface_colors']})
        if args.export_only and args.dry_run:
            meta.update(mode='dry-run', slot_size=list(target))
            args.out.mkdir()
            return finalize_report(status='ok', next_step='rerun_without_dry_run_to_export')
        from weft.metrics import count_unique_opaque_rgb, animation_metrics, make_nn_comparison_sheet
        meta['unique_opaque_rgb_before'] = count_unique_opaque_rgb(converted)
        if len(converted) >= 2 and not mixed:
            meta['animation_metrics_before'] = animation_metrics(converted, loop=args.loop)
        nn_baseline_frame = None
        if args.study_compare_nn and not mixed:
            raw0 = split(image, args.layout)[0].convert('RGBA')
            if args.period is not None:
                sw = target[0] * args.period
                sh = target[1] * args.period
                pad0 = Image.new('RGBA', (sw, sh))
                pad0.paste(raw0, (0, 0))
                raw0 = pad0
            nn_baseline_frame = converted[0].copy() if args.export_only else raw0.resize(target, R)
        if args.refine_shapes and not args.snap_outline:
            from weft.outline_weight import normalize_rims
            rims=[]
            for i,frame in enumerate(converted):
                if reports[i].get('reason')=='exact-grid':
                    rims.append(dict(changed=0,reason='exact-grid'))
                    continue
                converted[i],info=normalize_rims(frame,priorities[i],include_diagonals=args.diagonal_rims)
                rims.append(info)
            meta['outline_weight']=dict(frames=rims,changed=sum(r['changed'] for r in rims))
            meta['pipeline_steps'].append({'step':'outline_weight','status':'applied','changed':meta['outline_weight']['changed']})
        if matte_rgb is not None and raw_guides:
            from weft.white_bg import clean_white_residual
            for i,(frame,raw_guide,keyed_guide) in enumerate(zip(converted,raw_guides,source_frames)):
                converted[i],cinfo=clean_white_residual(
                    frame,raw_guide,matte_rgb,offsets[i],args.alpha,
                    keyed_source=None if args.export_only else keyed_guide)
                white_bg_meta['residual_halo_removed']+=cinfo['residual_halo_removed']
                white_bg_meta['residual_rgb_unmixed']+=cinfo['residual_rgb_unmixed']
                white_bg_meta['residual_gaps_removed']+=cinfo['residual_gaps_removed']
                white_bg_meta['frames'].append(dict(frame=i+1,**cinfo))
            if pal:
                cleaned=[snap(m,pal) for m in converted]
                converted=[m for m,_ in cleaned]
                updated+=sum(len(q) for _,q in cleaned)
        if white_bg_meta is not None:
            meta['white_background']=white_bg_meta
            if white_bg_meta.get('status')=='removed':
                meta['pipeline_steps'].append({'step':'white_background','status':'applied','changed':white_bg_meta.get('source_unmixed_px',0)+white_bg_meta.get('residual_halo_removed',0)+white_bg_meta.get('residual_gaps_removed',0)})
        if args.compare_shapes:
            refined = combine(converted,args.layout)
        if mixed:
            boxes=[centered_box(f.size,target) for f in converted]
            meta['native_boxes']=boxes
            for i,(frame,box) in enumerate(zip(converted,boxes)):
                x,y,right,bottom=box
                slot=Image.new('RGBA',target)
                slot.paste(frame,(x,y))
                converted[i]=slot
                scores=np.zeros(target[::-1],np.uint8)
                scores[y:bottom,x:right]=priorities[i]
                priorities[i]=scores
            if args.stabilize_shapes:
                meta['geometry_temporal']=dict(status='skipped',reason='different-native-grids')
        elif args.stabilize_shapes:
            from weft.geometry_temporal import stabilize_shapes
            converted,meta['geometry_temporal']=stabilize_shapes(converted,source_frames,offsets,args.alpha,priorities,loop=args.loop)
            meta['pipeline_steps'].append({'step':'geometry_temporal','status':'applied','changed':meta['geometry_temporal']['changed']})
        if args.protect_details or args.art_colors or args.pixel_aa:
            from weft.art_finish import detail_priority
            for priority,frame in zip(priorities,converted):
                np.maximum(priority,detail_priority(frame),out=priority)
        if args.protect_details:
            protected_frames=converted.copy()
            meta['protected_details']=dict(priority_pixels=sum(int((p>=84).sum()) for p in priorities))
        if args.art_colors:
            from weft.art_finish import simplify
            converted,meta['art_colors']=simplify(converted,priorities,args.art_colors)
            updated+=meta['art_colors']['changed']
            meta['pipeline_steps'].append({'step':'art_colors','status':'applied','changed':meta['art_colors']['changed']})
        if args.cluster_contrast:
            from weft.cluster_contrast import contrast_clusters
            contrasted=[contrast_clusters(frame,args.cluster_contrast,pal) for frame in converted]
            converted=[f for f,_ in contrasted]
            meta['cluster_contrast']={'profile':args.cluster_contrast,'frames':[r for _,r in contrasted]}
            meta['pipeline_steps'].append({'step':'cluster_contrast','status':'applied','changed':sum(r.get('changed',r.get('changed_pixels',0)) for r in meta['cluster_contrast']['frames'])})
        if args.deblend:
            from weft.internal_deblend import deblend_frames
            converted,meta['deblend']=deblend_frames(converted,args.deblend,loop=args.loop,motion_comp=args.deblend_motion,protect_manual_aa=args.protect_manual_aa)
            updated+=meta['deblend']['changed']
            meta['pipeline_steps'].append({'step':'deblend','status':'applied','changed':meta['deblend']['changed']})
        if args.ridge_outlines:
            from weft.ridge_outline import project_dark_ridges
            r_stats=[]
            for i,(frame,guide) in enumerate(zip(converted,source_frames)):
                converted[i],ri=project_dark_ridges(frame,guide,offsets[i])
                r_stats.append(ri)
            meta['ridge_outlines']={'frames':r_stats,'changed':sum(r.get('changed',0) for r in r_stats)}
            updated+=meta['ridge_outlines']['changed']
            meta['pipeline_steps'].append({'step':'ridge_outlines','status':'applied','changed':meta['ridge_outlines']['changed']})
        if args.debloat:
            from weft.palette_debloat import debloat_palette
            converted,meta['debloat']=debloat_palette(converted,args.debloat,priorities=priorities if args.protect_details else None)
            updated+=meta['debloat']['changed_pixels']
            meta['pipeline_steps'].append({'step':'debloat','status':'applied','changed':meta['debloat']['changed_pixels']})
        if args.motion_consensus:
            if mixed:cli.error('--motion-consensus requires equal native frame sizes.')
            from weft.motion_consensus import stabilize_motion_consensus
            rx,ry=args.search_radius or (3,7)
            try:
                ref=None
                if args.reference_master_file:
                    with Image.open(args.reference_master_file) as img:
                        ref=np.asarray(img.convert('RGBA'))
                arr,meta['motion_consensus']=stabilize_motion_consensus(np.stack([np.asarray(frame.convert('RGBA')) for frame in converted]), master_index=args.master_frame-1,reference=ref,radius_x=rx,radius_y=ry,loop=args.loop)
            except (ValueError,OSError) as e:cli.error(str(e))
            converted=[Image.fromarray(frame) for frame in arr]
            updated+=meta['motion_consensus']['changed_pixel_colors']
            meta['pipeline_steps'].append({'step':'motion_consensus','status':'applied','changed':meta['motion_consensus']['changed_pixel_colors']})
        if args.master_stabilize:
            if mixed:cli.error('--master-stabilize exige quadros da mesma grade nativa.')
            from weft.master_stabilize import stabilize_master
            rx, ry = args.search_radius or (3, 7)
            try:
                arr,meta['master_stabilization']=stabilize_master(
                    np.stack([np.asarray(frame.convert('RGBA')) for frame in converted]),
                    master_index=args.master_frame-1, radius_x=rx, radius_y=ry)
            except ValueError as e:cli.error(str(e))
            converted=[Image.fromarray(frame) for frame in arr]
            updated+=meta['master_stabilization']['changed_pixel_colors']
            meta['pipeline_steps'].append({'step':'master_stabilization','status':'applied','changed':meta['master_stabilization']['changed_pixel_colors']})
        if args.micrograin:
            from weft.micrograin import denoise_grain
            arr, meta['micrograin'] = denoise_grain(np.stack([np.asarray(frame.convert('RGBA')) for frame in converted]))
            converted = [Image.fromarray(frame) for frame in arr]
            updated += meta['micrograin']['changed']
            meta['pipeline_steps'].append({'step':'micrograin','status':'applied','changed':meta['micrograin']['changed']})
        if args.animation_refine or args.stabilize_palette:
            from weft.animation_refine import stabilize_animation
            try: converted,meta['temporal_palette']=stabilize_animation(converted,match_materials=(not args.full_rgb or args.match_materials),legacy_indexed=not args.full_rgb)
            except ValueError as e:cli.error(str(e))
            updated+=meta['temporal_palette']['changed_pixel_colors']
            meta['pipeline_steps'].append({'step':'temporal_palette','status':'applied','changed':meta['temporal_palette']['changed_pixel_colors']})
        if args.protect_details and (args.animation_refine or args.stabilize_palette or args.cluster_contrast or args.micrograin or args.art_colors):
            from weft.art_finish import retain_details
            converted,repaired=retain_details(protected_frames,converted,priorities,meta.get('temporal_palette'))
            meta['protected_details']['restored']=repaired
        elif args.protect_details and args.deblend:
            meta['protected_details']['deblend_note']='Deblend preserves peaks/glints directly; retain_details is not forced over edge snaps.'
        args.out.mkdir()
        if args.compare_shapes:
            baseline.save(args.out/'before-shapes.png')
            refined.save(args.out/'after-shapes.png')
            meta['shape_refinement']['before']='before-shapes.png'
            meta['shape_refinement']['after']='after-shapes.png'
            if args.study:
                scale_export(baseline,8).save(args.out/'before-shapes-800.png')
                scale_export(refined,8).save(args.out/'after-shapes-800.png')
                meta['shape_refinement'].update(before_800='before-shapes-800.png',after_800='after-shapes-800.png')
        if args.colors is not None:
            converted,meta['color_reduction']=limit_colors(converted,args.colors,priorities if args.protect_details else None)
            updated+=meta['color_reduction']['changed_pixels']
            pal=meta['color_reduction']['common_palette']
            meta['pipeline_steps'].append({'step':'color_reduction','status':'applied','changed':meta['color_reduction']['changed_pixels']})
        elif (args.animation_refine or args.stabilize_palette) and not args.full_rgb:
            pal=meta['temporal_palette']['common_palette']
        if args.colors is not None or ((args.animation_refine or args.stabilize_palette) and not args.full_rgb):

            (args.out/'paleta.gpl').write_text('GIMP Palette\nName: SpriteWeft compartilhada\nColumns: 16\n#\n'+''.join(f'{r:3d} {g:3d} {b:3d}\n' for r,g,b in pal),encoding='utf-8')
        if meta.get('temporal_palette',{}).get('mode')=='full_rgb':
            meta['temporal_palette'].pop('common_palette',None)
        if args.pixel_aa:
            from weft.art_finish import pixel_aa
            aa=[pixel_aa(f,p,args.pixel_aa) for f,p in zip(converted,priorities)]
            converted=[f for f,n in aa]
            meta['pixel_aa']=dict(strength=args.pixel_aa,changed=sum(n for f,n in aa),per_frame=[n for f,n in aa])
            updated+=meta['pixel_aa']['changed']
            meta['pipeline_steps'].append({'step':'pixel_aa','status':'applied','changed':meta['pixel_aa']['changed']})
        atlas=combine(converted,args.layout)
        if not args.keep_rgba and atlas.getchannel('A').getextrema()==(255,255):
            atlas=atlas.convert('RGB')
        if args.study or zoom != 1:
            atlas.save(args.out/'spritesheet-native.png')
            meta['native_file']='spritesheet-native.png'
        else:
            meta['native_file']='spritesheet.png'
        if args.study:
            meta['study']=dict(scale_percent=800,native='spritesheet-native.png')
        if args.study_compare_nn and nn_baseline_frame is not None:
            comp_im = make_nn_comparison_sheet(nn_baseline_frame, converted[0], scale=8)
            comp_im.save(args.out/'comparison-nn-800.png')
            meta['nn_comparison']='comparison-nn-800.png'
        if args.confidence_map and conf_maps:
            combine(conf_maps, args.layout).save(args.out/'confidence-map.png')
            meta['confidence_map']='confidence-map.png'
        meta['unique_opaque_rgb_after'] = count_unique_opaque_rgb(converted)
        if len(converted) >= 2 and not mixed:
            meta['animation_metrics_after'] = animation_metrics(converted, loop=args.loop)
        scaled=scale_export(atlas,zoom)
        scaled.save(args.out/'spritesheet.png')
        export_size=scaled.size
        del scaled
        mode_label = 'stylized-abstraction' if args.abstract_pixel_art else ('export-only' if args.export_only else 'guided-conversion')
        meta.update(mode=mode_label,
                    period=args.period,slot_size=target,alpha_mode=args.alpha,
                    export_scale_percent=zoom*100,export_slot_size=[n*zoom for n in target],
                    export_atlas_size=export_size,
                    palette=args.palette.name if args.palette else None,changed_rgb_values_across_frames=updated,
                    frames=details(converted))
        if args.frames:
            folder=args.out/'frames'
            folder.mkdir()
            for i,frame in enumerate(converted,1):
                if mixed:
                    frame=frame.crop(boxes[i-1])
                scale_export(frame,zoom).save(folder/f'{i:03d}.png')
            meta['individual_frames']=len(converted)
        if duration:
            meta['duration_ms']=duration
            if not args.webp_only:
                meta.update(gif_frames_encoded=render_gif(args.out/'preview.gif',converted,duration,zoom=gif_zoom,
                            priorities=priorities if args.protect_details else None),
                            gif_scale_percent=gif_zoom*100)
            if args.lossless_loop:
                previews=[scale_export(f,gif_zoom) for f in converted]
                previews[0].save(args.out/'preview.webp',save_all=True,append_images=previews[1:],duration=duration,loop=0,lossless=True,exact=True)
                meta['webp_lossless']=True
    if source_hash!=hashlib.sha256(args.input.read_bytes()).hexdigest():
        raise ValueError('A entrada mudou durante a conversão. Repita a operação.')
    return finalize_report(status='ok')


if __name__=='__main__':
    # Optional project-local packages, after the active Python environment.
    local = Path(__file__).resolve().parent / '.deps'
    if local.is_dir():
        sys.path.append(str(local))
    main()
