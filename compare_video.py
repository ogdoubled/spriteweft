"""Synchronize an atlas with the corresponding consecutive, decoded reference frames."""
import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw
from spriteweft import split, size

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path)
    p.add_argument('atlas',type=Path)
    p.add_argument('--layout',type=size,required=True)
    p.add_argument('--start-frame',type=int,required=True,help='Primeiro quadro decodificado, a partir de 1.')
    p.add_argument('--frame-ms',type=int,required=True,help='Duração de cada quadro, em múltiplos de 10 ms.')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not 1 <= a.start_frame or not 20 <= a.frame_ms <= 60000 or a.frame_ms%10 or a.out.exists():
        p.error('Confira quadro inicial, duração e use um arquivo de saída novo.')
    with Image.open(a.atlas) as atlas:
        cols,rows=a.layout
        if atlas.width%cols or atlas.height%rows:
            p.error('O atlas precisa ter slots iguais.')
        frames=split(atlas.convert('RGBA'),a.layout)
    w,h=frames[0].size
    if len(frames)*(2*w+30)*(h+60)>30_000_000:
        p.error('Para o comparativo, use o atlas na resolução nativa (100%).')
    first=a.start_frame-1
    last=first+len(frames)-1
    vf=f"select='between(n,{first},{last})',scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2"
    try:
        data=subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(a.video),'-vf',vf,
                             '-fps_mode','passthrough','-frames:v',str(len(frames)),'-pix_fmt','rgb24',
                             '-threads','1','-f','rawvideo','pipe:1'],check=True,capture_output=True).stdout
    except FileNotFoundError:
        p.error('Instale o FFmpeg para gerar o comparativo.')
    except subprocess.CalledProcessError as exc:
        p.error(exc.stderr.decode(errors='replace').strip())
    stride=w*h*3
    if len(data)!=stride*len(frames):
        p.error('O vídeo não contém todos os quadros do intervalo solicitado.')
    pics=[]
    for i,frame in enumerate(frames):
        reference=Image.frombytes('RGB',(w,h),data[i*stride:(i+1)*stride])
        board=Image.new('RGB',(2*w+30,h+58),'#182338')
        draw=ImageDraw.Draw(board)
        draw.text((10,7),'VIDEO ORIGINAL',fill='white',font_size=16)
        draw.text((w+20,7),f'NOSSA VERSAO - {w}x{h}',fill='white',font_size=16)
        draw.text((10,h+36),f'Quadro {a.start_frame+i} do video - {a.frame_ms} ms',fill='#bccce0',font_size=13)
        board.paste(reference,(10,29))
        board.paste(frame,(w+20,29),frame.getchannel('A'))
        pics.append(board)
    # One palette across the loop. No GIF dithering.
    sample=Image.new('RGB',(pics[0].width,pics[0].height*len(pics)))
    for i,image in enumerate(pics):
        sample.paste(image,(0,i*image.height))
    palette=sample.quantize(256)
    ims=[im.quantize(palette=palette,dither=Image.Dither.NONE) for im in pics]
    ims[0].save(a.out,save_all=True,append_images=ims[1:],loop=0,duration=a.frame_ms,disposal=1,optimize=True)
    with Image.open(a.out) as written:
        if written.n_frames!=len(frames):
            raise SystemExit('O GIF combinou quadros idênticos; verifique os tempos e o intervalo.')

if __name__=='__main__':
    main()
