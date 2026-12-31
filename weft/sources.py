"""Read still images and composited animation frames without changing the source."""
import io
from pathlib import Path
from PIL import Image, ImageOps
from weft.grade import valid


def _normalize_srgb(im: Image.Image) -> Image.Image:
    """Convert embedded non-sRGB ICC profiles (e.g. Display-P3) to sRGB when available."""
    icc = im.info.get('icc_profile')
    if not icc:
        return im.convert('RGBA')
    try:
        from PIL import ImageCms
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        dst = ImageCms.createProfile('sRGB')
        # Preserve alpha channel explicitly during RGB ICC transform.
        rgba = im.convert('RGBA')
        rgb = ImageCms.profileToProfile(rgba.convert('RGB'), src, dst, outputMode='RGB')
        rgb.putalpha(rgba.getchannel('A'))
        return rgb
    except Exception:
        return im.convert('RGBA')


def read_source(path: Path, layout=None):
    with Image.open(path) as source:
        if source.format not in ('PNG', 'GIF', 'WEBP', 'JPEG'):
            raise ValueError('Use um arquivo PNG, JPEG, GIF ou WebP.')
        valid(source)
        if not getattr(source, 'is_animated', False):
            if source.format in ('JPEG', 'WEBP'):
                ImageOps.exif_transpose(source, in_place=True)
            return _normalize_srgb(source), layout or (1, 1), None
        # A separate APNG poster does not belong to the playback timeline.
        first = int(source.format == 'PNG' and source.info.get('default_image', False))
        count = source.n_frames - first
        if count > 128 or source.width * source.height * count > 40_000_000:
            raise ValueError('A sequência deve ter até 128 quadros e 40 megapixels no total.')
        if layout is None:
            # Prefer a compact sheet with no empty slots, keeping row-major order.
            layout = min(((c, count//c) for c in range(1, count+1) if count % c == 0),
                         key=lambda cr: (max(source.width*cr[0], source.height*cr[1]), cr[1]))
        cols, rows = layout
        if cols * rows != count:
            raise ValueError(f'A animação tem {count} quadros. Ajuste --layout ou deixe a grade automática.')
        image = Image.new('RGBA', (source.width * cols, source.height * rows))
        times = []
        last_dur = source.info.get('duration', 0)
        for i in range(count):
            source.seek(i + first)
            frame = _normalize_srgb(source)
            image.paste(frame, (i % cols * source.width, i // cols * source.height))
            dur = source.info.get('duration', 0)
            if not dur and last_dur:
                dur = last_dur
            else:
                last_dur = dur
            times.append(dur)
        return image, layout, times
