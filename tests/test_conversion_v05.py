import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from weft.animation_refine import frame_grid
from weft.grade import area_alpha, inspect
from weft.grid_recover import extract, rank_grid
from weft.palette import limit_colors, snap
from weft.sources import read_source
from spriteweft import convert_frame, main, split


class SamplingTests(unittest.TestCase):
    def test_fractional_alpha_respects_pixel_intersections(self):
        alpha = np.array([[0, 255, 0], [0, 255, 0]], np.uint8)
        for source, shape in [(alpha,(2,1)), (alpha.T,(1,2)), (alpha,(2,2))]:
            np.testing.assert_array_equal(area_alpha(source, shape), np.full(shape[::-1],85))

    def test_thin_halo_outside_core_survives_without_hidden_rgb(self):
        data = np.full((20,20,4), [255,0,0,0], np.uint8)
        data[:,0] = (10,20,30,180)
        im = Image.fromarray(data)
        self.assertEqual(convert_frame(im,(1,1),'preserve').getpixel((0,0)), (10,20,30,9))
        self.assertEqual(convert_frame(im,(1,1),'area').getpixel((0,0)), (0,0,0,0))

    def test_translucent_neighbors_do_not_dominate_foreground(self):
        data = np.full((2,2,4), [255,0,0,1], np.uint8)
        data[1,1] = (10,20,30,255)
        self.assertEqual(convert_frame(Image.fromarray(data),(1,1),'preserve').getpixel((0,0)), (10,20,30,65))

    def test_opaque_reduction_matches_scalar_reference(self):
        rng = np.random.default_rng(100)
        for H,W,h,w in [(24,30,12,15), (19,25,7,11), (42,38,2,2), (119,211,91,176)]:
            a = rng.integers(0,256,(H,W,4),dtype=np.uint8)
            a[...,3] = 255
            out = np.asarray(convert_frame(Image.fromarray(a),(w,h),'preserve'))
            for _ in range(30):
                y,x = rng.integers((h,w))
                sy,sx = H/h,W/w
                def taps(i,s,L):
                    start = max(0, int(np.ceil((i+.12)*s - 0.5)))
                    end = min(L, int(np.floor((i+.88)*s - 0.5)) + 1)
                    if end <= start:
                        return np.array([min(L - 1, max(0, int((i+.5)*s)))], dtype=int)
                    return np.linspace(start,end-1,min(13,end-start),dtype=int)
                yy,xx = np.meshgrid(taps(y,sy,H),taps(x,sx,W),indexing='ij')
                pixels = a[yy,xx,:3].reshape(-1,3)
                d2 = ((xx+.5-(x+.5)*sx)/sx)**2 + ((yy+.5-(y+.5)*sy)/sy)**2
                cost = np.abs(pixels-np.median(pixels,axis=0)).sum(1)-9*np.exp(-3.2*d2.ravel())
                np.testing.assert_array_equal(out[y,x,:3],pixels[cost.argmin()])

    def test_exact_grid_and_animation_keep_native_rgba(self):
        data = np.random.default_rng(3).integers(0,256,(15,19,4),dtype=np.uint8)
        data[3,3] = (55,78,99,0)
        for factor in (2,4,6):
            im = Image.fromarray(data).resize((19*factor,15*factor), Image.Resampling.NEAREST)
            result = rank_grid([im], (4,512))
            self.assertTrue(result['chosen']['exact'])
            np.testing.assert_array_equal(extract(im,result['chosen']),data)
            self.assertEqual(inspect(im)['chosen']['size'], [19,15])
            decision = frame_grid([im,im], (4,512))
            self.assertEqual(decision['status'],'supported')
            self.assertEqual(decision['chosen']['size'],[19,15])

    def test_area_vote_cannot_resurrect_hidden_rgb(self):
        # 5% visible pixels must become transparent under true area coverage (fixing 3x3 aliasing bug).
        sparse = np.full((10,10,4), [255,0,255,0], np.uint8)
        for y,x in [(2,2),(2,5),(2,7),(7,2),(7,7)]:
            sparse[y,x] = [12,19,29,255]
        self.assertEqual(extract(Image.fromarray(sparse),dict(size=[1,1],offset_px=[0,0]),'area').getpixel((0,0)),(0,0,0,0))
        # Legacy 3x3 sampler kept strictly for benchmarking compatibility.
        self.assertEqual(extract(Image.fromarray(sparse),dict(size=[1,1],offset_px=[0,0]),'area',sampler='legacy3x3').getpixel((0,0)),(12,19,29,255))
        # 55% visible pixels become opaque using visible RGB, never hidden magenta.
        a = np.full((10,10,4), [255,0,255,0], np.uint8)
        a[:5, :] = [12,19,29,255]
        a[5, :5] = [12,19,29,255]
        im = extract(Image.fromarray(a),dict(size=[1,1],offset_px=[0,0]),'area')
        self.assertEqual(im.getpixel((0,0)),(12,19,29,255))

    def test_wide_exact_grids_do_not_require_splitting_the_artwork(self):
        data = np.random.default_rng(25).integers(0,256,(16,576,4),dtype=np.uint8)
        im = Image.fromarray(data).resize((1152,32), Image.Resampling.NEAREST)
        result = rank_grid([im], (4,512), extended_exact=True)
        self.assertEqual(result['chosen']['size'], [576,16])
        np.testing.assert_array_equal(convert_frame(im,(576,16),'preserve'),data)
        expected = data.copy()
        expected[expected[...,3]<128] = 0
        expected[...,3][expected[...,3]>=128] = 255
        np.testing.assert_array_equal(extract(im,result['chosen'],'area'),expected)

    def test_explicit_palette_and_shared_limit(self):
        raw = np.random.default_rng(5).integers(0,256,(2,80,100,4),dtype=np.uint8)
        raw[0,0,0] = [254,0,0,255]
        frames = [Image.fromarray(a) for a in raw]
        mapped,_ = snap(frames[0],[(255,0,0),(0,0,0)])
        self.assertEqual(mapped.getpixel((0,0)),(255,0,0,255))
        result,info = limit_colors(frames,16)
        data = np.stack([np.asarray(f) for f in result])
        np.testing.assert_array_equal(data[...,3],raw[...,3])
        mask = raw[...,3]>0
        np.testing.assert_array_equal(data[~mask],raw[~mask])
        colors = set(map(tuple,data[mask,:3]))
        self.assertLessEqual(len(colors),16)
        self.assertTrue(colors <= set(map(tuple,raw[mask,:3])))
        self.assertEqual(len(colors),info['used_colors'])
        empty,meta = limit_colors([Image.new('RGBA',(2,2))],4)
        self.assertEqual(meta['used_colors'],0)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.frames = [Image.new('RGBA',(12,8),c) for c in ('red','green','blue','yellow')]

    def call(self, source, out, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main([str(source),'--out',str(out),*args])

    def test_animated_formats_time_order_and_separate_frames(self):
        for fmt in ('gif','png','webp'):
            with self.subTest(fmt=fmt):
                src = self.folder/('in.'+fmt)
                dst = self.folder/fmt
                duration = [50,60,90,100]
                self.frames[0].save(src, save_all=True, append_images=self.frames[1:],
                                    lossless=True, duration=duration, loop=0)
                original = src.read_bytes()
                self.call(src,dst,'--layout','2x2','--period','2','--frames','--lossless-loop')
                report = json.loads((dst/'report.json').read_text(encoding='utf8'))
                self.assertEqual(report['duration_ms'],duration)
                self.assertEqual(report['slot_size'],[6,4])
                self.assertEqual(src.read_bytes(),original)
                for i, path in enumerate(sorted((dst/'frames').glob('*.png'))):
                    with Image.open(path) as frame:
                        self.assertEqual(frame.getpixel((0,0)), self.frames[i].getpixel((0,0)))
                self.assertEqual(len(list((dst/'frames').glob('*.png'))),4)
                for fmt_out in ('gif','webp'):
                    with Image.open(dst/('preview.'+fmt_out)) as seq:
                        self.assertEqual(seq.n_frames,4)
                        for i,t in enumerate(duration):
                            seq.seek(i)
                            seq.load()
                            self.assertEqual(seq.info['duration'],t)

    def test_apng_poster_skipped_and_odd_timings_use_webp(self):
        src = self.folder/'input.png'
        self.frames[0].save(src,save_all=True,append_images=self.frames[1:],default_image=True,duration=[33,34,33])
        im,layout,times = read_source(src)
        self.assertEqual(times,[33,34,33])
        self.assertEqual(split(im,layout)[0].tobytes(),self.frames[1].tobytes())
        dst = self.folder/'out'
        self.call(src,dst,'--export-only')
        self.assertFalse((dst/'preview.gif').exists())
        self.assertEqual(read_source(dst/'preview.webp')[2],times)

    def test_late_encoder_failure_leaves_no_partial_output(self):
        src = self.folder/'input.png'
        self.frames[0].save(src)
        out = self.folder/'out'
        with patch('spriteweft.render_gif',side_effect=OSError('encoder failure')):
            with self.assertRaises(SystemExit):
                self.call(src,out,'--export-only','--frame-ms','100')
        self.assertEqual(list(self.folder.iterdir()),[src])
        self.call(src,out,'--export-only','--layout','2x1','--frame-ms','70')
        with self.assertRaises(SystemExit):
            self.call(src,out,'--period','2')
        report = json.loads((out/'report.json').read_text(encoding='utf8'))
        self.assertEqual(report['duration_ms'],[70,70])

    def test_reject_invalid_values(self):
        src = self.folder/'input.png'
        self.frames[0].save(src)
        out = self.folder/'out'
        for args in [('--period','0'),('--size','200x200'),('--period','2','--colors','1'),
                     ('--export-only','--frame-ms','17'),('--diagnose','--frames')]:
            with self.assertRaises(SystemExit):
                self.call(src,out,*args)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
