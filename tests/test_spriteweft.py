import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from spriteweft import split, prep, combine, convert_frame, export_scale, scale_export

class SpriteWeftTests(unittest.TestCase):
    def test_layout_roundtrip_preserves_order(self):
        frames=[Image.new('RGBA',(4,3),(20*i,40,90,255)) for i in range(8)]
        atlas=combine(frames,(4,2))
        self.assertEqual([im.tobytes() for im in frames],[im.tobytes() for im in split(atlas,(4,2))])

    def test_observed_original_color_for_reinstated_center(self):
        raw=np.zeros((6,6,4),dtype=np.uint8)
        raw[1,1]=[173,91,12,255]
        image=Image.fromarray(raw)
        center=np.asarray(convert_frame(image,(2,2),'center'))
        area=np.asarray(convert_frame(image,(2,2),'area'))
        self.assertEqual(center[0,0].tolist(),[173,91,12,255])
        self.assertEqual(int(area[0,0,3]),0)

    def test_shared_period_pads_instead_of_stretching(self):
        raw=Image.new('RGBA',(9,8))
        before=raw.tobytes()
        out,padded,target,_=prep(raw,(2,1),None,3,'center')
        self.assertEqual([im.size for im in padded],[(6,9)]*2)
        self.assertEqual(target,(2,3))
        self.assertEqual(before,raw.tobytes())

    def test_preserve_passes_native_without_change(self):
        image=Image.new('RGBA',(4,5),(50,60,70,155))
        self.assertEqual(image.tobytes(),convert_frame(image,image.size,'preserve').tobytes())

    def test_limits_reject_enlarging_and_bad_layout(self):
        image=Image.new('RGBA',(4,4))
        with self.assertRaises(ValueError):convert_frame(image,(5,8),'area')
        with self.assertRaises(ValueError):split(image,(5,1))

    def test_scale_preserves_every_rgba_channel_in_blocks(self):
        raw=np.array([[[127,70,30,0],[2,3,4,128]],[[14,80,0,255],[0,90,110,255]]],dtype=np.uint8)
        self.assertEqual(export_scale('800%'),800)
        with self.assertRaises(argparse.ArgumentTypeError):export_scale('150%')
        expanded=np.asarray(scale_export(Image.fromarray(raw),8))
        np.testing.assert_array_equal(expanded,np.repeat(np.repeat(raw,8,axis=0),8,axis=1))

    def test_export_only_cli_preserves_grid_and_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'input.png'
            out=Path(tmp)/'out'
            atlas=combine([Image.new('RGBA',(4,4),'red'),Image.new('RGBA',(4,4),'blue')],(2,1))
            atlas.save(source)
            original=source.read_bytes()
            subprocess.run([sys.executable,'-B',str((Path(__file__).resolve().parents[1] / 'spriteweft.py')),str(source),
                            '--out',str(out),'--layout','2x1','--export-only','--export-scale','800%',
                            '--durations','60,100'],check=True,capture_output=True)
            self.assertEqual(source.read_bytes(),original)
            with Image.open(out/'spritesheet.png') as png:
                self.assertEqual(png.size,(64,32))
                self.assertEqual(png.convert('RGBA').resize(atlas.size,Image.Resampling.NEAREST).tobytes(),atlas.tobytes())
            with Image.open(out/'preview.gif') as gif:
                self.assertEqual(gif.size,(32,32))
                self.assertEqual(gif.n_frames,2)
                self.assertEqual(gif.info['duration'],60)
                gif.seek(1)
                self.assertEqual(gif.info['duration'],100)
            meta=json.loads((out/'report.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['slot_size'],[4,4])
            self.assertEqual(meta['export_slot_size'],[32,32])

if __name__=='__main__':unittest.main()
