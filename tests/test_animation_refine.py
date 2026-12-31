"""Regression tests for the optional animation pipeline."""
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import json
from PIL import Image
import numpy as np
from weft.animation_refine import stabilize_animation, frame_grid, pad_slots
from spriteweft import export_scale, scale_export

class AnimationPipeline(unittest.TestCase):
    def test_size_and_export_integer(self):
        a=np.zeros((2,2,4),np.uint8)
        a[1,1]=[3,92,19,255]
        self.assertEqual(export_scale('1200%'),1200)
        b=np.asarray(scale_export(Image.fromarray(a),12))
        np.testing.assert_array_equal(b[::12,::12],a)
        np.testing.assert_array_equal(b,np.repeat(np.repeat(a,12,axis=0),12,axis=1))

    def test_palette_geometry_and_movement(self):
        rgba=[]
        for n in range(5):
            a=np.zeros((24,28,4),np.uint8)
            a[4:20,4:21]=[100+n,62+n,138+n,255]
            a[10:13,10:13]=[10,225,240,255] if n==2 else [175,150,110,255]
            a[5,23+n]=[245,210,20,255]
            rgba.append(a)
        z,metadata=stabilize_animation([Image.fromarray(a) for a in rgba])
        q=np.stack([np.asarray(x) for x in z])
        keep=np.stack(rgba)
        np.testing.assert_array_equal(q[...,3],keep[...,3])
        self.assertEqual(len(np.unique(q[:,7,8,:3],axis=0)),1)
        self.assertGreater(np.linalg.norm(q[2,11,11,:3].astype(float)-q[0,11,11,:3]),70)
        self.assertGreater(metadata['changed_pixel_colors'],0)
        self.assertTrue(set(map(tuple,q[q[...,3]==255,:3]))<=set(map(tuple,metadata['common_palette'])))

    def test_calculate_grid_with_distinct_origins(self):
        rng=np.random.default_rng(47)
        a=Image.fromarray(rng.integers(0,255,(16,16,3),dtype='uint8')).resize((64,64),Image.Resampling.NEAREST).convert('RGBA')
        fs=[]
        for i in (0,1,2):
            dst=Image.new('RGBA',(64,64))
            dst.paste(a,(i,0));fs.append(dst)
        r=frame_grid(pad_slots(fs),bounds=(13,19))
        self.assertEqual(r['chosen']['size'],[16,16])
        self.assertEqual(r['status'],'supported')
        self.assertEqual(len(set(round(k['offset_px'][0])%4 for k in r['per_frame'])),3)

    def test_cli_animation_and_lossless_preview(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root); p=root/'source.png'
            s=Image.new('RGBA',(48,24))
            s.paste(Image.new('RGBA',(12,14),(180,60,20,255)),(4,5))
            s.paste(Image.new('RGBA',(12,14),(185,62,20,255)),(28,5))
            s.paste(Image.new('RGBA',(4,4),(250,250,30,255)),(42,2))
            s.save(p); original=p.read_bytes()
            subprocess.run([sys.executable,str((Path(__file__).resolve().parents[1] / 'spriteweft.py')),str(p),
                '--out',str(root/'out'),'--layout','2x1','--size','12x12','--animation-refine',
                '--export-scale','100','--durations','150,350','--lossless-loop'],check=True,capture_output=True)
            self.assertEqual(p.read_bytes(),original)
            r=json.loads((root/'out'/'report.json').read_text())
            self.assertEqual(r['duration_ms'],[150,350])
            self.assertIn('temporal_palette',r)
            self.assertEqual(r['slot_size'],[12,12])
            with Image.open(root/'out'/'preview.webp') as g:self.assertEqual(g.n_frames,2)

if __name__=='__main__':unittest.main()
