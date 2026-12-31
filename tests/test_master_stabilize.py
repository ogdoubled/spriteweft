import unittest
import numpy as np
from weft.master_stabilize import stabilize_master
from PIL import Image
import tempfile
from pathlib import Path
from spriteweft import main

class MasterStabilizeTests(unittest.TestCase):
    def sample(self):
        a=np.zeros((3,32,32,4),np.uint8)
        for i in range(3):
            y=6+i
            a[i,y:y+19,6:26]=(120+2*i,100+i,82+i,255)
            a[i,y+5:y+12,12:20]=(170+2*i,141+i,100+i,255)
            a[i,y-1,12:20]=(80,100,130+i,120)
        return a
    def test_preserves_master_alpha_and_pixel_grid(self):
        a=self.sample()
        b,meta=stabilize_master(a)
        self.assertTrue(np.array_equal(a[0],b[0]))
        self.assertTrue(np.array_equal(a[...,3],b[...,3]))
        self.assertTrue(np.array_equal(a[a[...,3]!=255],b[a[...,3]!=255]))
        self.assertGreater(meta['changed_pixel_colors'],0)
        self.assertEqual(meta['palette_cap'],None)
        self.assertTrue(np.all(b[1,15,10,:3]==a[0,14,10,:3]))
    def test_single_frame_rejected(self):
        with self.assertRaises(ValueError):
            stabilize_master(self.sample()[:1])
    def test_cli_native_atlas_and_report(self):
        a=self.sample()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);Image.fromarray(np.concatenate(a,axis=1)).save(p/'input.png')
            main([str(p/'input.png'),'--layout','3x1','--export-only','--master-stabilize','--out',str(p/'out')])
            b=np.asarray(Image.open(p/'out'/'spritesheet.png').convert('RGBA'))
            expected,_=stabilize_master(a)
            self.assertTrue(np.array_equal(b,np.concatenate(expected,axis=1)))
            self.assertFalse((p/'out'/'paleta.gpl').exists())
            with self.assertRaises(SystemExit):
                main([str(p/'input.png'),'--layout','3x1','--export-only','--master-stabilize','--colors','32','--out',str(p/'bad')])
