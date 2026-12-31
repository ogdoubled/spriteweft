import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from PIL import Image
from weft.conversion_cleanup import edge_spill

class ConversionTests(unittest.TestCase):
    def test_real_alpha_edge_but_not_detached_glow(self):
        A=np.zeros((30,30,4),np.uint8)
        A[8:23,8:22]=(110,42,88,255)
        A[10:21,22]=(110,42,88,95)
        A[4:6,13:17]=(190,140,37,115)
        out,rep=edge_spill(Image.fromarray(A))
        self.assertIn([22,15],rep['rgba_fringe_xy'])
        o=np.array(out)
        self.assertEqual(o[15,22,3],0)
        np.testing.assert_array_equal(A[4:6,13:17],o[4:6,13:17])
        np.testing.assert_array_equal(A[8:23,8:22],o[8:23,8:22])
    def test_baked_color_fringe_is_distinct_from_alpha(self):
        A=np.full((30,30,4),255,np.uint8)
        A[:,:,:3]=100
        A[8:23,8:22,:3]=(102,30,65)
        A[10:21,22,:3]=(101,82,91)
        A[15,24,:3]=(125,125,100)
        out,rep=edge_spill(Image.fromarray(A))
        o=np.array(out)
        self.assertIn([22,15],rep['matte_fringe_xy'])
        self.assertEqual(rep['rgba_fringe_xy'],[])
        np.testing.assert_array_equal(o[15,24],A[15,24])
        self.assertEqual(o[15,22].tolist(),[100,100,100,255])
    def test_command_from_master_cleans_before_export_without_touching_input(self):
        A=np.zeros((24,24,4),np.uint8)
        A[6:19,6:19]=(110,42,88,255)
        A[8:17,19]=(110,42,88,95)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); master=root/'master.png'; dst=root/'out'
            Image.fromarray(A).resize((96,96),Image.Resampling.NEAREST).save(master)
            before=master.read_bytes()
            subprocess.run([sys.executable,'-B',str((Path(__file__).resolve().parents[1] / 'spriteweft.py')),
                            str(master),'--period','4','--clean-pixel-art','--export-scale','800%','--out',str(dst)],
                           check=True,capture_output=True)
            rep=json.loads((dst/'report.json').read_text())
            self.assertEqual(rep['mode'],'guided-conversion')
            self.assertEqual(rep['edge_audit']['mode'],'conversion-cleanup')
            self.assertIn([19,12],rep['edge_audit']['frames'][0]['rgba_fringe_xy'])
            self.assertEqual(master.read_bytes(),before)
            o=np.array(Image.open(dst/'spritesheet.png'))
            self.assertEqual(o.shape[:2],(192,192))
            self.assertTrue(np.all(o[96:104,152:160,3]==0))

if __name__=='__main__':unittest.main()
