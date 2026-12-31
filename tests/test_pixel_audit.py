import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from weft.pixel_audit import repair

class AuditTests(unittest.TestCase):
    def fixture(self):
        a=np.full((24,24,4),95,np.uint8);a[:,:,3]=255
        a[7:17,7:17,:3]=(180,122,60)
        a[7:17,15:17,:3]=(15,16,24)
        a[7:17,17,:3]=(70,70,73)
        return a

    def test_double_outline_and_fringe(self):
        a=self.fixture(); b,r=repair(Image.fromarray(a))
        c=np.asarray(b)
        self.assertIn([17,11],r['fringe_xy'])
        self.assertIn([16,11],r['double_outline_xy'])
        np.testing.assert_array_equal(c[11,15],a[11,15])
        np.testing.assert_array_equal(c[11,16:18],a[11,18:20])
        np.testing.assert_array_equal(c[11,14],a[11,14])

    def test_intentional_one_cell_stays(self):
        a=self.fixture();a[7:17,16:18,:3]=95
        b,_=repair(Image.fromarray(a))
        np.testing.assert_array_equal(np.asarray(b),a)

    def test_alpha_fringe_must_touch_exterior_and_ink(self):
        a=self.fixture();mask=(a[:,:,:3]==95).all(axis=2);a[mask,3]=0
        a[7:17,17,3]=80
        a[12,10,3]=90
        b,r=repair(Image.fromarray(a))
        self.assertEqual(r['background'],'transparent')
        self.assertEqual(np.asarray(b)[11,17,3],0)
        self.assertEqual(np.asarray(b)[12,10,3],90)

    def test_weak_second_ring_is_not_left_in_background(self):
        a=self.fixture()
        # This outer ring is well inside the loose flood-fill color tolerance.
        a[7:17,18,:3]=(88,88,89)
        b,r=repair(Image.fromarray(a))
        self.assertIn([18,11],r['weak_or_multicell_fringe_xy'])
        np.testing.assert_array_equal(np.asarray(b)[11,18],a[11,20])
        np.testing.assert_array_equal(np.asarray(b)[11,14],a[11,14])

    def test_enclosed_open_space_and_horizontal_shadow(self):
        from weft.pixel_audit import exterior
        from weft.shape_audit import surfaces
        a=np.full((68,68,4),95,dtype=np.uint8);a[:,:,3]=255
        a[10:53,16:52,:3]=(89,46,105)
        a[22:44,24:43,:3]=(95,95,95)
        a[21,23:44,:3]=(21,19,23);a[44,23:44,:3]=(21,19,23)
        a[22:44,23,:3]=(21,19,23);a[22:44,43,:3]=(21,19,23)
        a[52:58,12:56,:3]=(70,70,70)
        a[51:53,15:22,:3]=(19,19,20);a[51:53,45:52,:3]=(19,19,20)
        b,m=exterior(a);q=surfaces(a,b,m)
        self.assertFalse(b[30,30])
        self.assertEqual(q[30,30],2)
        self.assertEqual(q[55,30],3)
        self.assertEqual(q[18,30],0)

    def test_guide_preserves_supported_one_pixel_tip(self):
        from weft.shape_audit import supported_tips
        a=np.full((20,20,4),94,dtype=np.uint8);a[:,:,3]=255
        a[8:12,9:15,:3]=(35,27,42)
        a[9,7:9,:3]=(32,24,38)
        s=(a[:,:,0]==94).astype(np.uint8)
        src=a.copy()
        src[9,7]=[94,94,94,255]
        ref=Image.fromarray(src).resize((80,80),Image.Resampling.NEAREST)
        changed=supported_tips(a,ref,s)
        self.assertIn((9,7),changed)
        self.assertNotIn((9,8),changed)

    def test_complex_background_abstains(self):
        a=np.random.default_rng(14).integers(0,256,(25,25,4),dtype=np.uint8);a[:,:,3]=255
        b,r=repair(Image.fromarray(a))
        self.assertEqual(r['background'],'complex-background')
        np.testing.assert_array_equal(np.asarray(b),a)

    def test_cli_report_keeps_original_pixels(self):
        script=(Path(__file__).resolve().parents[1] / 'spriteweft.py')
        a=self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder); Image.fromarray(a).save(p/'original.png')
            subprocess.run([sys.executable,str(script),str(p/'original.png'),'--export-only','--audit-edges','report','--out',str(p/'test')],check=True,capture_output=True)
            with Image.open(p/'test'/'spritesheet.png') as b:
                np.testing.assert_array_equal(np.asarray(b.convert('RGBA')),a)
            j=json.loads((p/'test'/'report.json').read_text())
            self.assertTrue(j['edge_audit']['frames'][0]['double_outline_xy'])

if __name__=='__main__':unittest.main()
