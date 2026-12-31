import unittest
import numpy as np
from PIL import Image
from weft.seam_cleanup import fit, finish_seams

class SeamTests(unittest.TestCase):
    def test_mixed_strip_at_material_seam_not_skin_shading(self):
        a=np.zeros((32,32,4),np.uint8);a[:]=(93,93,93,255)
        a[8:24,8:15]=(54,37,68,255)
        a[10:22,15]=(96,54,54,255)
        a[10:22,16]=(130,88,84,255)
        a[8:24,17:24]=(250,210,192,255)
        a[16,20]=(221,158,143,255)
        o,r=finish_seams(Image.fromarray(a))
        b=np.array(o)
        self.assertIn([16,15],r['internal_blend_xy'])
        np.testing.assert_array_equal(b[15,16],a[15,17])
        np.testing.assert_array_equal(b[15,15],a[15,15])
        np.testing.assert_array_equal(b[16,20],a[16,20])
    def test_hanging_ink_loses_only_tip(self):
        a=np.zeros((30,30,4),np.uint8);a[:]=(93,93,93,255)
        a[8:16,8:17]=(139,107,74,255)
        a[15,13]=(22,18,21,255)
        a[16,13]=(23,18,20,255)
        b,r=finish_seams(Image.fromarray(a))
        # Two full colored flanks in the row above are an intentional hem;
        # the hanging ink rule needs an off-axis bend on exactly one side.
        self.assertNotIn([13,16],r['contour_nib_xy'])
        a[15,14:17]=(93,93,93,255)
        b,r=finish_seams(Image.fromarray(a))
        self.assertIn([13,16],r['contour_nib_xy'])
        np.testing.assert_array_equal(np.array(b)[15,13],a[15,13])
    def test_ground_shadow_and_ink_mixture(self):
        a=np.zeros((40,40,4),np.uint8);a[:]=(94,94,94,255)
        a[29:34,6:34]=(69,69,69,255)
        a[10:29,15:24]=(73,49,116,255)
        a[27:29,15:24]=(24,22,24,255)
        a[29,20]=(53,52,53,255)
        b,r=finish_seams(Image.fromarray(a))
        self.assertIn([20,29],r['shadow_spill_xy'])
        np.testing.assert_array_equal(np.array(b)[29,20],a[30,20])
        np.testing.assert_array_equal(np.array(b)[28,20],a[28,20])
if __name__=='__main__':unittest.main()
