import unittest
import numpy as np
from PIL import Image
from weft.micro_audit import inspect_micro
class MicroTests(unittest.TestCase):
    def fixture(self):
        a=np.full((32,32,4),94,np.uint8);a[:,:,3]=255
        a[8:24,8:24,:3]=(169,110,37)
        a[8:24,8,:3]=(22,19,26);a[23,8:24,:3]=(22,19,26)
        return a
    def master(self,a):
        return Image.fromarray(a).resize((128,128),Image.Resampling.NEAREST)
    def test_repairs_unsupported_step_but_not_supported_tip(self):
        src=self.fixture()
        src[16,7,:3]=(22,19,26)   # one-cell intentional protrusion
        a=src.copy();a[12,7,:3]=(22,19,26)
        new,r=inspect_micro(a,self.master(src))
        self.assertIn([7,12],r['micro_step_xy']+r['micro_tip_xy'])
        np.testing.assert_array_equal(new[16,7],src[16,7])
        np.testing.assert_array_equal(new[12,7],src[12,7])
    def test_clusters_only_report_and_preserve_supported_highlight(self):
        src=self.fixture();src[15,17,:3]=(237,229,160)
        a=src.copy();a[19,13,:3]=(33,31,38)
        new,r=inspect_micro(a,self.master(src))
        self.assertIn([13,19],r['cluster_review_xy'])
        self.assertNotIn([17,15],r['cluster_review_xy'])
        np.testing.assert_array_equal(new,a)
    def test_guard_rejects_shifted_master(self):
        src=self.fixture()
        new,r=inspect_micro(src,self.master(np.roll(src,8,axis=1)))
        self.assertEqual(r['shape_reference_status'],'alignment-not-supported')
        np.testing.assert_array_equal(new,src)
if __name__=='__main__':unittest.main()
