import unittest
import numpy as np
from PIL import Image
from tests import test_outline_projection as fixtures
from weft.outline_projection import ink_plan, weak_ink
from weft.outline_source_guard import retain_thin_rim

class SourceGuardTests(unittest.TestCase):
    def test_only_ink_matte_mixtures_are_weak_traces(self):
        bg=np.array([205,217,249],float)
        ink=np.array([35,26,36],float)
        p=np.array([[(bg*.55+ink*.45).astype(int).tolist()+[255],
                     [205,217,249,255],[123,76,137,255]]],np.uint8)
        self.assertEqual(weak_ink(p,ink,bg).tolist(),[[True,False,False]])
    def test_preserves_actual_sampled_line_but_not_without_source(self):
        f=fixtures.OutlineProjectionTests()
        a=f.scene();clean=a.copy();clean[12,7]=clean[12,6]
        now,r=retain_thin_rim(Image.fromarray(a),Image.fromarray(clean),ink_plan(f.master(a),(32,32),(0,0)))
        self.assertIn([7,12],r)
        self.assertEqual(now.getpixel((7,12)),tuple(a[12,7]))
        _,r=retain_thin_rim(Image.fromarray(a),Image.fromarray(clean),ink_plan(f.master(clean),(32,32),(0,0)))
        self.assertNotIn([7,12],r)
if __name__=='__main__':unittest.main()
