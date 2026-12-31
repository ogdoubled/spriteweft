import unittest
import numpy as np
from weft.material_palette import stabilize_materials

class TestMaterialPalette(unittest.TestCase):
    def test_color_drift_with_moving_form(self):
        a=np.zeros((2,32,32,4),np.uint8)
        a[...,3]=255
        a[0,8:24,8:24,:3]=[32,48,69]
        a[1,8:24,10:26,:3]=[35,51,72]
        b,m=stabilize_materials(a)
        self.assertTrue(np.array_equal(b[1,14:18,16:20,:3],a[0,14:18,16:20,:3]))
        self.assertEqual(tuple(b[1,15,9,:3]),(0,0,0))
        self.assertTrue(np.array_equal(b[...,3],a[...,3]))
        self.assertGreater(m['pixels'],0)
    def test_keep_intentional_flash_and_alpha(self):
        a=np.full((2,32,32,4),50,np.uint8)
        a[...,3]=255
        a[:,10:12,8:11,3]=120
        a[1,18:22,18:22,:3]=[248,195,61]
        b,_=stabilize_materials(a)
        self.assertTrue(np.array_equal(a,b))
    def test_picks_observed_swatch(self):
        a=np.empty((2,16,16,4),np.uint8)
        a[0]=[20,32,44,255]
        a[1]=[24,37,48,255]
        b,_=stabilize_materials(a)
        self.assertTrue({tuple(x) for x in b.reshape(-1,4)} <= {tuple(x) for x in a.reshape(-1,4)})
