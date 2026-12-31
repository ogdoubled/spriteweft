import unittest
from PIL import Image
import numpy as np
from weft.animation_refine import stabilize_animation

class FullRGB(unittest.TestCase):
    def test_no_global_quantization(self):
        a=np.random.default_rng(54).integers(0,255,(3,28,28,4),dtype=np.uint8)
        a[...,3]=255
        a[:,7:17,7:17,:3]=[32,38,49]
        a[1,7:17,7:17,:3]=[35,41,52]
        a[1,19,19]=[243,199,33,120]
        a[1,20,20]=[254,195,115,255]
        frames,stat=stabilize_animation(list(map(Image.fromarray,a)), legacy_indexed=False)
        b=np.stack(list(map(np.asarray,frames)))
        self.assertEqual(stat['mode'],'full_rgb')
        self.assertEqual(tuple(b[1,12,12]),(32,38,49,255))
        self.assertGreater(stat['used_colors'],1200)
        np.testing.assert_array_equal(b[...,3],a[...,3])
        np.testing.assert_array_equal(b[:,19:21,19:21],a[:,19:21,19:21])
        np.testing.assert_array_equal(b[:,:4],a[:,:4])

    def test_displaced_texture_only_recolors_transient(self):
        a=np.zeros((3,30,30,4),np.uint8);a[...,3]=255
        patch=np.random.default_rng(55).integers(34,56,(14,13,1),dtype=np.uint8) + np.array([0,8,17],dtype=np.uint8)
        for i in range(3):a[i,8:22,7+i:20+i,:3]=patch+(3 if i==1 else 0)
        frames,stat=stabilize_animation(list(map(Image.fromarray,a)), match_materials=True, legacy_indexed=False)
        b=np.stack(list(map(np.asarray,frames)))
        np.testing.assert_array_equal(b[1,10:20,10:19,:3],patch[2:12,2:11,:3])
        np.testing.assert_array_equal(b[1,10:20,5:8,:3],a[1,10:20,5:8,:3])
        self.assertGreater(stat['transient_sites'],0)
