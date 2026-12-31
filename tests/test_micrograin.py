import unittest
import numpy as np
from weft.micrograin import denoise_grain

class MicrograinTest(unittest.TestCase):
    def test_noise_removed_but_outline_and_spark_untouched(self):
        f=np.tile([26,38,52,255],(1,25,25,1)).astype(np.uint8)
        f[0,7,7,:3]=[31,43,57]
        f[0,14,15,:3]=[247,187,30]
        f[0,19,:,0:3]=[2,3,9]
        f[0,6,19,3]=0
        g,m=denoise_grain(f)
        self.assertTrue(m['changed'])
        np.testing.assert_array_equal(g[0,7,7],f[0,8,8])
        np.testing.assert_array_equal(g[0,14,15],f[0,14,15])
        np.testing.assert_array_equal(g[0,18:21],f[0,18:21])
        np.testing.assert_array_equal(g[...,3],f[...,3])
    def test_ordered_dither_preserved(self):
        y,x=np.indices((24,24))
        f=np.tile([40,60,80,255],(1,24,24,1)).astype(np.uint8)
        f[0,(x+y)%2==0,:3]+=3
        g,_=denoise_grain(f)
        np.testing.assert_array_equal(g,f)
    def test_no_global_color_cap(self):
        f=np.random.default_rng(9).integers(0,255,(1,28,28,4),dtype=np.uint8)
        f[...,3]=255
        g,_=denoise_grain(f)
        self.assertGreater(len(np.unique(g.reshape(-1,4),axis=0)),750)
