import unittest
from PIL import Image
import numpy as np
from weft.cluster_contrast import contrast_clusters

class ClusterContrastTests(unittest.TestCase):
    def sample(self):
        a=np.zeros((38,40,4),np.uint8)
        a[7:31,7:33]=(28,22,30,255)
        for x,l in enumerate([50]*3+[57]*3+[70]*3+[82]*3+[96]*3+[103]*7,9):
            a[9:29,x]=(l,l-7,l+13,255)
        a[17,22]=(241,221,117,255)
        return a

    def test_palette_alpha_outline_and_accent(self):
        a=self.sample()
        o,r=contrast_clusters(Image.fromarray(a),'soft');b=np.asarray(o)
        self.assertGreater(r['pixels'],0)
        self.assertTrue(set(map(tuple,b.reshape(-1,4)))<=set(map(tuple,a.reshape(-1,4))))
        np.testing.assert_array_equal(a[:,:,3],b[:,:,3])
        np.testing.assert_array_equal(a[a[:,:,0]==28], b[a[:,:,0]==28])
        np.testing.assert_array_equal(a[17,22],b[17,22])

    def test_no_sharpening_on_flat_color(self):
        a=self.sample()
        a[9:29,9:31]=(90,80,98,255)
        o,r=contrast_clusters(Image.fromarray(a),'bold')
        self.assertEqual(r['pixels'],0)
        np.testing.assert_array_equal(np.asarray(o),a)

    def test_preserves_explicit_palette_limit(self):
        a=self.sample()
        o,r=contrast_clusters(Image.fromarray(a),'soft',palette=[(1,2,3)])
        self.assertEqual(r['pixels'],0)
        np.testing.assert_array_equal(np.asarray(o),a)
if __name__=='__main__':unittest.main()
