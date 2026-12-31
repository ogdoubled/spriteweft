import json
import unittest
import numpy as np
from weft.contour_audit import repair_contour

class ContourTests(unittest.TestCase):
    def fixture(self):
        sh=(30,30)
        k=np.ones(sh,np.uint8)
        k[6:24,6:19]=0
        core=(k==0).astype(float)
        votes=(9*core).astype(np.uint8)
        out=np.empty(sh+(4,),np.uint8)
        out[:]=(94,94,94,255)
        out[k==0]=(26,24,31,255)
        return out,k,core,votes

    def test_two_cell_band_on_ambiguous_but_straight_master_edge(self):
        out,k,a,c=self.fixture()
        a[8:20,19]=.51
        c[8:20,19]=8
        k[12:14,19]=0
        out[12:14,19]=out[12:14,18]
        res,meta=repair_contour(out,k,a,c)
        self.assertEqual(meta['contour_fix_xy'],[[19,12],[19,13]])
        np.testing.assert_array_equal(res[12:14,19],out[12:14,20])
        json.dumps(meta)

    def test_supported_detail_survives(self):
        out,k,a,c=self.fixture()
        out[13,19]=out[13,18]
        k[13,19]=0
        a[13,19]=.74
        c[13,19]=9
        res,meta=repair_contour(out,k,a,c)
        self.assertIn([19,13],meta['contour_review_xy'])
        np.testing.assert_array_equal(out,res)

    def test_detached_artifact_vs_supported_mark(self):
        out,k,a,c=self.fixture()
        for x,y in ((21,12),(21,17)):
            k[y,x]=0
            out[y,x]=(63,60,71,255)
        a[17,21]=.86
        c[17,21]=9
        res,meta=repair_contour(out,k,a,c)
        self.assertEqual(meta['contour_speck_xy'],[[21,12]])
        np.testing.assert_array_equal(res[12,21],out[12,22])
        np.testing.assert_array_equal(res[17,21],out[17,21])

if __name__=='__main__':unittest.main()
