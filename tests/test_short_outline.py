import unittest
import numpy as np
from tests import test_outline_projection as fixtures
from weft.outline_projection import ink_plan
from weft.short_outline import gap_pairs

class PairTests(unittest.TestCase):
    def test_two_missing_cells(self):
        f=fixtures.OutlineProjectionTests()
        a=f.scene();out=a.copy()
        out[12:14,7]=out[12:14,6]
        done=gap_pairs(out,ink_plan(f.master(a),(32,32),(0,0)))
        self.assertEqual(done,[[[7,12],[7,13]]])
        np.testing.assert_array_equal(out,a)
    def test_two_cells_deliberately_open(self):
        f=fixtures.OutlineProjectionTests()
        a=f.scene();a[12:14,7]=a[12:14,6];out=a.copy()
        done=gap_pairs(out,ink_plan(f.master(a),(32,32),(0,0)))
        self.assertEqual(done,[])
        np.testing.assert_array_equal(out,a)
if __name__=='__main__':unittest.main()
