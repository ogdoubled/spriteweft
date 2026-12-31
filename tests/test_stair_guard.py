import unittest
import numpy as np
from PIL import Image
from weft.outline_projection import ink_plan
from weft.stair_guard import thin_steps

class StairTests(unittest.TestCase):
    def example(self):
        a=np.zeros((30,30,4),np.uint8);a[:]=(205,215,248,255)
        for y,x in ((11,16),(12,16),(13,15),(14,15)):
            a[y,x]=(35,28,37,255)
        return a
    def master(self,a):
        return Image.fromarray(a).resize((180,180),Image.Resampling.NEAREST)
    def test_exact_elbow_diagram(self):
        clean=self.example();raw=clean.copy()
        raw[12,15]=(35,28,37,255)
        p=ink_plan(self.master(clean),(30,30),(0.,0.))
        out,r=thin_steps(Image.fromarray(raw),p)
        self.assertEqual(r,[[15,12]])
        np.testing.assert_array_equal(out,clean)
    def test_curve_with_two_diagonal_tangents(self):
        clean=self.example()
        # The first arm leads into the corner sideways; the second
        # continues diagonally rather than along the tangent axis.
        clean[:]=(205,215,248,255)
        for y,x in ((11,14),(11,15),(12,16),(13,17),(14,18)):
            clean[y,x]=(35,28,37,255)
        raw=clean.copy();raw[12,15]=(35,28,37,255)
        p=ink_plan(self.master(clean),(30,30),(0.,0.))
        out,r=thin_steps(Image.fromarray(raw),p)
        self.assertEqual(r,[[15,12]])
        np.testing.assert_array_equal(out,clean)
    def test_real_corner_is_not_a_stair(self):
        a=self.example();a[:]=(205,215,248,255)
        a[12,10:16]=(35,28,37,255);a[12:20,15]=(35,28,37,255)
        p=ink_plan(self.master(a),(30,30),(0.,0.))
        o,r=thin_steps(Image.fromarray(a),p)
        self.assertEqual(r,[])
        np.testing.assert_array_equal(o,a)
    def test_clean_diagonal_stair_is_not_trimmed(self):
        a=self.example()
        p=ink_plan(self.master(a),(30,30),(0.,0.))
        o,r=thin_steps(Image.fromarray(a),p)
        self.assertEqual(r,[])
        np.testing.assert_array_equal(o,a)
if __name__=='__main__':unittest.main()
