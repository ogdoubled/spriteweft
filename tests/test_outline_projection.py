import unittest
import numpy as np
from PIL import Image
from weft.outline_projection import ink_plan,project

class OutlineProjectionTests(unittest.TestCase):
    def scene(self):
        a=np.zeros((32,32,4),np.uint8);a[:]=(203,214,243,255)
        a[7:25,7:25]=(42,28,38,255)
        a[8:24,8:24]=(250,219,203,255)
        return a
    def master(self,a):
        return Image.fromarray(a).resize((192,192),Image.Resampling.NEAREST)
    def test_local_snapping_preserves_one_pixel_dark_trace(self):
        g=self.scene()
        a=g.copy();a[12,7]=a[12,6]
        source=np.array(self.master(g))
        # The guide stroke clips into the adjacent cell by two raw pixels.
        source[72:78,42:44]=source[72:78,41:42]
        out,r=project(Image.fromarray(a),ink_plan(Image.fromarray(source),(32,32),(0,0)))
        self.assertIn([7,12],r['seeds_xy'])
        self.assertEqual(out.getpixel((7,12)),tuple(g[12,7]))
        self.assertEqual(out.size,(32,32))
    def test_do_not_invent_a_gap_connection(self):
        g=self.scene();g[12,7]=g[12,6]
        o,r=project(Image.fromarray(g),ink_plan(self.master(g),(32,32),(0,0)))
        self.assertNotIn([7,12],r['seeds_xy'])
        self.assertEqual(o.getpixel((7,12)),tuple(g[12,7]))
    def test_existing_continuous_dark_cell_gets_guard(self):
        g=self.scene()
        _,r=project(Image.fromarray(g),ink_plan(self.master(g),(32,32),(0,0)))
        self.assertIn([7,12],r['anchor_xy'])
        self.assertEqual(r['seeds_xy'],[])
if __name__=='__main__':unittest.main()
