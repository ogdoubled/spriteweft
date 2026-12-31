import unittest
import numpy as np
from weft.strict_audit import strict_outline

class StrictStyleTests(unittest.TestCase):
    def setUp(self):
        self.a=np.zeros((26,26,4),np.uint8);self.a[:]=(94,94,94,255)
        self.t=np.ones((26,26),np.uint8)
        self.cover=np.zeros((26,26),float)
    def ink(self,y,x,c=(22,20,29)):
        self.t[y,x]=0;self.a[y,x,:3]=c;self.cover[y,x]=1
    def test_dark_tail_shortens_even_if_in_master(self):
        for y in (12,13):
            for x in (11,12,13):self.ink(y,x)
        self.ink(12,11,(49,37,71))
        self.ink(14,13)
        _,r=strict_outline(self.a,self.t,self.cover,[])
        self.assertIn([13,14],r['strict_line_end_xy'])
    def test_thin_stroke_is_not_a_terminal_overhang(self):
        for y in range(9,15):self.ink(y,13)
        out,r=strict_outline(self.a,self.t,self.cover,[])
        self.assertEqual(r['strict_outline_xy'],[])
        np.testing.assert_array_equal(out,self.a)
    def test_never_break_a_bridge_even_if_reviewed(self):
        for x in range(10,17):self.ink(12,x)
        out,r=strict_outline(self.a,self.t,self.cover,[[13,12]])
        self.assertNotIn([13,12],r['strict_outline_xy'])
        np.testing.assert_array_equal(out,self.a)
    def test_clear_an_ink_nib_at_a_notch(self):
        for x in (10,11,12,14):self.ink(13,x)
        for x in range(10,16):self.ink(12,x,(45,44,50))
        self.ink(11,12,(74,60,84))
        _,r=strict_outline(self.a,self.t,self.cover,[])
        self.assertIn([12,13],r['strict_line_end_xy'])

if __name__=='__main__':unittest.main()
