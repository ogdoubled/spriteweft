import unittest
import numpy as np
from PIL import Image
from weft.restore_details import restore

class RestoreTests(unittest.TestCase):
    def fixture(self):
        a=np.full((30,30,4),255,np.uint8)
        a[:,:,:3]=94
        a[6:24,6:24,:3]=(124,55,143)
        return a
    def master(self,a):
        return Image.fromarray(a).resize((180,180),Image.Resampling.NEAREST)
    def test_protected_true_accent_restored_from_master(self):
        a=self.fixture()
        m=a.copy();m[12,14,:3]=(214,163,126)
        o,r=restore(Image.fromarray(a),self.master(m))
        self.assertEqual(r['restored_accent_xy'],[[14,12]])
        np.testing.assert_array_equal(np.asarray(o),m)
    def test_recovers_broken_bridge_but_not_new_speck(self):
        a=self.fixture()
        a[24:27,15,:3]=(124,55,143)
        m=a.copy();a[25,15,:3]=94
        m[26,22,:3]=(90,42,115) # isolated outside the sprite
        o,r=restore(Image.fromarray(a),self.master(m))
        self.assertEqual(r['restored_bridge_xy'],[[15,25]])
        self.assertEqual(tuple(o.getpixel((22,26))[:3]),(94,94,94))
    def test_pinched_gap(self):
        a=self.fixture()
        a[7:20,15,:3]=94
        m=a.copy();a[12,15,:3]=(120,54,145)
        o,r=restore(Image.fromarray(a),self.master(m))
        self.assertEqual(r['restored_gap_xy'],[[15,12]])
        np.testing.assert_array_equal(np.asarray(o),m)
    def test_off_center_minority_does_not_create_loose_speck(self):
        a=self.fixture()
        hi=np.array(self.master(a))
        hi[72:75,84:89,:3]=(215,150,100)
        o,r=restore(Image.fromarray(a),Image.fromarray(hi))
        self.assertNotIn([14,12],r['restored_accent_xy'])
        b=a.copy();b[12,15,:3]=(215,150,100)
        o,r=restore(Image.fromarray(b),Image.fromarray(hi))
        self.assertNotIn([14,12],r['restored_accent_xy'])
    def test_dark_trace_requires_real_connection_in_master(self):
        a=self.fixture()
        a[10:20,9:21,:3]=(244,191,151)
        a[14,10:18,:3]=(55,33,40)
        b=a.copy(); b[14,14,:3]=(241,194,157)
        hi=np.array(self.master(b))
        hi[86:88,84:90,:3]=(55,33,40)
        fixed,r=restore(Image.fromarray(b),Image.fromarray(hi))
        self.assertIn([14,14],r['restored_trace_xy'])
        self.assertEqual(fixed.getpixel((14,14)),tuple(a[14,14]))
        skipped,r=restore(Image.fromarray(b),self.master(b))
        self.assertNotIn([14,14],r['restored_trace_xy'])
        self.assertEqual(skipped.getpixel((14,14)),tuple(b[14,14]))
    def test_wrong_master_not_used(self):
        a=self.fixture()
        _,r=restore(Image.fromarray(a),self.master(np.roll(a,9,axis=1)))
        self.assertEqual(r['status'],'alignment-not-supported')
if __name__=='__main__':unittest.main()
