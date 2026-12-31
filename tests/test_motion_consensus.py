import unittest
import numpy as np
from weft.motion_consensus import stabilize_motion_consensus

def sequence():
    rng=np.random.default_rng(21)
    a=np.zeros((20,20,4),np.uint8)
    a[5:15,5:15,:3]=rng.integers(45,178,(10,10,3),dtype=np.uint8)
    a[5:15,5:15,3]=255
    a[4,7]=[132,90,40,128]
    b=np.roll(a,(1,2),(0,1));m=b[...,3]==255
    b[m,:3]=np.clip(b[m,:3].astype(int)+3,0,255)
    c=np.roll(a,(-1,1),(0,1));m=c[...,3]==255
    c[m,:3]=np.clip(c[m,:3].astype(int)-3,0,255)
    return np.stack([a,b,c])

class ConsensusTests(unittest.TestCase):
    def test_reference_and_geometry(self):
        a=sequence();out,report=stabilize_motion_consensus(a)
        np.testing.assert_array_equal(a[0],out[0])
        np.testing.assert_array_equal(a[...,3],out[...,3])
        np.testing.assert_array_equal(a[a[...,3]!=255],out[a[...,3]!=255])
        self.assertGreater(report['tracks'],0)
        orig=set(map(tuple,a[a[...,3]==255,:3]))
        self.assertTrue(set(map(tuple,out[out[...,3]==255,:3])).issubset(orig))
        before=np.abs(a[0,6:14,6:14,:3].astype(float)-a[1,7:15,8:16,:3]).mean()
        after=np.abs(out[0,6:14,6:14,:3].astype(float)-out[1,7:15,8:16,:3]).mean()
        self.assertLess(after,before)
    def test_external_master(self):
        a=sequence();ref=a[0].copy();copy=ref.copy()
        out,report=stabilize_motion_consensus(a[1:],reference=ref)
        np.testing.assert_array_equal(ref,copy)
        np.testing.assert_array_equal(out[...,3],a[1:,...,3])
        self.assertTrue(report['reference_external'])
    def test_flash_not_forced(self):
        a=sequence();a[1,a[1,...,3]==255,:3]=[245,240,235]
        out,_=stabilize_motion_consensus(a)
        np.testing.assert_array_equal(out[1],a[1])
    def test_bad_reference(self):
        with self.assertRaises(ValueError):
            stabilize_motion_consensus(sequence(),reference=np.zeros((3,3,4),np.uint8))
    def test_single_frame_rejected(self):
        with self.assertRaises(ValueError):
            stabilize_motion_consensus(sequence()[:1])

if __name__=='__main__':unittest.main()

