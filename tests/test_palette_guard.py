import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image, ImageSequence
from weft.animation_refine import stabilize_animation
from weft.palette_guard import source_consensus,protect_families
from spriteweft import render_gif


class PaletteGuardTest(unittest.TestCase):
    def test_temporal_consensus_motion_and_alpha(self):
        frames = np.empty((6,24,24,4),dtype=np.uint8)
        for i,p in enumerate(frames):
            p[:] = (38,50,70,255)
            p[3:19,3:19] = (222+i%3,177-i%3,148,255)
            p[7:10,7:10] = (36,21,34,255) if i==3 else (50,162,241,255)
            p[20,4+i] = (255,194,31,255)
            p[23,0] = (240,144,17,15+i)
        _,quiet,motion=source_consensus(frames)
        self.assertTrue(quiet[14,12])
        self.assertTrue(motion[8,8])
        out,_=stabilize_animation([Image.fromarray(p) for p in frames])
        a=np.asarray([np.asarray(x) for x in out])
        np.testing.assert_array_equal(a[...,3],frames[...,3])
        np.testing.assert_array_equal(a[:,23,0],frames[:,23,0])
        self.assertEqual(len(np.unique(a[:,14,12,:3],axis=0)),1)
        self.assertTrue((a[3,8,8,:3]!=a[2,8,8,:3]).any())
        self.assertTrue(all(a[i,20,4+i,0]>200 for i in range(6)))

    def test_rescue_a_color_family_without_spatial_mask(self):
        src=np.empty((4,4,9,4),dtype=np.uint8)
        src[:,:,:,3]=255
        # Same brightness, different hues. No fixed coordinate or skin-specific rule.
        src[:,:,:3,:3]=(206,149,122)
        src[:,:,3:6,:3]=(120,169,194)
        src[:,:,6:,:3]=(168,168,168)
        neutral=src.copy();neutral[:,:,:,:3]=168
        out,pal,repaired=protect_families(src,neutral,np.array([[168]*3],np.uint8))
        np.testing.assert_array_equal(out,src)
        self.assertEqual(len(pal),3)
        self.assertEqual(repaired,96)

    def test_gif_does_not_recolor_existing_shared_palette(self):
        frames=[]
        for x in (0,1,2):
            p=Image.new('RGBA',(9,9),(112,133,154,255))
            p.putpixel((x,2),(247,232,202,255))
            p.putpixel((3,4),(233,192,174,255))
            frames.append(p)
        with TemporaryDirectory() as d:
            path=Path(d)/'test.gif'
            render_gif(path,frames,[100,120,140],zoom=2)
            with Image.open(path) as g:
                for i,x in enumerate(ImageSequence.Iterator(g)):
                    np.testing.assert_array_equal(np.asarray(x.convert('RGB'))[1::2,1::2],np.asarray(frames[i])[:,:,:3])
                    self.assertEqual(x.info['duration'],[100,120,140][i])

if __name__ == '__main__':
    unittest.main()
