import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from weft.adaptive_grid import align_sampling
from weft.art_finish import detail_priority, pixel_aa, simplify, retain_details
from weft.geometry_temporal import stabilize_shapes
from weft.grid_recover import rank_grid,extract
from weft.palette import limit_colors
from spriteweft import convert_frame, main


def warped(pattern):
    rng = np.random.default_rng(76)
    colors = np.array([[241,155,18],[35,17,20],[210,210,250],[41,117,225]],np.uint8)
    native = colors[rng.integers(0,len(colors),(48,64))]
    y,x = np.mgrid[:480,:640]
    dx,dy = {
        'exact': (0,0),
        'phase': (4,-4),
        'bands': (np.where(y<240,4,-4),np.where(x<320,-4,4)),
        'ripple': (np.rint(4*np.sin(y/85)),np.rint(4*np.cos(x/110))),
        'widths': (rng.integers(-4,5,64)[np.clip((x+5)//10,0,63)],
                   rng.integers(-4,5,48)[np.clip((y+5)//10,0,47)])
    }[pattern]
    raw = native[np.clip((y-dy).astype(int)//10,0,47),np.clip((x-dx).astype(int)//10,0,63)]
    return Image.fromarray(raw).convert('RGBA'),native


class GridTests(unittest.TestCase):
    def test_known_reference(self):
        for pattern in ('phase','bands','ripple','widths'):
            with self.subTest(pattern=pattern):
                guide,native = warped(pattern)
                fixed,report = align_sampling(guide,(64,48))
                self.assertEqual(report['status'],'aligned')
                base = np.asarray(convert_frame(guide,(64,48),'preserve'))[...,:3]
                revised = np.asarray(convert_frame(fixed,(64,48),'preserve'))[...,:3]
                self.assertGreater(np.any(base!=native,axis=-1).sum(),50)
                np.testing.assert_array_equal(revised,native)

    def test_exact_and_flat_grid_are_preserved(self):
        guide,_ = warped('exact')
        self.assertIs(align_sampling(guide,(64,48))[0],guide)
        im = Image.new('RGBA',(320,240),'navy')
        self.assertEqual(rank_grid([im],(6,60),adaptive=True)['status'],'ambiguous')
        self.assertIs(align_sampling(im,(64,48))[0],im)

    def test_local_grid_auto_does_not_shift_one_band(self):
        guide,native = warped('bands')
        grid = rank_grid([guide],(4,128),adaptive=True)['chosen']
        self.assertEqual(grid['size'],[64,48])
        fixed,_ = align_sampling(guide,grid['size'],grid['offset_px'])
        np.testing.assert_array_equal(np.asarray(extract(fixed,grid))[...,:3],native)

    def test_rectangular_cells_with_opposing_phases(self):
        rng = np.random.default_rng(17)
        pixels = rng.integers(0,255,(32,40,3),dtype=np.uint8)
        y,x = np.mgrid[:320,:320]
        guide = Image.fromarray(pixels[np.clip((y-np.where(x<160,2,-2))//10,0,31),
                                        np.clip((x-np.where(y<160,2,-2))//8,0,39)])
        decision = rank_grid([guide],(4,100),adaptive=True)
        self.assertEqual(decision['status'],'supported')
        self.assertEqual(decision['chosen']['size'],[40,32])
        self.assertEqual(decision['method'],'regional')


class FinishTests(unittest.TestCase):
    def test_lighthouse_gradient_keeps_continuous_ramp(self):
        ramp=np.full((32,90,4),255,np.uint8)
        ramp[...,:3]=np.arange(90,dtype=np.uint8)[None,:,None]+35
        im=Image.fromarray(ramp)
        frames,r=simplify([im],[detail_priority(im)],'strong')
        self.assertGreater(r['protected_gradient_pixels'],2000)
        np.testing.assert_array_equal(np.asarray(frames[0])[:,4:-4],ramp[:,4:-4])

    def test_rare_swatch_survives_global_limit(self):
        rng = np.random.default_rng(11)
        a = np.full((32,32,4),255,np.uint8)
        a[...,:3] = rng.integers(18,150,(32,32,3))
        a[12,12]=[255,244,50,255]
        a[1,2]=[71,72,73,0]
        im = Image.fromarray(a)
        old,_ = limit_colors([im],8)
        frames,stats = limit_colors([im],8,[detail_priority(im)])
        self.assertNotEqual(old[0].getpixel((12,12)),im.getpixel((12,12)))
        self.assertEqual(frames[0].getpixel((12,12)),im.getpixel((12,12)))
        self.assertLessEqual(stats['used_colors'],8)
        np.testing.assert_array_equal(np.asarray(frames[0])[...,3],a[...,3])
        self.assertEqual(frames[0].getpixel((2,1)),im.getpixel((2,1)))

    def test_group_ramps_leave_line_pattern_and_translucency_intact(self):
        rng = np.random.default_rng(20)
        frame = np.full((50,50,4),[154,128,94,255],np.uint8)
        frame[...,:3] = frame[...,:3]+rng.integers(-3,4,(50,50,1))
        frame[5:32,8]=[40,30,20,255]
        frame[20:28,20:28,3]=128
        frame[34::2,::2,:3]=50
        frame[35::2,1::2,:3]=50
        im = Image.fromarray(frame)
        result,info = simplify([im],[detail_priority(im)],'soft')
        out = np.asarray(result[0])
        self.assertGreater(info['changed'],30)
        np.testing.assert_array_equal(out[5:32,8],frame[5:32,8])
        np.testing.assert_array_equal(out[20:28,20:28],frame[20:28,20:28])
        np.testing.assert_array_equal(out[34:],frame[34:])
        self.assertTrue(set(map(tuple,out.reshape(-1,4)))<=set(map(tuple,frame.reshape(-1,4))))

    def test_selective_aa_never_adds_a_color_or_alpha(self):
        y,x = np.indices((16,16))
        a = np.full((16,16,4),255,np.uint8)
        a[y>x,:3]=30
        a[0,0,:3]=198
        a[7:9,7:9,3]=64
        frame = Image.fromarray(a)
        priority = detail_priority(frame)
        priority[3,3]=255
        out,n = pixel_aa(frame,priority,'soft')
        self.assertGreater(n,0)
        self.assertEqual(out.getpixel((3,3)),frame.getpixel((3,3)))
        self.assertTrue(set(map(tuple,np.asarray(out).reshape(-1,4)))<=set(map(tuple,a.reshape(-1,4))))
        np.testing.assert_array_equal(np.asarray(out)[...,3],a[...,3])
        a[:,:,:3]=255
        a[:8,:8,:3]=30
        a[0,0,:3]=198
        frame=Image.fromarray(a)
        self.assertEqual(pixel_aa(frame,detail_priority(frame),'soft')[1],0)

    def test_restore_faded_spark_keeps_temporal_table_consistent(self):
        base=Image.new('RGBA',(8,8),'navy')
        original=base.copy()
        original.putpixel((3,3),(255,224,120,255))
        temporal=dict(mode='palette_v2')
        frames,n=retain_details([original],[base],[detail_priority(original)],temporal)
        self.assertEqual(n,1)
        self.assertEqual(frames[0].tobytes(),original.tobytes())
        self.assertIn([255,224,120],temporal['common_palette'])


class GeometryTests(unittest.TestCase):
    def test_ambiguous_static_edge_but_real_motion_survives(self):
        a = np.full((20,20,4),[230,220,200,255],np.uint8)
        a[:,:10]=[30,25,20,255]
        b = a.copy()
        b[8,10]=b[14,10]=b[9,9]
        b[4,14]=[255,0,0,255]
        guides=[]
        for i in range(3):
            m=np.repeat(np.repeat(a,6,0),6,1)
            m[48:54,60:62+(i==1)]=a[9,9]
            if i==1:
                m[84:90,60:66]=a[9,9]
                m[24:30,84:90]=b[4,14]
            guides.append(Image.fromarray(m))
        frames=[Image.fromarray(v) for v in (a,b,a)]
        result,r=stabilize_shapes(frames,guides,[(0,0)]*3)
        self.assertEqual(r['changed_per_frame'],[0,1,0])
        expected=b.copy()
        expected[8,10]=a[8,10]
        np.testing.assert_array_equal(result[1],expected)
        np.testing.assert_array_equal(frames[1],b)
        np.testing.assert_array_equal(result[0],a)
        np.testing.assert_array_equal(result[2],a)

    def test_cli_pipeline(self):
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'input.png'
            d=Path(root)/'out'
            original,_=warped('bands')
            original.save(p)
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(p),'--auto','--quality','--art-colors','soft','--pixel-aa','soft','--colors','8','--out',str(d)])
            report=json.loads((d/'report.json').read_text(encoding='utf8'))
            self.assertEqual(report['slot_size'],[64,48])
            for key in ['adaptive_grid','shape_refinement','art_colors','protected_details','pixel_aa']:
                self.assertIn(key,report)
            with Image.open(d/'spritesheet.png') as result:
                self.assertIsNotNone(result.getcolors(8))


if __name__=='__main__':
    unittest.main()
