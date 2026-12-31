"""Mixed pixel scales, panel dividers, connected surfaces and native exports."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image
from weft.object_contours import guard_contours,fit_surface_colors
from weft.scene_grid import panel_layout,pitch_layout,independent_grid
from spriteweft import main, combine


def scene():
    rng=np.random.default_rng(412)
    parts=[]
    for pitch in (4,6,8):
        a=rng.integers(0,220,(120//pitch,192//pitch,4),dtype=np.uint8)
        a[...,3]=255
        a[:,[0,-1]]=[240,230,212,255]
        parts.append(Image.fromarray(a))
    return parts,[f.resize((192,120),Image.Resampling.NEAREST) for f in parts]


class PanelTests(unittest.TestCase):
    def test_touching_frames_have_distinct_pitch(self):
        originals,frames=scene()
        for f,p in zip(frames,(4,6,8)):
            f.paste(f.crop((p,0,p*2,120)),(0,0))
            f.paste(f.crop((192-p*2,0,192-p,120)),(192-p,0))
        full=combine(frames,(3,1))
        self.assertEqual(panel_layout(full),(1,1))
        self.assertEqual(pitch_layout(full),(3,1))
        self.assertEqual(pitch_layout(full.transpose(Image.Transpose.TRANSPOSE)),(1,3))
        self.assertEqual(pitch_layout(combine([frames[0]]*3,(3,1))),(1,1))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'in.png'
            out=Path(tmp)/'out'
            full.save(path)
            main([str(path),'--auto','--out',str(out)])
            r=json.loads((out/'report.json').read_text(encoding='utf8'))
            self.assertEqual(r['layout_detection'],'pitch-breaks')
            self.assertEqual([tuple(c['size']) for c in r['grid_search']['per_frame']],
                             [f.size for f in originals])

    def test_mixed_grid_auto_export(self):
        originals,frames=scene()
        full=combine(frames,(3,1))
        self.assertEqual(panel_layout(full),(3,1))
        self.assertEqual(panel_layout(full.transpose(Image.Transpose.TRANSPOSE)),(1,3))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'atlas.png'
            out=Path(tmp)/'out'
            full.save(path)
            main([str(path),'--auto','--quality','--frames','--study','--out',str(out)])
            report=json.loads((out/'report.json').read_text(encoding='utf8'))
            self.assertEqual(report['layout'],[3,1])
            self.assertEqual(report['layout_detection'],'regular-gutters')
            self.assertEqual(report['grid_search']['method'],'per-frame')
            self.assertEqual(report['slot_size'],[48,30])
            self.assertEqual(report['export_atlas_size'],[1152,240])
            with Image.open(out/'spritesheet-native.png') as sheet:
                np.testing.assert_array_equal(sheet,combine(originals,(3,1)))
            for i,original in enumerate(originals,1):
                with Image.open(out/'frames'/f'{i:03d}.png') as result:
                    np.testing.assert_array_equal(result,np.asarray(original).repeat(8,0).repeat(8,1))

    def test_explicit_single_and_no_gutter_cut(self):
        _,frames=scene()
        full=combine(frames,(3,1))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'in.png'
            out=Path(tmp)/'out'
            full.save(path)
            main([str(path),'--auto','--layout','1x1','--out',str(out)])
            r=json.loads((out/'report.json').read_text(encoding='utf8'))
            self.assertEqual(r['layout'],[1,1])
        full.putpixel((192,26),(0,0,0,255))
        self.assertEqual(panel_layout(full),(1,1))
        self.assertEqual(panel_layout(Image.new('RGBA',(256,256))),(1,1))

    def test_animation_recovers_each_lattice(self):
        originals,frames=scene()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'sequence.png'
            out=Path(tmp)/'out'
            frames[0].save(path,save_all=True,append_images=frames[1:],duration=[50,70,100])
            main([str(path),'--auto-animation','--frames','--out',str(out)])
            report=json.loads((out/'report.json').read_text(encoding='utf8'))
            self.assertEqual(report['duration_ms'],[50,70,100])
            self.assertTrue(report['grid_search']['mixed_sizes'])
            for i,original in enumerate(originals,1):
                with Image.open(out/'frames'/f'{i:03d}.png') as result:
                    self.assertEqual(result.size,original.size)
                    self.assertEqual(result.getchannel('A').getextrema(),(255,255))

    def test_distinct_phases_and_no_false_certainty(self):
        _,frames=scene()
        images=[]
        for s in (-2,0,2):
            dst=frames[1].copy()
            dst.paste(frames[1],(s,0))
            images.append(dst)
        data=independent_grid(images)
        self.assertFalse(data['mixed_sizes'])
        self.assertEqual([round(c['offset_px'][0]) for c in data['per_frame']],[-2,0,2])
        self.assertIsNone(independent_grid([frames[0],Image.new('RGBA',frames[0].size)]))


class SurfaceTests(unittest.TestCase):
    def test_surface_fit_uses_real_samples_and_never_crosses_an_edge(self):
        rng=np.random.default_rng(81)
        raw=rng.integers(60,78,(30,45,4),dtype=np.uint8)
        raw[...,3]=255
        base=raw[::5,::5].copy()
        base[3,3]=[190,220,175,255]
        priority=np.zeros((6,9))
        priority[1,5]=255
        frame=Image.fromarray(base)
        source=Image.fromarray(raw)
        result,count=fit_surface_colors(frame,source,(0,0),priority)
        self.assertGreater(count,0)
        for y,x in np.ndindex(priority.shape):
            p=raw[5*y:5*y+5,5*x:5*x+5].reshape(-1,4).astype(int)
            q=np.array(result.getpixel((x,y)))
            if (x,y) in ((3,3),(5,1)):
                np.testing.assert_array_equal(q,base[y,x])
            else:
                self.assertTrue((p==q).all(1).any())
                self.assertLessEqual(np.abs(p-q).sum(),np.abs(p-base[y,x]).sum())
        self.assertEqual(fit_surface_colors(frame,source,(2,0),priority)[1],0)

    def test_tooth_with_and_without_source_support(self):
        a=np.full((24,32,4),[236,164,107,255],np.uint8)
        a[:,:16]=[35,27,64,255]
        a[5:6,16]=a[10:12,16]=a[17,16]=a[0,0]
        # The third protrusion occupies its whole source cell and must stay.
        source=a.repeat(10,0).repeat(10,1)
        source[50:60,165:170]=source[100:120,164:170]=a[0,-1]
        target=a.copy()
        target[5,16]=target[10:12,16]=a[0,-1]
        for k in range(4):
            f,g,t=[np.rot90(q,k).copy() for q in (a,source,target)]
            result,r=guard_contours(Image.fromarray(f),Image.fromarray(g),(0,0),'preserve',np.zeros(f.shape[:2]))
            self.assertEqual(r['changed'],3)
            np.testing.assert_array_equal(result,t)

    def test_alpha_detail_and_thin_line_guards(self):
        a=np.full((24,32,4),[0,0,0,0],np.uint8)
        a[:,:16]=[35,27,64,255]
        a[6,16]=a[11,16:22]=a[18,16]=a[0,0]
        raw=a.repeat(8,0).repeat(8,1)
        raw[48:56,131:136]=raw[144:152,131:136]=0
        priority=np.zeros(a.shape[:2])
        priority[6,16]=115
        for alpha in ('center','preserve','area'):
            res,_=guard_contours(Image.fromarray(a),Image.fromarray(raw),(0,0),alpha,priority)
            expected=a.copy()
            if alpha=='area':
                expected[18,16]=0
            np.testing.assert_array_equal(res,expected)

    def test_centered_2x2_with_alpha_dust_and_auto_alpha_cutout(self):
        # Centered tall sprites in square 2x2 cells (~26% horizontal gap + alpha=1..2 dust)
        # must detect layout=(2,2), and non-integer crisp transparent cutouts must auto-select
        # alpha='area' (0 semi-transparent halo) while preserving explicit preserve & soft glow!
        canvas = np.zeros((600, 600, 4), dtype=np.uint8)
        canvas[120:420, 298:302, 3] = 2  # invisible cutout dust in vertical gutter
        for ry in range(2):
            for rx in range(2):
                x0, y0 = rx * 300, ry * 300
                canvas[y0+20:y0+280, x0+42:x0+258, :3] = (180, 72, 48)
                canvas[y0+20:y0+280, x0+42:x0+258, 3] = 255
                canvas[y0+60:y0+240, x0+82:x0+218, :3] = (232, 168, 92)
                # 1px semi-transparent cutout edge
                canvas[y0+19, x0+42:x0+258, 3] = 120
        self.assertEqual(panel_layout(Image.fromarray(canvas)), (2, 2))
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'sheet.png'
            Image.fromarray(canvas).save(p)
            # Non-integer resize target (40x40 from 300x300 = 7.5 px/cell)
            out_auto = Path(tmp) / 'out_auto'
            main([str(p), '--layout', '2x2', '--size', '40x40', '--out', str(out_auto)])
            r_auto = json.loads((out_auto / 'report.json').read_text(encoding='utf8'))
            self.assertEqual(r_auto['alpha_mode'], 'area')
            self.assertEqual(r_auto['alpha_auto_choice']['reason'], 'crisp-cutout-non-integer-grid')
            al = np.asarray(Image.open(out_auto / 'spritesheet.png').convert('RGBA'))[..., 3]
            self.assertEqual(int(((al > 0) & (al < 255)).sum()), 0)

            # Explicit --alpha preserve is still honored verbatim!
            out_pres = Path(tmp) / 'out_pres'
            main([str(p), '--layout', '2x2', '--size', '40x40', '--alpha', 'preserve', '--out', str(out_pres)])
            r_pres = json.loads((out_pres / 'report.json').read_text(encoding='utf8'))
            self.assertEqual(r_pres['alpha_mode'], 'preserve')
            self.assertNotIn('alpha_auto_choice', r_pres)

            # Genuine translucent glow sprite (>5% mid-alpha pixels) stays 'preserve'!
            glow = np.zeros((300, 300, 4), dtype=np.uint8)
            glow[40:260, 40:260] = (90, 200, 255, 140)
            pg = Path(tmp) / 'glow.png'
            Image.fromarray(glow).save(pg)
            out_glow = Path(tmp) / 'out_glow'
            main([str(pg), '--size', '40x40', '--out', str(out_glow)])
            r_glow = json.loads((out_glow / 'report.json').read_text(encoding='utf8'))
            self.assertEqual(r_glow['alpha_mode'], 'preserve')
            self.assertNotIn('alpha_auto_choice', r_glow)
