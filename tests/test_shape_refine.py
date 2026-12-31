"""Controlled, geometry-first comparisons for the shape pass."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from weft.shape_refine import refine_shapes, evaluate
from spriteweft import main, convert_frame
from weft.sources import read_source

INK = (28,24,44,255)
FILL = (202,167,122,255)
CLEAR = (248,1,9,0)
GOLD = (255,246,180,255)


def solid(color=FILL):
    return np.full((160,160,4),color,np.uint8)


def run(raw, alpha='preserve', palette=None):
    guide = Image.fromarray(raw)
    base = convert_frame(guide,(20,20),alpha)
    out,report = refine_shapes(base,guide,alpha_mode=alpha,palette=palette)
    return np.asarray(base),np.asarray(out),report


class ShapeRefinementTests(unittest.TestCase):
    def test_exact_art_is_unchanged_including_hidden_rgb(self):
        a = np.random.default_rng(17).integers(0,256,(20,20,4),dtype=np.uint8)
        a[4,8]=CLEAR
        raw = np.repeat(np.repeat(a,8,axis=0),8,axis=1)
        base,out,r = run(raw)
        np.testing.assert_array_equal(out,a)
        self.assertEqual(r['reason'],'exact-grid')

    def test_continuous_thin_line_and_real_break(self):
        raw = solid()
        raw[75:77,32:120] = INK
        raw[75:77,78:81] = FILL
        base,out,r = run(raw)
        self.assertEqual(tuple(base[9,6]),FILL)
        self.assertEqual(tuple(out[9,6]),INK)
        self.assertEqual(tuple(out[9,9]),FILL)
        self.assertGreater(r['counts']['lines'],2)
        np.testing.assert_array_equal(out[8],base[8])
        np.testing.assert_array_equal(out[10],base[10])

    def test_reopen_negative_space_across_multiple_cells(self):
        for tone in (FILL,CLEAR):
            raw = solid(INK)
            raw[32:120,75:77] = tone
            before,after,r = run(raw,'area')
            self.assertEqual(tuple(before[9,9]),INK)
            self.assertEqual(tuple(after[9,9]),FILL if tone==FILL else (0,0,0,0))
            self.assertGreater(r['counts']['gaps'],3)
            np.testing.assert_array_equal(before[:,8],after[:,8])
            np.testing.assert_array_equal(before[:,10],after[:,10])

    def test_soft_alpha_and_center_masks_are_locked(self):
        raw = solid(INK)
        raw[32:120,75:77] = CLEAR
        raw[64:90,48:66] = (255,144,112,90)
        for mode in ('preserve','center'):
            a,b,r = run(raw,mode)
            np.testing.assert_array_equal(a[...,3],b[...,3])
            np.testing.assert_array_equal(a[a[...,3]<255],b[a[...,3]<255])

    def test_area_can_recover_a_stroke_or_gap_all_the_way_to_the_edge(self):
        for fill,mark in ((INK,CLEAR),(CLEAR,INK)):
            raw = solid(fill)
            raw[:120,75:77] = mark
            raw[152:,75:77] = mark
            a,b,r = run(raw,'area')
            self.assertTrue(np.all(b[:15,9,3]==mark[3]))
            self.assertTrue(np.all(b[15:,9,3]==fill[3]))
            if mark==INK:
                np.testing.assert_array_equal(b[8,9],INK)

    def test_width_repaired_but_deliberate_thick_section_survives(self):
        raw = solid()
        raw[64:72,8:144] = INK
        raw[72:76,72:80] = INK
        raw[72:80,104:136] = INK
        a,b,r = run(raw)
        self.assertEqual(tuple(a[9,9]),INK)
        self.assertEqual(tuple(b[9,9]),FILL)
        np.testing.assert_array_equal(a[8],b[8])
        np.testing.assert_array_equal(a[9,13:17],b[9,13:17])
        self.assertGreater(r['counts']['thickness'],0)

    def test_long_curve_and_corner(self):
        raw = solid()
        for row in range(20):
            x = round(82+.18*(row-10)**2)
            raw[row*8:(row+1)*8,:x] = INK
        raw[80:88,80:85] = INK
        a,b,r = run(raw)
        self.assertEqual(tuple(a[10,10]),INK)
        self.assertEqual(tuple(b[10,10]),FILL)
        self.assertGreater(r['counts']['curves'],0)
        raw = solid()
        raw[:85,:85] = INK
        a,b,r = run(raw)
        np.testing.assert_array_equal(a,b)

    def test_recover_centered_glint_without_speckles_or_duplicates(self):
        raw = solid(INK)
        raw[74:78,74:78] = GOLD
        raw[42,43] = GOLD
        raw[98:102,110:114] = GOLD
        a,b,r = run(raw)
        self.assertEqual(tuple(a[9,9]),INK)
        self.assertEqual(tuple(b[9,9]),GOLD)
        self.assertEqual(tuple(b[5,5]),INK)
        self.assertEqual(np.count_nonzero(np.all(b==GOLD,axis=-1)),2)
        self.assertEqual(r['counts']['accents'],2)
        _,limited,_ = run(raw,palette=[FILL[:3],INK[:3]])
        np.testing.assert_array_equal(limited,a)

    def test_low_contrast_clusters_without_erasing_checkerboard(self):
        raw = solid()
        raw[72:80,72:80] = (216,181,136,255)
        raw[72:74,72:80] = FILL
        raw[78:80,72:80] = FILL
        a,b,r = run(raw)
        self.assertEqual(tuple(b[9,9]),FILL)
        self.assertEqual(r['counts']['clusters'],1)
        y,x = np.indices((160,160))
        raw = solid()
        raw[((y//8+x//8)%2)==1]=(216,181,136,255)
        raw[80,80] = (201,166,121,255)
        a,b,r = run(raw)
        np.testing.assert_array_equal(a,b)

    def test_repeated_source_textures_are_not_promoted_to_strokes(self):
        y,x = np.indices((160,160))
        for period in (1,2,4):
            raw = solid()
            raw[((x//period+y//period)%2)==1] = INK
            a,b,r = run(raw)
            np.testing.assert_array_equal(a,b)
        raw = solid()
        raw[::4] = INK
        a,b,r = run(raw)
        np.testing.assert_array_equal(a,b)

    def test_global_region_selection_rejects_harmful_edits(self):
        base = solid(INK)
        trial = base.copy()
        trial[5:8,6] = trial[100,110] = GOLD
        mean = base.astype(np.float32)
        mean[5:8,6] = GOLD
        kinds = (trial[...,0]!=base[...,0]).astype(np.uint8)
        selected,take,r = evaluate(base,trial,mean,kinds,np.zeros_like(kinds))
        self.assertEqual(r['regions'],2)
        self.assertEqual(r['accepted_regions'],1)
        np.testing.assert_array_equal(selected,mean)
        self.assertLess(r['selected_loss'],min(r['initial_loss'],r['all_proposals_loss']))

    def test_phase_and_no_wrap(self):
        raw = solid(INK)
        raw[74:78,79:83] = GOLD
        raw[0:4,:] = FILL
        base = Image.new('RGBA',(20,20),INK)
        out,r = refine_shapes(base,Image.fromarray(raw),offset=(5,0))
        self.assertEqual(out.getpixel((9,9)),GOLD)
        self.assertEqual(out.getpixel((10,9)),INK)
        np.testing.assert_array_equal(np.asarray(out)[-1],np.asarray(base)[-1])

    def test_study_exports_comparison_and_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'source.png'
            dst = Path(tmp)/'study'
            Image.fromarray(solid()).save(src)
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(src),'--period','8','--compare-shapes','--out',str(dst)])
            for native,large in [('spritesheet-native','spritesheet'),('before-shapes','before-shapes-800'),
                                 ('after-shapes','after-shapes-800')]:
                with Image.open(dst/(native+'.png')) as a, Image.open(dst/(large+'.png')) as b:
                    self.assertEqual(a.size,(20,20))
                    self.assertEqual(b.size,(160,160))
                    np.testing.assert_array_equal(np.repeat(np.repeat(np.asarray(a),8,axis=0),8,axis=1),np.asarray(b))

    def test_jpeg_orientation_and_comparison_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'sample.jpg'
            dst = Path(tmp)/'out'
            exif = Image.Exif()
            exif[274] = 6
            im = Image.new('RGB',(80,120),'navy')
            im.save(path,quality=95,exif=exif)
            original = path.read_bytes()
            self.assertEqual(read_source(path)[0].size,(120,80))
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(path),'--layout','2x1','--period','4','--compare-shapes','--export-scale','200','--out',str(dst)])
            r = json.loads((dst/'report.json').read_text(encoding='utf-8'))
            self.assertEqual(len(r['shape_refinement']['frames']),2)
            with Image.open(dst/'before-shapes.png') as native, Image.open(dst/'spritesheet.png') as final:
                self.assertEqual(native.size,(30,20))
                self.assertEqual(final.size,(60,40))
            self.assertEqual(path.read_bytes(),original)


if __name__ == '__main__':
    unittest.main()
