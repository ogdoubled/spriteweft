import json,tempfile,unittest
from pathlib import Path
import numpy as np
from PIL import Image
from spriteweft import main,split
from weft.framewise_grid import solve_frames

def native(n):
    rng=np.random.default_rng(51+n)
    a=np.zeros((n,n,4),np.uint8)
    a[3:-3,3:-3,:3]=rng.integers(25,230,(n-6,n-6,3),dtype=np.uint8)
    a[3:-3,3:-3,3]=255
    return Image.fromarray(a)
def shifted(im,dx,dy):
    dst=Image.new("RGBA", im.size)
    dst.paste(im,(dx,dy))
    return dst

class FramewiseTest(unittest.TestCase):
    def test_locked_shift_per_crop(self):
        n=native(32);a=n.resize((256,256),Image.Resampling.NEAREST)
        fs=[shifted(a,2,-2),shifted(a,-3,3)]
        s=Image.new("RGBA",(512,256));s.paste(fs[0],(0,0));s.paste(fs[1],(256,0))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s.save(p/"src.png")
            main([str(p/"src.png"),"--layout","2x1","--size","32x32","--framewise","--alpha","center","--no-remove-white-bg","--reconstruct","psf_core","--out",str(p/"out")])
            report=json.loads((p/"out/report.json").read_text(encoding="utf8"))
            self.assertTrue(report["framewise"]);self.assertEqual(report["grid_search"]["method"],"strict-per-frame")
            rows=report["grid_search"]["per_frame"]
            np.testing.assert_allclose([z["offset_px"] for z in rows],[[2,-2],[-3,3]],atol=.15)
            self.assertEqual([z["source_box"] for z in rows],[[0,0,256,256],[256,0,512,256]])
            for z in split(Image.open(p/"out/spritesheet.png"),(2,1)):
                np.testing.assert_array_equal(np.asarray(z),np.asarray(n))
    def test_auto_mixed_independent(self):
        a,b=native(32),native(64)
        s=Image.new("RGBA",(512,256))
        s.paste(a.resize((256,256),Image.Resampling.NEAREST),(0,0))
        s.paste(b.resize((256,256),Image.Resampling.NEAREST),(256,0))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s.save(p/"src.png")
            main([str(p/"src.png"),"--layout","2x1","--auto","--framewise","--alpha","center","--no-remove-white-bg","--out",str(p/"out")])
            r=json.loads((p/"out/report.json").read_text(encoding="utf8"))
            self.assertEqual([z["size"] for z in r["grid_search"]["per_frame"]],[[32,32],[64,64]])
            self.assertTrue(r["grid_search"]["mixed_sizes"]);self.assertEqual(r["slot_size"],[64,64])
            for i,f in enumerate([a,b],1):
                got=Image.open(p/"out/frames"/f"{i:03}.png")
                np.testing.assert_array_equal(np.asarray(got),np.asarray(f))
    def test_ambiguous_locked_crop_not_silently_exported(self):
        good=native(32).resize((256,256),Image.Resampling.NEAREST)
        flat=Image.fromarray(np.random.default_rng(11).integers(0,256,(256,256,4),dtype=np.uint8))
        decision=solve_frames([good,flat],(2,1),(512,256),size=(32,32))
        self.assertEqual(decision["status"],"ambiguous")
        self.assertEqual(decision["unresolved_frames"],[2])
    def test_auto_layout_crops(self):
        a,b=native(32),native(64)
        s=Image.new("RGBA",(512,256))
        s.paste(a.resize((256,256),Image.Resampling.NEAREST),(0,0))
        s.paste(b.resize((256,256),Image.Resampling.NEAREST),(256,0))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s.save(p/"src.png")
            main([str(p/"src.png"),"--auto","--framewise","--alpha","center","--no-remove-white-bg","--dry-run","--out",str(p/"out")])
            r=json.loads((p/"out/report.json").read_text(encoding="utf8"))
            self.assertEqual(r["layout"],[2,1])
            self.assertEqual([z["source_box"] for z in r["grid_search"]["per_frame"]],[[0,0,256,256],[256,0,512,256]])
    def test_locked_uncertain_cli_reports_only(self):
        a=native(32).resize((256,256),Image.Resampling.NEAREST)
        rng=np.random.default_rng(11)
        b=Image.fromarray(rng.integers(0,256,(256,256,4),dtype=np.uint8))
        s=Image.new("RGBA",(512,256));s.paste(a,(0,0));s.paste(b,(256,0))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s.save(p/"src.png")
            with self.assertRaises(SystemExit) as e:
                main([str(p/"src.png"),"--layout","2x1","--size","32x32","--framewise","--no-remove-white-bg","--strict-exit","--out",str(p/"out")])
            self.assertEqual(e.exception.code,3)
            r=json.loads((p/"out/report.json").read_text(encoding="utf8"))
            self.assertEqual(r["grid_search"]["unresolved_frames"],[2]);self.assertFalse((p/"out/spritesheet.png").exists())
    def test_no_shared_fallback(self):
        rng=np.random.default_rng(10)
        a=native(32).resize((256,256),Image.Resampling.NEAREST)
        b=Image.fromarray(rng.integers(0,256,(256,256,4),dtype=np.uint8))
        decision=solve_frames([a,b],(2,1),(512,256),bounds=(16,80))
        self.assertEqual(decision["status"],"ambiguous")
        self.assertIn(2,decision["unresolved_frames"])
        self.assertEqual(decision["per_frame"][0]["size"],[32,32])
if __name__=="__main__":unittest.main()
