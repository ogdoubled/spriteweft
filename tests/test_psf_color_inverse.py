"""Regression tests for opt-in color inversion; regular Core remains observed-RGB only."""
import unittest, tempfile, subprocess, sys, json
from pathlib import Path
import numpy as np
from PIL import Image
from weft.cell_reconstruct import reconstruct_cells
from weft.grid_recover import guided_psf_phase
from weft.psf_color_inverse import refine_frame
from tests.test_guided_psf_phase import fixture, degrade, mae

class PSFColorInverseTests(unittest.TestCase):
    def test_color_inversion_on_dither(self):
        gt=fixture(); src=degrade(gt,3.5,2.5,sigma=1.75)
        off,_=guided_psf_phase([src],(40,32))
        base,stats=reconstruct_cells(src,(40,32),method='psf_core',offset=off)
        result,r=refine_frame(src,base,off,stats)
        self.assertEqual(r['status'],'applied')
        self.assertGreater(r['changed'],0)
        self.assertTrue(r['inferred_rgb'])
        self.assertLess(mae(result,gt),mae(base,gt)*.15)
        np.testing.assert_array_equal(np.asarray(result)[...,3],np.asarray(base)[...,3])

    def test_exact_and_transparency_abstain(self):
        gt=fixture(); exact=Image.fromarray(gt).resize((320,256),Image.Resampling.NEAREST)
        base,stats=reconstruct_cells(exact,(40,32),method='psf_core')
        r,rep=refine_frame(exact,base,(0,0),stats)
        self.assertEqual(rep['status'],'exact_input')
        np.testing.assert_array_equal(np.asarray(r),gt)
        gt[:4,:,3]=0
        alpha=degrade(gt,1,2,1.3)
        b,stats=reconstruct_cells(alpha,(40,32),method='psf_core')
        r,rep=refine_frame(alpha,b,(0,0),stats)
        self.assertEqual(rep['status'],'transparent_input_unsupported')
        np.testing.assert_array_equal(np.asarray(r),np.asarray(b))

    def test_noise_and_near_exact_do_not_overcorrect(self):
        gt=fixture(); src=degrade(gt,2.75,1.5,1.35)
        off,_=guided_psf_phase([src],(40,32))
        b,stats=reconstruct_cells(src,(40,32),method='psf_core',offset=off)
        r,rep=refine_frame(src,b,off,stats)
        self.assertFalse(rep['accepted'])
        np.testing.assert_array_equal(np.asarray(r),np.asarray(b))
        rng=np.random.default_rng(778); a=rng.integers(0,256,(256,320,4),dtype=np.uint8);a[...,3]=255
        raw=Image.fromarray(a); b,stats=reconstruct_cells(raw,(40,32),method='psf_core')
        r,rep=refine_frame(raw,b,(0,0),stats)
        self.assertFalse(rep['accepted'])
        np.testing.assert_array_equal(np.asarray(r),np.asarray(b))

    def test_cli_explicit_opt_in_and_default(self):
        gt=fixture(); src=degrade(gt,3.5,2.5,1.75)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); src.save(p/'raw.png'); results=[]
            for mode in ('plain','inverse'):
                cmd=[sys.executable,'-B',str((Path(__file__).resolve().parents[1] / 'spriteweft.py')),str(p/'raw.png'),'--out',str(p/mode),'--size','40x32','--reconstruct','psf_core','--no-remove-white-bg','--alpha','preserve','--export-scale','100%']
                if mode=='inverse':cmd.append('--psf-color-inverse')
                proc=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8')
                self.assertEqual(proc.returncode,0,proc.stderr)
                j=json.loads((p/mode/'report.json').read_text(encoding='utf-8'))
                if mode=='inverse':
                    self.assertEqual(j['cell_reconstruction']['frames'][0]['color_inverse']['status'],'applied')
                else:
                    self.assertNotIn('color_inverse',j['cell_reconstruction']['frames'][0])
                results.append(Image.open(p/mode/'spritesheet.png').convert('RGBA'))
            self.assertLess(mae(results[1],gt),mae(results[0],gt)*.15)
