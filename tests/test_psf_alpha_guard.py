"""Visible RGB must not depend on arbitrary RGB carried by fully transparent texels."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from weft.cell_reconstruct import reconstruct_cells


def matte(raw, value):
    raw = raw.copy()
    hidden = raw[..., 3] == 0
    raw[hidden, :3] = (np.random.default_rng(803).integers(0, 256, (int(hidden.sum()), 3))
                       if value == 'random' else value)
    return raw


def emblem(seed=1):
    h, w = 120, 160
    y, x = np.ogrid[:h, :w]
    a = np.zeros((h, w, 4), np.uint8)
    a[..., 3] = 255 * (np.hypot((x-77)/1.3, y-55) < 32.5)
    rng = np.random.default_rng(seed)
    for c in range(3):
        a[..., c] = np.clip(150 + 70*np.sin(x*.52+y*.15+c*.20) + rng.normal(0, 4, (h,w)), 0,255)
    return a


def core(raw, guard=True, size=(40,30), phase=(0,0), mode='preserve'):
    return reconstruct_cells(Image.fromarray(raw), size, method='psf_core',
                             offset=phase, alpha_mode=mode, alpha_guard=guard)


def visible(a):
    a = np.array(a).copy()
    a[a[..., 3] == 0] = 0
    return a


class AlphaEvidenceTest(unittest.TestCase):
    def test_invisible_bytes_do_not_cast_visible_colors(self):
        a=emblem()
        old=[visible(core(matte(a,v),False)[0]) for v in (0,255)]
        self.assertGreater(np.count_nonzero(np.any(old[0]!=old[1],axis=-1)),0)
        for mode in ('preserve','center','area'):
            for phase in ((0,0),(.25,-.375)):
                with self.subTest(mode=mode,phase=phase):
                    out=[visible(core(matte(a,v),True,phase=phase,mode=mode)[0])
                         for v in (0,255,'random')]
                    np.testing.assert_array_equal(out[0],out[1])
                    np.testing.assert_array_equal(out[0],out[2])

    def test_translucent_color_is_still_visible_and_channels_are_untouched(self):
        a=np.zeros((16,16,4),np.uint8); a[4:8,4:8]=[19,42,231,85]
        x,r=core(a,size=(4,4))
        self.assertEqual(x.getpixel((1,1)),(19,42,231,85))
        self.assertEqual(r['status'],'exact_lossless')
        b=matte(a,'random')
        x,r=core(b,size=(4,4))
        self.assertEqual(x.getpixel((1,1)),(19,42,231,85))
        self.assertEqual(r['status'],'exact_visible')

    def test_fractional_sliver_uses_contributing_observed_color(self):
        a=np.zeros((8,8,4),np.uint8)
        a[:,:,:3]=[255,0,255]
        a[:,4]=[189,16,88,255]
        out,r=core(a,True,(2,2),(.20,0))
        self.assertGreater(out.getpixel((0,0))[3],0)
        self.assertEqual(out.getpixel((0,0))[:3],(189,16,88))
        self.assertGreater(r['alpha_guard']['fractional_support_cells'],0)

    def test_no_hidden_and_opaque_are_legacy_exact(self):
        for minalpha in (1,255):
            a=emblem(); a[...,3]=np.maximum(a[...,3],minalpha)
            prev,pr=core(a,False); new,nr=core(a,True)
            np.testing.assert_array_equal(prev,new)
            self.assertNotIn('alpha_guard',nr)
            self.assertEqual(pr,nr)

    def test_guard_preserves_exact_rgba_including_hidden_anchor(self):
        a=np.array([[[18,29,33,0],[221,255,43,128]],[[5,8,21,255],[12,89,27,255]]],np.uint8)
        raw=a.repeat(4,axis=0).repeat(4,axis=1)
        actual,r=core(raw,True,(2,2))
        np.testing.assert_array_equal(np.array(actual),a)
        self.assertEqual(r['status'],'exact_lossless')

    def test_real_cli_default_transparency_correction(self):
        source=emblem()
        with tempfile.TemporaryDirectory() as path:
            work=Path(path); results=[]
            for n,value in enumerate((0,255)):
                p=work/f'{n}.png';Image.fromarray(matte(source,value)).save(p)
                dest=work/f'out{n}'
                cmd=[sys.executable,'-B',str(Path(__file__).resolve().parents[1]/'spriteweft.py'),
                     str(p),'--size','40x30','--reconstruct','psf_core','--layout','1x1',
                     '--alpha','preserve','--no-remove-white-bg','--export-scale','100%',
                     '--out',str(dest)]
                pp=subprocess.run(cmd,capture_output=True,text=True)
                self.assertEqual(pp.returncode,0,pp.stderr)
                j=json.loads((dest/'report.json').read_text())
                self.assertTrue(j['cell_reconstruction']['frames'][0]['alpha_guard']['active'])
                with Image.open(dest/'spritesheet.png') as im:
                    results.append(visible(im.convert('RGBA')))
            np.testing.assert_array_equal(results[0],results[1])
            # The independent framewise route and Color Inverse preserve their prior behavior.
            for suffix,flags in [('framewise',['--framewise']),('inverse',['--psf-color-inverse'])]:
                cmd2=cmd+flags
                dest=work/suffix
                cmd2[cmd2.index('--out')+1]=str(dest)
                pp=subprocess.run(cmd2,capture_output=True,text=True)
                self.assertEqual(pp.returncode,0,pp.stderr)
                j=json.loads((dest/'report.json').read_text())
                self.assertNotIn('alpha_guard',json.dumps(j))
