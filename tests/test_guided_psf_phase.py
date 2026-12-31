"""Regression checks for guided PSF grid origin (manual dimensions)."""
import unittest, tempfile, subprocess, sys, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from weft.cell_reconstruct import reconstruct_cells
from weft.grid_recover import guided_psf_phase

def fixture():
    yy,xx=np.mgrid[:32,:40]
    palette=np.array([[24,30,42,255],[139,169,193,255],[232,220,165,255]],dtype=np.uint8)
    gt=np.broadcast_to(palette[0],(32,40,4)).copy()
    gt[(yy>=4)&(yy<28)&(xx>=5+yy//3)&(xx<35)]=palette[2]
    gt[8:22,20]=palette[1]
    gt[7,10]=palette[1]
    gt[9,29]=palette[1]
    patch=gt[17:25,24:32]
    patch[(xx[17:25,24:32]+yy[17:25,24:32])%2==0]=palette[1]
    return gt

def degrade(gt, dx,dy,sigma=1.55,pitch=8):
    h,w=gt.shape[:2]
    up=Image.fromarray(np.pad(gt,((2,2),(2,2),(0,0)),mode='edge')).resize(((w+4)*pitch,(h+4)*pitch),Image.Resampling.NEAREST)
    return up.filter(ImageFilter.GaussianBlur(sigma)).transform((w*pitch,h*pitch),Image.Transform.AFFINE,(1,0,2*pitch-dx,0,1,2*pitch-dy),Image.Resampling.BILINEAR)

def mae(out, gt):
    return float(np.abs(np.asarray(out).astype(float)[...,:3]-gt[...,:3]).mean())

class GuidedPhaseTests(unittest.TestCase):
    def test_shifted_details_preserved(self):
        gt=fixture()
        for dx,dy in [(2.75,1.5),(-3.,-2.),(3.5,2.5),(-3.3,2.1)]:
            with self.subTest(shift=(dx,dy)):
                im=degrade(gt,dx,dy)
                ofs,report=guided_psf_phase([im],(40,32))
                self.assertEqual(report['status'],'applied')
                np.testing.assert_allclose(ofs,(dx,dy),atol=.18)
                before,_=reconstruct_cells(im,(40,32),method='psf_core')
                after,_=reconstruct_cells(im,(40,32),method='psf_core',offset=ofs)
                self.assertLess(mae(after,gt),mae(before,gt)*.7)
                self.assertTrue(np.all(np.asarray(after)[...,3]==255))
                tones=np.unique(gt[...,:3].reshape(-1,3),axis=0).astype(float)
                actual=np.asarray(after)[...,:3].astype(float)
                nearest=tones[np.argmin(np.sum((actual[:,:,None,:]-tones)**2,axis=-1),axis=2)]
                self.assertTrue(np.array_equal(nearest,gt[...,:3]))
    def test_exact_and_noisy_no_phase(self):
        gt=fixture()
        exact=Image.fromarray(gt).resize((320,256),Image.Resampling.NEAREST)
        offset,report=guided_psf_phase([exact],(40,32))
        self.assertEqual(offset,(0.,0.))
        actual,stats=reconstruct_cells(exact,(40,32),offset=offset,method='psf_core')
        self.assertEqual(stats['status'],'exact_lossless')
        np.testing.assert_array_equal(np.asarray(actual),gt)
        rng=np.random.default_rng(7)
        noise=rng.integers(0,256,(256,320,4),dtype=np.uint8); noise[...,3]=255
        for src in (Image.fromarray(noise),Image.new('RGBA',(320,256),(90,90,90,255))):
            self.assertEqual(guided_psf_phase([src],(40,32))[0],(0.0,0.0))
    def test_conflicting_animation_and_ambiguous_half_cell(self):
        gt=fixture()
        a=degrade(gt,2.5,1.5); b=degrade(gt,-2.5,1.5)
        ofs,r=guided_psf_phase([a,b],(40,32))
        self.assertEqual(ofs[0],0.)
        self.assertEqual(r['axes'][0]['status'],'conflicting_frames')
        self.assertAlmostEqual(ofs[1],1.5,delta=.2)
        c=degrade(gt,4.,0.)
        ofs,r=guided_psf_phase([c],(40,32))
        self.assertEqual(ofs[0],0.)
        self.assertEqual(r['axes'][0]['status'],'half_cell_ambiguous')
    def test_cli_auto_and_zero(self):
        gt=fixture()
        src=degrade(gt,3.5,2.5)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); src.save(root/'src.png')
            outs=[]
            for mode in ('auto','zero'):
                dest=root/mode
                p=subprocess.run([sys.executable,'-X','utf8','-B',str((Path(__file__).resolve().parents[1] / 'spriteweft.py')),str(root/'src.png'),'--out',str(dest),'--size','40x32','--reconstruct','psf_core','--psf-phase',mode,'--no-remove-white-bg','--alpha','preserve','--export-scale','100%'],capture_output=True,text=True,encoding='utf-8')
                self.assertEqual(p.returncode,0,p.stderr+p.stdout)
                report=json.loads((dest/'report.json').read_text(encoding='utf-8'))
                self.assertEqual(report['cell_reconstruction']['guided_phase']['status'],'applied' if mode=='auto' else 'manual_zero')
                outs.append(Image.open(dest/'spritesheet.png').convert('RGBA'))
            self.assertLess(mae(outs[0],gt),mae(outs[1],gt)*.7)

if __name__=='__main__': unittest.main()
