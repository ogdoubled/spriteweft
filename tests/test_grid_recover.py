import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from PIL import Image,ImageDraw,ImageFilter
import numpy as np
from weft.grid_recover import rank_grid,extract

def control():
    base=Image.new('RGB',(32,32),(29,36,44))
    D=ImageDraw.Draw(base)
    D.polygon([(5,13),(9,7),(15,5),(24,7),(28,12),(26,23),(22,26),(9,26),(4,20)],fill=(134,69,113))
    D.polygon([(8,14),(11,9),(17,8),(23,10),(24,20),(22,23),(13,23),(8,18)],fill=(216,139,93))
    D.line([(6,17),(8,19),(10,20),(12,20)],fill=(255,237,171),width=1)
    D.line([(12,11),(15,11)],fill=(62,50,76),width=1)
    D.line([(18,12),(21,12)],fill=(62,50,76),width=1)
    D.point([(21,11),(13,10),(16,19),(16,20),(23,21),(9,23)],fill=(255,237,171))
    im=Image.new('RGB',(192,192),(29,36,44))
    im.paste(base.resize(im.size,Image.Resampling.NEAREST),(2,-2))
    return base,im.filter(ImageFilter.GaussianBlur(1.05))

def accuracy(test,native):
    colors=np.unique(np.array(native).reshape(-1,3),axis=0).astype(np.int32)
    b=np.asarray(test.convert('RGB'),dtype=np.int32)
    ids=np.argmin(np.sum((b[:,:,None,:]-colors)**2,axis=3),axis=2)
    return float(np.mean(np.all(colors[ids]==np.array(native),axis=2)))

class RecoverGridTests(unittest.TestCase):
    def test_shifted_sprite(self):
        ref,im=control()
        d=rank_grid([im],(24,42));c=d['chosen']
        self.assertEqual(d['status'],'supported')
        self.assertEqual(c['size'],[32,32])
        self.assertLess(abs(c["offset_px"][0]-2),.20)
        self.assertLess(abs(c['offset_px'][1]+2),.26)
        s=extract(im,c)
        b=extract(im,dict(c,offset_px=[0,0]))
        self.assertGreater(accuracy(s,ref),.97)
        self.assertLess(accuracy(b,ref),.98)
    def test_flat_does_not_get_exported(self):
        im=Image.new('RGB',(96,96),'#5f5f5f')
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);src=root/'src.png';im.save(src)
            subprocess.run([sys.executable,'-B',str((Path(__file__).resolve().parents[1] / 'spriteweft.py')),
                            str(src),'--recover-grid','12:30','--out',str(root/'out')],check=True,capture_output=True)
            d=json.loads((root/'out'/'report.json').read_text())
            self.assertEqual(d['grid_search']['status'],'ambiguous')
            self.assertFalse((root/'out'/'spritesheet.png').exists())
if __name__=='__main__':unittest.main()
