import unittest
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from weft.detail_rank import prepare,score,rerank
from weft.grid_recover import rank_grid,extract
from tests.test_grid_recover import control,accuracy

def rectangle(dx=2,dy=-2,blur=1.03):
    base=Image.new('RGB',(64,128),(26,35,53))
    d=ImageDraw.Draw(base)
    d.polygon([(18,21),(31,12),(42,21),(45,100),(49,108),(41,115),(22,115),(18,106)],fill=(157,81,101))
    d.polygon([(24,28),(34,19),(39,28),(39,100),(45,107),(39,109),(25,109),(21,104)],fill=(232,161,111))
    d.line([(25,32),(25,61),(26,80),(28,98)],fill=(68,48,74),width=1)
    d.line([(36,35),(36,84),(39,100)],fill=(244,221,164),width=1)
    d.point([(28,27),(22,87),(35,92),(37,72),(30,45),(38,103),(29,50),(23,101)],fill=(255,238,195))
    d.line([(28,46),(36,46)],fill=(63,46,69),width=1)
    im=Image.new('RGB',(384,768),(26,35,53))
    im.paste(base.resize(im.size,Image.Resampling.NEAREST),(dx,dy))
    return base,im.filter(ImageFilter.GaussianBlur(blur))

class DetailRankTests(unittest.TestCase):
    def test_rectangular_cells_not_stretched(self):
        native,src=rectangle()
        d=rank_grid([src],(59,69))
        self.assertEqual(d['status'],'supported')
        self.assertEqual(d['chosen']['size'],[64,128])
        self.assertEqual(d['chosen']['pitch_px'],[6.,6.])
        c=rerank([src],d)[0]
        self.assertEqual(c['size'],[64,128])
        rec=extract(src,c)
        self.assertEqual(rec.size,(64,128))
        self.assertGreater(accuracy(rec,native),.994)

    def test_score_prefers_details_present_at_correct_phase(self):
        native,src=control()
        d=rank_grid([src],(30,34))
        good=d['chosen'];bad=dict(good,offset_px=[0.,0.])
        shared=prepare(src,6)
        self.assertGreater(score(extract(src,good),good,shared),score(extract(src,bad),bad,shared)+.2)
        damaged=np.asarray(extract(src,good)).copy()
        damaged[10:22,10:25]=[212,135,89,255]
        self.assertLess(score(Image.fromarray(damaged),good,shared),score(extract(src,good),good,shared))
if __name__=='__main__':unittest.main()
