"""Unit & invariant tests for SpriteWeft 0.8.7-exp MRF/Potts reconstruction."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from weft.mrf_reconstruct import reconstruct_mrf_frames
from weft.metrics import animation_metrics

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'spriteweft.py'


def run_cli(*args: str):
    return subprocess.run(
        [sys.executable, '-X', 'utf8', '-B', str(CLI), *args],
        capture_output=True, text=True, encoding='utf-8', errors='replace',
    )


class MrfTests(unittest.TestCase):
    def test_exact_lossless_and_zero_invented_colors(self):
        rng = np.random.default_rng(7)
        a = rng.integers(0, 256, (28, 28, 4), dtype=np.uint8)
        a[:6, :6, 3] = 0
        a[6, 6] = (80, 140, 200, 128)
        gt = Image.fromarray(a)
        up = gt.resize((168, 168), Image.Resampling.NEAREST)
        outs, stats, cmaps = reconstruct_mrf_frames([up], (28, 28), return_confidence_map=True)
        self.assertEqual(stats[0]['status'], 'exact_lossless')
        self.assertEqual(stats[0]['energy_final'], 0.0)
        np.testing.assert_array_equal(np.asarray(outs[0]), a)
        self.assertEqual(cmaps[0].size, (28, 28))

    def test_dither_stripes_and_steep_gradient_zero_false_positives(self):
        bayer4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0
        a = np.zeros((32, 32, 4), dtype=np.uint8)
        a[..., 3] = 255
        for y in range(32):
            for x in range(32):
                if y < 16 and x < 16:
                    a[y, x, :3] = (210, 180, 140) if (x / 15.0) > bayer4[y % 4, x % 4] else (68, 84, 128)
                elif y < 16:
                    a[y, x, :3] = (180, 96, 84) if (x + y) % 2 == 0 else (76, 52, 66)
                elif x < 16:
                    a[y, x, :3] = (196, 212, 228) if x % 2 == 0 else (48, 64, 92)
                else:
                    t = (x - 16) / 15.0
                    a[y, x, :3] = (int(28 + 200 * t), int(48 + 140 * t), int(120 + 110 * (1 - t)))
        gt = Image.fromarray(a)
        # Even after mild blur, MRF must keep 0 invented colors & preserve dither/gradient structure cleanly!
        raw = gt.resize((192, 192), Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(0.55))
        outs, stats = reconstruct_mrf_frames([raw], (32, 32), lam=0.45)
        res = np.asarray(outs[0])
        raw_arr = np.asarray(raw)
        raw_set = {tuple(map(int, c)) for c in raw_arr[..., :3].reshape(-1, 3)}
        res_set = {tuple(map(int, c)) for c in res[..., :3].reshape(-1, 3)}
        self.assertTrue(res_set.issubset(raw_set))
        self.assertLessEqual(stats[0]['energy_final'], stats[0]['energy_initial'] + 1e-4)
        # Verify alternating 1px vertical stripes stayed alternating!
        for x in range(1, 14, 2):
            self.assertGreater(int(res[24, x - 1, 0]) - int(res[24, x, 0]), 80)

    def test_energy_monotonic_and_diagonal_mirror_symmetry(self):
        a = np.full((32, 32, 4), (40, 56, 88, 255), dtype=np.uint8)
        for i in range(4, 28):
            a[i, i, :3] = (230, 178, 86)
        raw1 = Image.fromarray(a).resize((192, 192), Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(0.75))
        raw2 = raw1.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        o1, s1 = reconstruct_mrf_frames([raw1], (32, 32), lam=0.55)
        o2, s2 = reconstruct_mrf_frames([raw2], (32, 32), lam=0.55)
        self.assertLessEqual(s1[0]['energy_final'], s1[0]['energy_initial'] + 1e-4)
        self.assertEqual(s1[0]['mrf_switched'], s2[0]['mrf_switched'])
        np.testing.assert_array_equal(
            np.asarray(o1[0]),
            np.asarray(o2[0].transpose(Image.Transpose.FLIP_LEFT_RIGHT)),
        )

    def test_temporal_potts_reduces_flicker_and_preserves_glint_and_subpixel(self):
        frames = []
        for idx in range(4):
            a = np.full((24, 24, 4), (36, 52, 86, 255), dtype=np.uint8)
            a[:, 12:] = (218, 118, 62, 255)
            # Subpixel breathing dot moving between y=7 and y=8 inside static silhouette
            ey = 7 if idx in (0, 3) else 8
            a[ey, 5] = (240, 224, 140, 255)
            # 1-frame bright glint at frame 2
            if idx == 2:
                a[16, 6] = (255, 255, 240, 255)
            up = np.array(Image.fromarray(a).resize((144, 144), Image.Resampling.NEAREST))
            # Shift blurred vertical seam slightly (+1/-1 raw px on alternating frames -> triggers A<->B flicker without E_temp!)
            up = np.roll(up, shift=(1 if idx % 2 else 0), axis=1)
            frames.append(Image.fromarray(up).filter(ImageFilter.GaussianBlur(0.85)))

        outs_0, _ = reconstruct_mrf_frames(frames, (24, 24), lam=0.45, lam_temp=0.0, loop=True)
        outs_t, st_t = reconstruct_mrf_frames(frames, (24, 24), lam=0.45, lam_temp=0.45, loop=True)
        m0 = animation_metrics(outs_0, loop=True)
        mt = animation_metrics(outs_t, loop=True)
        self.assertLessEqual(mt['rgb_flips_ge18'], m0['rgb_flips_ge18'])
        # 1-frame glint preserved!
        self.assertGreater(outs_t[2].getpixel((6, 16))[0], 200)
        # Subpixel dot preserved at each frame!
        self.assertGreater(outs_t[0].getpixel((5, 7))[0], 180)
        self.assertGreater(outs_t[1].getpixel((5, 8))[0], 180)

    def test_cli_mrf_and_confidence_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sp = np.full((28, 28, 4), (40, 62, 98, 255), dtype=np.uint8)
            sp[6:22, 6:22] = (218, 120, 68, 255)
            buf = io.BytesIO()
            Image.fromarray(sp).resize((168, 168), Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(0.75)).convert('RGB').save(buf, format='JPEG', quality=76, subsampling=2)
            p = tmp / 'raw.jpg'
            p.write_bytes(buf.getvalue())
            out_dir = tmp / 'out_mrf'
            r = run_cli(str(p), '--size', '28x28', '--reconstruct', 'mrf', '--mrf-lambda', '0.45',
                        '--confidence-map', '--out', str(out_dir))
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((out_dir / 'confidence-map.png').is_file())
            rep = json.loads((out_dir / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(rep['cell_reconstruction']['method'], 'mrf')
            self.assertLessEqual(
                rep['cell_reconstruction']['frames'][0]['energy_final'],
                rep['cell_reconstruction']['frames'][0]['energy_initial'] + 1e-4,
            )


if __name__ == '__main__':
    unittest.main()
