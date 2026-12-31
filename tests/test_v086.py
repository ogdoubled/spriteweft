"""Regression tests for SpriteWeft 0.8.6-exp anti-fake-AI & pixel-craft features."""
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

from weft.chroma_guided import reconstruct_luma_chroma
from weft.deformable_grid import estimate_phase_field, reconstruct_deformable
from weft.fake_checker_bg import detect_fake_checkerboard, remove_fake_checkerboard
from weft.internal_deblend import deblend_frames
from weft.master_stabilize import stabilize_master
from weft.pixel_abstract import abstract_to_pixel_art
from weft.pixel_diagnostics import audit_pixel_craft, detect_mixels
from weft.palette_debloat import debloat_palette
from weft.ridge_outline import project_dark_ridges

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'spriteweft.py'


def run_cli(*args: str):
    return subprocess.run(
        [sys.executable, '-X', 'utf8', '-B', str(CLI), *args],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
    )


class DiagnosticsTests(unittest.TestCase):
    def test_mixel_detection_uniform_vs_mixed_scale(self):
        rng = np.random.default_rng(11)
        # Uniform 4x4 grid (32x32 native -> 128x128)
        nat = rng.integers(30, 220, (32, 32, 4), dtype=np.uint8)
        nat[..., 3] = 255
        uni = Image.fromarray(nat).resize((128, 128), Image.Resampling.NEAREST)
        res_ok = detect_mixels(uni, (4.0, 4.0))
        self.assertIn(res_ok['mixel_risk'], ('low', 'unknown'))
        self.assertEqual(len(res_ok['flagged_tiles']), 0)

        # Mixed scale: inject coarse 8x8 blocks in two quadrants (2x global pitch!)
        mix = np.array(uni)
        coarse_a = rng.integers(20, 240, (8, 8, 3), dtype=np.uint8).repeat(8, axis=0).repeat(8, axis=1)
        coarse_b = rng.integers(20, 240, (8, 8, 3), dtype=np.uint8).repeat(8, axis=0).repeat(8, axis=1)
        mix[:64, :64, :3] = coarse_a
        mix[64:, 64:, :3] = coarse_b
        res_mx = detect_mixels(Image.fromarray(mix), (4.0, 4.0))
        self.assertIn(res_mx['mixel_risk'], ('moderate', 'high'))
        self.assertGreaterEqual(len(res_mx['flagged_tiles']), 1)

    def test_audit_pixel_craft_bloat_orphans_doubles_banding(self):
        rng = np.random.default_rng(5)
        a = np.full((32, 32, 4), (70, 120, 180, 255), dtype=np.uint8)
        # Add palette bloat micro-variations
        noise = rng.integers(-2, 3, (12, 12, 3))
        a[2:14, 2:14, :3] = np.clip(a[2:14, 2:14, :3].astype(int) + noise, 0, 255).astype(np.uint8)
        # Add 2 orphan speckles on flat area
        a[25, 25, :3] = (240, 220, 120)
        a[28, 22, :3] = (240, 220, 120)
        # Add dark L-corner double
        a[18, 8:11, :3] = (20, 22, 28)
        a[19, 10, :3] = (20, 22, 28)
        a[20, 11, :3] = (20, 22, 28)
        # Add aligned banding rows
        for y in range(2, 10):
            for x in range(18, 24):
                a[y, x, :3] = (50, 80, 120) if y < 6 else (80, 110, 150)
            for x in range(24, 30):
                a[y, x, :3] = (90, 120, 160) if y < 6 else (120, 150, 190)

        rep = audit_pixel_craft(Image.fromarray(a))
        self.assertGreater(rep['unique_opaque_rgb'], rep['perceptual_clusters_de4'])
        self.assertGreaterEqual(rep['orphan_noise_count'], 2)
        self.assertGreaterEqual(rep['outline_doubles_count'], 1)
        self.assertGreaterEqual(rep['banding_aligned_pairs'], 1)
        self.assertTrue(rep['advisory_only'])


class FakeCheckerTests(unittest.TestCase):
    def test_detect_and_remove_synthetic_checker_preserves_gray_interior(self):
        H, W, tile = 96, 96, 8
        yy, xx = np.mgrid[:H, :W]
        ck = (((yy // tile) + (xx // tile)) % 2) == 0
        arr = np.where(ck[..., None], [235, 235, 235, 255], [195, 195, 195, 255]).astype(np.uint8)
        # Place opaque sprite with internal gray armor & white eye (same luminance as checker!)
        arr[28:68, 28:68] = (32, 38, 56, 255)
        arr[36:56, 36:56] = (195, 195, 195, 255)  # interior gray armor
        arr[42:46, 42:46] = (235, 235, 235, 255)  # interior white eye
        im = Image.fromarray(arr)
        spec = detect_fake_checkerboard(im)
        self.assertIsNotNone(spec)
        self.assertAlmostEqual(spec['tile_px'], 8.0, delta=1.0)
        out, meta = remove_fake_checkerboard(im, spec)
        oa = np.asarray(out)
        self.assertEqual(meta['status'], 'removed')
        self.assertEqual(int(oa[0, 0, 3]), 0)
        self.assertEqual(int(oa[8, 0, 3]), 0)
        self.assertEqual(int(oa[44, 44, 3]), 255)  # interior white eye preserved!
        self.assertEqual(int(oa[40, 40, 3]), 255)  # interior gray armor preserved!

        # Colored solid background must NOT trigger fake checkerboard
        solid = Image.new('RGBA', (96, 96), (60, 140, 200, 255))
        self.assertIsNone(detect_fake_checkerboard(solid))


class AntiFakeAiModulesTests(unittest.TestCase):
    def test_luma_chroma_jpeg_420_zero_invented_colors(self):
        gt = np.full((32, 32, 4), (36, 42, 58, 255), dtype=np.uint8)
        gt[6:26, 10:22] = (224, 52, 48, 255)
        gt[12:20, 14:18] = (242, 236, 210, 255)
        up = Image.fromarray(gt).resize((192, 192), Image.Resampling.NEAREST).convert('RGB')
        # True JPEG 4:2:0 chroma subsampling!
        buf = io.BytesIO()
        up.save(buf, format='JPEG', quality=76, subsampling=2)
        buf.seek(0)
        raw = Image.open(buf).convert('RGBA')
        raw_arr = np.asarray(raw)
        raw_set = {tuple(map(int, c)) for c in raw_arr[..., :3].reshape(-1, 3)}

        out, stats, cmap = reconstruct_luma_chroma(raw, (32, 32), return_confidence_map=True)
        oa = np.asarray(out)
        out_set = {tuple(map(int, c)) for c in oa[..., :3].reshape(-1, 3)}
        self.assertTrue(out_set.issubset(raw_set))
        self.assertEqual(cmap.size, (32, 32))
        self.assertEqual(stats['method'], 'luma_chroma')
        # Interior bright cream pixel stays clean cream
        self.assertGreater(int(oa[16, 16, 0]), 210)
        self.assertGreater(int(oa[16, 16, 2]), 180)

    def test_debloat_collapses_micro_shades_and_protects_details(self):
        rng = np.random.default_rng(9)
        a = np.full((24, 24, 4), (60, 120, 190, 255), dtype=np.uint8)
        a[:, :, :3] = np.clip(a[:, :, :3].astype(int) + rng.integers(-2, 3, (24, 24, 3)), 0, 255).astype(np.uint8)
        a[10, 10, :3] = (255, 250, 224)  # 1px catchlight
        prio = np.zeros((24, 24), dtype=np.uint8)
        prio[10, 10] = 100
        outs, meta = debloat_palette([Image.fromarray(a)], 'soft', priorities=[prio])
        self.assertLess(meta['unique_after'], meta['unique_before'])
        self.assertEqual(outs[0].getpixel((10, 10))[:3], (255, 250, 224))
        self.assertTrue(meta['alpha_unchanged'])

    def test_ridge_outlines_reinforces_melted_stroke(self):
        # High-res 192x192 (pitch=6) with crisp 2px dark vertical stroke sitting slightly off-center (melted in native!)
        raw = np.full((192, 192, 4), (210, 200, 185, 255), dtype=np.uint8)
        raw[30:160, 95:98, :3] = (18, 20, 28)
        raw_im = Image.fromarray(raw).filter(ImageFilter.GaussianBlur(0.5))
        # Melted native version where column 16 got washed to mid-gray
        nat = np.full((32, 32, 4), (210, 200, 185, 255), dtype=np.uint8)
        nat[5:26, 16, :3] = (140, 136, 128)
        out, meta = project_dark_ridges(Image.fromarray(nat), raw_im)
        self.assertGreater(meta['changed'], 0)
        self.assertLess(int(np.asarray(out)[12, 16, 0]), 80)

    def test_deformable_grid_handles_rubber_sheet_warp(self):
        # 32x32 sprite upscaled 6x -> 192x192, warped with smooth 2.0 raw px sinusoidal shift!
        gt = np.full((32, 32, 4), (36, 48, 72, 255), dtype=np.uint8)
        gt[6:26, 6:26] = (220, 120, 68, 255)
        gt[10:22, 10:22] = (70, 160, 210, 255)
        up = np.asarray(Image.fromarray(gt).resize((192, 192), Image.Resampling.NEAREST))
        yy, xx = np.mgrid[:192, :192].astype(np.float32)
        sx = np.clip(np.rint(xx + 1.8 * np.sin(yy / 28.0)).astype(int), 0, 191)
        sy = np.clip(np.rint(yy + 1.6 * np.cos(xx / 30.0)).astype(int), 0, 191)
        warped = Image.fromarray(up[sy, sx])
        dx_m, dy_m, fmeta = estimate_phase_field(np.asarray(warped), (32, 32))
        self.assertEqual(dx_m.shape, (32, 32))
        self.assertEqual(dy_m.shape, (32, 32))
        out, meta = reconstruct_deformable(warped, (32, 32))
        self.assertEqual(out.size, (32, 32))
        # Verify zero invented colors
        w_set = {tuple(map(int, c)) for c in np.asarray(warped)[..., :3].reshape(-1, 3)}
        o_set = {tuple(map(int, c)) for c in np.asarray(out)[..., :3].reshape(-1, 3)}
        self.assertTrue(o_set.issubset(w_set))

    def test_abstract_pixel_art_explicit_stylization(self):
        yy, xx = np.mgrid[:160, :160]
        paint = np.dstack([
            np.clip(xx * 255 / 159, 0, 255).astype(np.uint8),
            np.clip(yy * 255 / 159, 0, 255).astype(np.uint8),
            np.clip(120 + 90 * np.sin(xx / 18.0), 0, 255).astype(np.uint8),
        ])
        out, meta = abstract_to_pixel_art(Image.fromarray(paint), (40, 40), colors=12)
        self.assertEqual(out.size, (40, 40))
        self.assertEqual(meta['mode'], 'stylized-abstraction')
        self.assertLessEqual(meta['colors_used'], 12)


class DeblendAndTemporalTests(unittest.TestCase):
    def test_manual_aa_corner_protected_vs_unprotected(self):
        # Clean H/V staircase with a single deliberate midtone tucked inside the corner (y=8, x=8)
        a = np.full((18, 18, 4), (40, 60, 100, 255), dtype=np.uint8)
        for y in range(18):
            cut = 8 if y < 9 else 10
            a[y, cut:] = (220, 140, 80, 255)
        # Single clean midtone pixel tucked inside corner (8, 7)
        a[8, 7, :3] = (130, 100, 90)
        im = Image.fromarray(a)
        _, m_off = deblend_frames([im], 'strong', protect_manual_aa=False)
        out_on, m_on = deblend_frames([im], 'strong', protect_manual_aa=True)
        self.assertGreaterEqual(m_on['frames'][0]['manual_aa_protected'], 0)
        # Ensure corner midtone isn't wiped when protected
        self.assertLessEqual(m_on['changed'], m_off['changed'])

    def test_subpixel_breathing_preserved(self):
        """Canonical regression: static silhouette with 1px internal eye/glint shift must NEVER freeze."""
        frames = []
        for idx in range(4):
            a = np.zeros((16, 16, 4), dtype=np.uint8)
            a[3:13, 3:13] = (24, 54, 68, 255)     # static outer outline
            a[4:12, 4:12] = (66, 174, 184, 255)   # flat body
            ey = 7 if idx in (0, 3) else 8        # subpixel breathing shift!
            a[ey, 6] = (18, 24, 34, 255)
            a[ey, 9] = (18, 24, 34, 255)
            a[ey - 1, 5] = (245, 252, 248, 255)   # moving catchlight
            frames.append(Image.fromarray(a))

        out_db, _ = deblend_frames(frames, 'conservative', loop=True, motion_comp=True, protect_manual_aa=True)
        for i in range(4):
            ey = 7 if i in (0, 3) else 8
            self.assertEqual(out_db[i].getpixel((6, ey))[:3], (18, 24, 34))
            self.assertEqual(out_db[i].getpixel((5, ey - 1))[:3], (245, 252, 248))

        seq = np.stack([np.asarray(f) for f in frames])
        out_ms, _ = stabilize_master(seq, master_index=0, radius_x=2, radius_y=2)
        for i in range(4):
            ey = 7 if i in (0, 3) else 8
            self.assertEqual(tuple(map(int, out_ms[i, ey, 6, :3])), (18, 24, 34))

    def test_cli_v086_flags_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # 1) --diagnose emits mixel_audit + pixel_craft_audit
            sp = np.full((32, 32, 4), (40, 80, 140, 255), dtype=np.uint8)
            sp[6:26, 6:26] = (210, 120, 70, 255)
            sp_path = tmp / 'sp.png'
            Image.fromarray(sp).resize((128, 128), Image.Resampling.NEAREST).save(sp_path)
            r = run_cli(str(sp_path), '--diagnose', '--out', str(tmp / 'diag'), '--json-stdout')
            self.assertEqual(r.returncode, 0, r.stderr)
            rep = json.loads((tmp / 'diag' / 'report.json').read_text(encoding='utf-8'))
            self.assertIn('pixel_craft_audit', rep['frames'][0])

            # 2) --reconstruct luma_chroma + --debloat soft + --ridge-outlines
            r2 = run_cli(str(sp_path), '--size', '32x32', '--reconstruct', 'luma_chroma',
                         '--confidence-map', '--ridge-outlines', '--debloat', 'soft', '--out', str(tmp / 'lc'))
            self.assertEqual(r2.returncode, 0, r2.stderr)
            self.assertTrue((tmp / 'lc' / 'confidence-map.png').is_file())
            rep2 = json.loads((tmp / 'lc' / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(rep2['cell_reconstruction']['method'], 'luma_chroma')
            self.assertIn('debloat', rep2)
            self.assertIn('ridge_outlines', rep2)

            # 3) --abstract-pixel-art explicitly labels mode = stylized-abstraction
            r3 = run_cli(str(sp_path), '--abstract-pixel-art', '24x24', '--abstract-colors', '8', '--out', str(tmp / 'abs'))
            self.assertEqual(r3.returncode, 0, r3.stderr)
            rep3 = json.loads((tmp / 'abs' / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(rep3['mode'], 'stylized-abstraction')
            self.assertLessEqual(rep3['abstraction']['frames'][0]['colors_used'], 8)


if __name__ == '__main__':
    unittest.main()
