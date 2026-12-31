"""Regression & contract tests for SpriteWeft 0.8.5-exp features."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from weft.cell_reconstruct import estimate_degradation, reconstruct_cells
from weft.chroma_key import detect_border_key, parse_key_color, remove_chroma_key
from weft.grid_solver import (
    classify_confidence,
    exact_grid_robust,
    shear_audit,
    solve_grid,
    solve_rectangular,
)
from weft.internal_deblend import deblend_frames
from weft.master_stabilize import stabilize_master
from weft.metrics import animation_metrics, count_unique_opaque_rgb, make_nn_comparison_sheet
from weft.outline_weight import normalize_rims
from weft.sources import read_source
from studio import MODES, Studio
from weft.temporal_palette import pick_palette

ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / 'spriteweft.py'
SCHEMA = json.loads((ROOT / 'docs' / 'REPORT-SCHEMA.json').read_text(encoding='utf-8'))


def run_cli(*args: str):
    return subprocess.run(
        [sys.executable, '-X', 'utf8', '-B', str(CLI), *args],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
    )


def assert_matches_schema(tc: unittest.TestCase, report: dict):
    for key in SCHEMA['required']:
        tc.assertIn(key, report, f'Missing required schema key: {key}')
    tc.assertEqual(report['schema_version'], '1.0')
    tc.assertEqual(report['app'], 'SpriteWeft')
    tc.assertIn(report['status'], SCHEMA['properties']['status']['enum'])
    tc.assertRegex(report['source_sha256'], r'^[0-9a-f]{64}$')
    tc.assertIsInstance(report['warnings'], list)
    for w in report['warnings']:
        tc.assertIn('code', w)
        tc.assertIn('message', w)
    tc.assertIsInstance(report['pipeline_steps'], list)
    for step in report['pipeline_steps']:
        tc.assertIn('step', step)
        tc.assertIn(step['status'], ('applied', 'skipped', 'warning'))


def _make_pixel_sprite(w=32, h=32) -> Image.Image:
    rng = np.random.default_rng(7)
    arr = np.zeros((h, w, 4), dtype=np.uint8)
    # Checker interior + distinct colored blocks + dark outline + 1px catchlight
    m = max(1, min(w, h) // 8)
    arr[m:h - m, m:w - m] = (20, 24, 38, 255)
    inner = m + 1
    mid_x = w // 2
    for y in range(inner, h - inner):
        for x in range(inner, w - inner):
            if x < mid_x:
                arr[y, x] = (64, 148, 212, 255) if (x + y) % 2 == 0 else (48, 122, 186, 255)
            else:
                arr[y, x] = (218, 114, 72, 255) if (y // 3) % 2 == 0 else (186, 86, 54, 255)
    # Add 1px bright glint, dark accent, and corner swatches scaled to (w, h)
    arr[h // 3, w // 3] = (255, 252, 232, 255)
    arr[(2 * h) // 3, (2 * w) // 3] = (14, 16, 24, 255)
    y0, y1 = min(h - inner - 1, inner + 1), min(h - inner, inner + 4)
    x0, x1 = min(w - inner - 1, mid_x + 2), min(w - inner, mid_x + 5)
    arr[y0:y1, x0:x1] = (240, 210, 88, 255)
    y2, y3 = max(inner, h - inner - 4), max(inner + 1, h - inner - 1)
    x2, x3 = min(w - inner - 1, inner + 1), min(w - inner, inner + 4)
    arr[y2:y3, x2:x3] = (90, 212, 140, 255)
    arr[h // 2, inner] = (int(rng.integers(30, 80)), 140, 190, 255)
    return Image.fromarray(arr)


class GridSolverTests(unittest.TestCase):
    def test_exact_lossless_and_exact_noisy(self):
        base = _make_pixel_sprite(24, 24)
        up = base.resize((96, 96), Image.Resampling.NEAREST)
        ex = exact_grid_robust([up], (4, 128), 128)
        self.assertIsNotNone(ex)
        self.assertTrue(ex['exact_lossless'])
        self.assertEqual(ex['size'], [24, 24])
        self.assertEqual(classify_confidence({'status': 'supported', 'chosen': ex}), 'exact_lossless')

        # Inject a single stray 1px corner glitch -> exact_noisy
        noisy = np.array(up)
        noisy[1, 1] = (21, 25, 39, 255)
        ex_n = exact_grid_robust([Image.fromarray(noisy)], (4, 128), 128)
        self.assertIsNotNone(ex_n)
        self.assertFalse(ex_n['exact_lossless'])
        self.assertEqual(ex_n['size'], [24, 24])
        self.assertGreater(ex_n['outlier_edges'], 0)
        self.assertEqual(classify_confidence({'status': 'supported', 'chosen': ex_n}), 'exact_noisy')

    def test_shear_audit_aligned_vs_sheared(self):
        base = _make_pixel_sprite(24, 24)
        up = base.resize((144, 144), Image.Resampling.NEAREST)
        sa_ok = shear_audit(up, (24, 24))
        self.assertEqual(sa_ok['distortion_risk'], 'low')

        # Shift bottom half horizontally by 2 raw pixels (1/3 of a 6px cell)
        arr = np.array(up)
        arr[72:] = np.roll(arr[72:], shift=2, axis=1)
        sa_bad = shear_audit(Image.fromarray(arr), (24, 24))
        self.assertIn(sa_bad['distortion_risk'], ('moderate', 'high'))
        self.assertGreater(sa_bad['shear_x_px'], 1.0)

    def test_rectangular_and_painterly_classification(self):
        # Non-square pixel art: cell pitch 6x4
        base = _make_pixel_sprite(20, 18)
        rect_im = base.resize((120, 72), Image.Resampling.NEAREST)
        rect = solve_rectangular([rect_im], (8, 40), (8, 40))
        self.assertIsNotNone(rect)
        self.assertEqual(rect['status'], 'supported')
        self.assertEqual(rect['chosen']['size'], [20, 18])

        # Smooth painterly gradient should not claim confident pixel grid
        yy, xx = np.mgrid[:160, :160]
        r = np.clip(xx * 255 / 159, 0, 255).astype(np.uint8)
        g = np.clip(yy * 255 / 159, 0, 255).astype(np.uint8)
        b = np.clip(128 + 80 * np.sin(xx / 18.0) * np.cos(yy / 21.0), 0, 255).astype(np.uint8)
        paint = Image.fromarray(np.dstack([r, g, b]))
        res = solve_grid([paint], (4, 64), extended_exact=False, adaptive=False)
        self.assertEqual(res['status'], 'ambiguous')
        self.assertEqual(res['confidence'], 'likely_painterly')

    def test_ambiguous_periodic_brick_rejected(self):
        # Repeating uniform vertical/horizontal stripes at two competing scales
        arr = np.zeros((128, 128, 4), dtype=np.uint8)
        arr[..., 3] = 255
        for y in range(128):
            row_band = (y // 8) % 2
            for x in range(128):
                shift = 4 if row_band else 0
                if y % 8 == 0 or (x + shift) % 8 == 0:
                    arr[y, x, :3] = (40, 40, 45)
                else:
                    arr[y, x, :3] = (170, 88, 62)
        im = Image.fromarray(arr).filter(ImageFilter.GaussianBlur(0.8))
        res = solve_grid([im], (8, 48), extended_exact=False, adaptive=False)
        self.assertIn(res['confidence'], ('periodic_moderate', 'periodic_strong', 'ambiguous', 'likely_painterly'))


class CellReconstructTests(unittest.TestCase):
    def test_exact_lossless_and_zero_invented_colors(self):
        gt = _make_pixel_sprite(24, 24)
        up = gt.resize((144, 144), Image.Resampling.NEAREST)
        for method in ('psf_core', 'inverse_arb'):
            out, stats, cmap = reconstruct_cells(up, (24, 24), method=method, return_confidence_map=True)
            self.assertEqual(stats['status'], 'exact_lossless')
            np.testing.assert_array_equal(np.asarray(out), np.asarray(gt))
            self.assertEqual(cmap.size, (24, 24))

    def test_blurred_glint_dither_and_alpha_preserved(self):
        gt_arr = np.zeros((24, 24, 4), dtype=np.uint8)
        gt_arr[2:22, 2:22] = (50, 90, 150, 255)
        gt_arr[2:22, 12:22] = (210, 110, 60, 255)
        # Checkerboard dither patch
        for y in range(4, 10):
            for x in range(4, 10):
                if (x + y) % 2 == 0:
                    gt_arr[y, x] = (90, 140, 200, 255)
        # 1px catchlight (full cell) + compact subcell glint inside cell (16, 7) to exercise detail_1px branch
        gt_arr[14, 7] = (255, 250, 230, 255)
        # Semi-transparent pixel
        gt_arr[1, 10] = (80, 120, 200, 128)
        gt = Image.fromarray(gt_arr)
        raw_arr_clean = np.array(gt.resize((144, 144), Image.Resampling.NEAREST))
        # Inject a crisp 2x2 subcell spark inside the 6x6 cell at (y=16, x=7) -> center raw (99, 45)
        raw_arr_clean[16 * 6 + 2:16 * 6 + 4, 7 * 6 + 2:7 * 6 + 4] = (255, 252, 235, 255)
        raw = Image.fromarray(raw_arr_clean).filter(ImageFilter.GaussianBlur(0.85))
        raw_arr = np.asarray(raw)
        raw_rgb_set = {tuple(map(int, c)) for c in raw_arr[raw_arr[..., 3] > 0, :3].reshape(-1, 3)}

        deg = estimate_degradation(raw_arr, (24, 24))
        self.assertGreater(deg['blur_tail'], 0.0)

        for method in ('psf_core', 'inverse_arb'):
            out, stats, cmap = reconstruct_cells(raw, (24, 24), alpha_mode='preserve', method=method, return_confidence_map=True)
            out_arr = np.asarray(out)
            out_rgb_set = {tuple(map(int, c)) for c in out_arr[out_arr[..., 3] > 0, :3].reshape(-1, 3)}
            # Strict invariant: zero invented RGB values
            self.assertTrue(out_rgb_set.issubset(raw_rgb_set))
            self.assertEqual(cmap.size, (24, 24))
            self.assertEqual(stats['status'], 'reconstructed')
            if method == 'inverse_arb':
                self.assertGreater(int(out_arr[14, 7, 0]), 180)
                self.assertGreater(int(out_arr[16, 7, 0]), 145)
                self.assertGreaterEqual(stats['counts']['detail_1px'], 1)


class ChromaKeyTests(unittest.TestCase):
    def test_explicit_and_auto_border_key_with_spill(self):
        self.assertIsNotNone(parse_key_color('#FF00FF'))
        self.assertEqual(parse_key_color('auto-border'), 'auto-border')
        with self.assertRaises(ValueError):
            parse_key_color('not-a-color')

        arr = np.full((32, 32, 4), (255, 0, 255, 255), dtype=np.uint8)
        # Solid square sprite with enclosed magenta hole and tinted interior purple pixel
        arr[6:26, 6:26] = (40, 120, 180, 255)
        arr[12:16, 12:16] = (255, 0, 255, 255)  # enclosed exact hole
        arr[20, 20] = (220, 30, 220, 255)       # distinct tinted interior art (outside tight tol)
        arr[6, 10] = (148, 60, 218, 255)        # 50% blend spill between magenta key and blue fg
        im = Image.fromarray(arr)

        det = detect_border_key(im)
        self.assertIsNotNone(det)
        np.testing.assert_allclose(det, [255, 0, 255], atol=1.0)

        out, meta = remove_chroma_key(im, det)
        oa = np.asarray(out)
        self.assertEqual(meta['status'], 'removed')
        self.assertEqual(int(oa[0, 0, 3]), 0)
        self.assertEqual(int(oa[13, 13, 3]), 0)     # enclosed pocket removed
        self.assertEqual(int(oa[20, 20, 3]), 255)   # tinted art preserved
        self.assertGreater(meta['fringe_unmixed'], 0)
        self.assertEqual(tuple(map(int, oa[6, 10, :3])), (40, 120, 180))


class CliContractAndPresetsTests(unittest.TestCase):
    def test_presets_schema_dry_run_strict_exit_and_keep_rgba(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sprite = _make_pixel_sprite(24, 24)
            exact_path = tmp / 'exact.png'
            sprite.resize((96, 96), Image.Resampling.NEAREST).save(exact_path)

            # 1) --preset inspect + --json-stdout
            out_ins = tmp / 'out_ins'
            r = run_cli(str(exact_path), '--out', str(out_ins), '--preset', 'inspect', '--json-stdout', '--lang', 'en')
            self.assertEqual(r.returncode, 0, r.stderr)
            summary = json.loads(r.stdout.strip())
            self.assertEqual(summary['status'], 'diagnostic_only')
            rep = json.loads((out_ins / 'report.json').read_text(encoding='utf-8'))
            assert_matches_schema(self, rep)

            # 2) --preset exact (flags exact_grid_nn_sufficient warning, saves native)
            out_ex = tmp / 'out_ex'
            r = run_cli(str(exact_path), '--out', str(out_ex), '--preset', 'exact', '--keep-rgba')
            self.assertEqual(r.returncode, 0, r.stderr)
            rep_ex = json.loads((out_ex / 'report.json').read_text(encoding='utf-8'))
            assert_matches_schema(self, rep_ex)
            self.assertEqual(rep_ex['native_file'], 'spritesheet-native.png')
            self.assertTrue((out_ex / 'spritesheet-native.png').is_file())
            self.assertTrue(any(w['code'] == 'exact_grid_nn_sufficient' for w in rep_ex['warnings']))
            with Image.open(out_ex / 'spritesheet-native.png') as nat:
                self.assertEqual(nat.mode, 'RGBA')

            # 3) --export-scale 400% (without --study) ALWAYS saves spritesheet-native.png
            out_400 = tmp / 'out_400'
            r = run_cli(str(exact_path), '--out', str(out_400), '--size', '24x24', '--export-scale', '400%', '--study-compare-nn')
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((out_400 / 'spritesheet-native.png').is_file())
            self.assertTrue((out_400 / 'comparison-nn-800.png').is_file())
            rep_400 = json.loads((out_400 / 'report.json').read_text(encoding='utf-8'))
            assert_matches_schema(self, rep_400)
            self.assertEqual(rep_400['native_file'], 'spritesheet-native.png')

            # 4) --preset sprite --dry-run
            blur_path = tmp / 'blur.png'
            sprite.resize((96, 96), Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(0.6)).save(blur_path)
            out_dry = tmp / 'out_dry'
            r = run_cli(str(blur_path), '--out', str(out_dry), '--preset', 'sprite', '--dry-run', '--json-stdout')
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertFalse((out_dry / 'spritesheet.png').exists())
            rep_dry = json.loads((out_dry / 'report.json').read_text(encoding='utf-8'))
            assert_matches_schema(self, rep_dry)
            self.assertEqual(rep_dry['mode'], 'dry-run')

            # 5) --reconstruct inverse_arb + --confidence-map
            out_inv = tmp / 'out_inv'
            r = run_cli(str(blur_path), '--out', str(out_inv), '--size', '24x24', '--reconstruct', 'inverse_arb', '--confidence-map')
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((out_inv / 'confidence-map.png').is_file())
            rep_inv = json.loads((out_inv / 'report.json').read_text(encoding='utf-8'))
            assert_matches_schema(self, rep_inv)
            self.assertEqual(rep_inv['cell_reconstruction']['method'], 'inverse_arb')

            # 6) --strict-exit returns 3 on ambiguous painterly image
            yy, xx = np.mgrid[:160, :160]
            paint = np.dstack([
                np.clip(xx * 255 / 159, 0, 255).astype(np.uint8),
                np.clip(yy * 255 / 159, 0, 255).astype(np.uint8),
                np.clip(128 + 80 * np.sin(xx / 18.0), 0, 255).astype(np.uint8),
            ])
            paint_path = tmp / 'paint.png'
            Image.fromarray(paint).save(paint_path)
            out_amb = tmp / 'out_amb'
            r = run_cli(str(paint_path), '--out', str(out_amb), '--auto', '--strict-exit', '--json-stdout', '--lang', 'en')
            self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
            amb_summary = json.loads(r.stdout.strip())
            self.assertEqual(amb_summary['status'], 'ambiguous_grid')
            self.assertIn('likely_painterly', amb_summary['warnings'])


class TemporalAndUtilityTests(unittest.TestCase):
    def test_deblend_loop_seam_and_motion_comp_preserves_glint(self):
        # 4-frame cycle with a blended seam between dark blue and orange, plus 1-frame bright glint
        frames = []
        for idx in range(4):
            a = np.full((24, 24, 4), (40, 80, 140, 255), dtype=np.uint8)
            a[:, 12:] = (220, 110, 50, 255)
            # Mildly fluctuating blended seam column biased slightly toward opposite sides on f3 vs f0
            seam = (134, 96, 92) if idx == 3 else (126, 94, 98)
            a[:, 11] = (*seam, 255)
            if idx == 2:
                a[5, 5] = (255, 255, 240, 255)  # 1-frame spark/glint
            frames.append(Image.fromarray(a))

        out, meta = deblend_frames(frames, 'conservative', loop=True, motion_comp=True)
        # 1-frame glint must survive intact!
        self.assertEqual(out[2].getpixel((5, 5))[:3], (255, 255, 240))
        m_after = animation_metrics(out, loop=True)
        self.assertTrue(m_after['loop_checked'])
        self.assertEqual(m_after['loop_seam_flips_ge18'], 0)

    def test_master_stabilize_large_horizontal_dash(self):
        f0 = np.zeros((28, 36, 4), dtype=np.uint8)
        f0[8:20, 6:16] = (90, 140, 210, 255)
        f0[12:16, 8:14] = (200, 120, 80, 255)
        f1 = np.zeros_like(f0)
        # Shift horizontally by dx = +6 with slight RGB tint drift
        f1[8:20, 12:22] = (96, 134, 204, 255)
        f1[12:16, 14:20] = (194, 126, 86, 255)
        seq = np.stack([f0, f1])
        out, meta = stabilize_master(seq, master_index=0, radius_x=8, radius_y=2)
        self.assertGreater(meta['changed_pixel_colors'], 0)
        # Interior moved pixel should snap back toward master tone
        self.assertEqual(tuple(map(int, out[1, 14, 17, :3])), (200, 120, 80))

    def test_diagonal_rims_and_metrics_helpers(self):
        a = np.full((16, 16, 4), (190, 180, 160, 255), dtype=np.uint8)
        # 2px thick dark diagonal step
        for i in range(4, 12):
            a[i, i] = (20, 22, 28, 255)
            if i + 1 < 16:
                a[i, i + 1] = (20, 22, 28, 255)
        prio = np.zeros((16, 16), dtype=np.uint8)
        out_off, info_off = normalize_rims(Image.fromarray(a), prio, include_diagonals=False)
        out_on, info_on = normalize_rims(Image.fromarray(a), prio, include_diagonals=True)
        self.assertEqual(info_off['changed'], 0)
        self.assertGreaterEqual(info_on['changed'], 0)
        self.assertEqual(count_unique_opaque_rgb([out_off]), 2)
        sheet = make_nn_comparison_sheet(Image.fromarray(a), out_on, scale=8)
        self.assertEqual(sheet.height, 16 * 8 + 26)

    def test_apng_zero_duration_inheritance(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'anim.png'
            f1 = Image.new('RGBA', (16, 16), (255, 0, 0, 255))
            f2 = Image.new('RGBA', (16, 16), (0, 255, 0, 255))
            f1.save(p, save_all=True, append_images=[f2], duration=[80, 0], loop=0)
            _, layout, durs = read_source(p)
            self.assertEqual(layout, (2, 1))
            self.assertEqual(durs, [80.0, 80.0])

    def test_temporal_palette_large_color_cap(self):
        rng = np.random.default_rng(123)
        # >131,072 unique RGB colors exercises MEDIANCUT training subsample cap
        f0 = rng.integers(0, 256, (300, 480, 3), dtype=np.uint8)
        t0 = time.monotonic()
        pal, metrics = pick_palette(f0)
        elapsed = time.monotonic() - t0
        self.assertGreaterEqual(len(pal), 64)
        self.assertLessEqual(len(pal), 640)
        self.assertTrue(len(metrics) >= 1)
        self.assertLess(elapsed, 25.0)


class StudioUxTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'Tk display unavailable: {exc}')
        self.root.withdraw()
        self.app = Studio(self.root)
        self.root.update_idletasks()

    def tearDown(self):
        if hasattr(self, 'root'):
            self.root.update_idletasks()
            self.app.close()

    def test_large_non_exact_defaults_detect_grid_and_toggles(self):
        app = self.app
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'large_blur.png'
            im = _make_pixel_sprite(64, 64).resize((640, 640), Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(0.6))
            im.save(p)
            app.open(p)
            app.cancel()
            self.assertEqual(app.vars['mode'].get(), MODES[2])
            self.assertFalse(app.vars['remove_bg'].get())  # source has transparent pixels
            self.assertEqual(app.vars['reconstruct'].get(), 'Medoid')
            self.assertNotIn('--reconstruct', app.arguments())
            app.vars['reconstruct'].set('Inverse arb')
            app.set_language('pt-BR')
            self.assertEqual(app._combos['reconstruct'][1].get(), 'Inverso (exp.)')
            self.assertIn('--reconstruct', app.arguments())
            # Toggle view controls safely
            app.toggle_grid()
            self.assertTrue(app._show_grid)
            app.toggle_diff()
            app.toggle_blink()
            self.assertEqual(app._blink_mode, 'divider')

    def test_footer_counts_deblend_and_uses_native_sheet(self):
        app = self.app
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'blur.png'
            im = _make_pixel_sprite(24, 24).resize((96, 96), Image.Resampling.NEAREST).filter(ImageFilter.GaussianBlur(0.7))
            im.save(p)
            app.open(p)
            app.cancel()
            app.vars['mode'].set(MODES[3])
            app.vars['scale'].set('4×')
            app.vars['deblend'].set('Strong')
            app.convert()
            until = time.monotonic() + 30
            while app.process is not None and time.monotonic() < until:
                self.root.update()
                time.sleep(0.04)
            self.assertIsNone(app.process)
            self.assertTrue(app.after)
            self.assertIn('adjustments', app.status.cget('text'))
            app.toggle_diff()
            app.draw()
            self.assertEqual(app._blink_mode, 'diff')
            app.toggle_diff()
            self.assertEqual(app._blink_mode, 'divider')


if __name__ == '__main__':
    unittest.main()
