"""Regression tests for matte-aware white background, halo, and enclosed-gap removal."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from spriteweft import main, combine, split
from weft.white_bg import detect_white_background


def _save_jpeg(im, path, quality=85):
    im.convert('RGB').save(path, format='JPEG', quality=quality)


def _make_detailed_sprite():
    """36x36 sprite combining outer silhouette, thin red thread, 1px horn tip,
    two enclosed white background gaps, and five legitimate white interior details."""
    nat = np.full((36, 36, 4), [255, 255, 255, 255], np.uint8)
    # Dark silhouette outline & crimson torso
    nat[4:32, 5:29] = [28, 20, 34, 255]
    nat[5:31, 6:28] = [150, 45, 70, 255]
    # 1px dark horn tip protruding into white background
    nat[1:4, 16] = [28, 20, 34, 255]
    # 1px thin red thread sticking out horizontally into white background
    nat[18, 29:34] = [195, 28, 42, 255]
    # Legitimate 1x1 pure-white eye glint completely inside a dark pupil
    nat[7:10, 8:11] = [15, 15, 18, 255]
    nat[8, 9] = [255, 255, 255, 255]
    # Legitimate 2x2 white eye sclera touching peach skin, golden iris, and dark lash
    nat[7:13, 14:21] = [250, 215, 185, 255]
    nat[8, 15:20] = [25, 18, 28, 255]
    nat[9:11, 15:17] = [255, 255, 255, 255]
    nat[9:11, 17:19] = [225, 155, 25, 255]
    # Legitimate 2x1 white teeth inside peach face
    nat[12, 16:18] = [255, 255, 255, 255]
    # Legitimate 4x4 shaded white shirt/cloth inside dark outline
    nat[14:20, 7:13] = [28, 20, 34, 255]
    nat[15:19, 8:12] = [255, 255, 255, 255]
    nat[18, 8:12] = [212, 216, 226, 255]
    nat[15:19, 11] = [212, 216, 226, 255]
    # Legitimate 1x3 bright specular highlight on brown armor/horn patch
    nat[22:28, 22:27] = [138, 88, 52, 255]
    nat[23:26, 24] = [255, 252, 248, 255]
    # Large enclosed white background gap (4x4) ringed by dark outline
    nat[15:21, 16:22] = [28, 20, 34, 255]
    nat[16:20, 17:21] = [255, 255, 255, 255]
    # Small enclosed white background gap (2x2) ringed by dark outline
    nat[24:28, 10:14] = [28, 20, 34, 255]
    nat[25:27, 11:13] = [255, 255, 255, 255]
    return nat


class WhiteBackgroundTests(unittest.TestCase):
    def call(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            main(list(args))

    def test_jpeg_halo_enclosed_gaps_thin_features_and_white_details(self):
        nat = _make_detailed_sprite()
        # Test both integer (4x) and fractional (~3.56x, matching AI spritesheets) scales.
        for scaled_wh in ((144, 144), (128, 128)):
            with self.subTest(scaled_wh=scaled_wh), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                src = root / 'sprite.jpg'
                dst = root / 'out'
                up = Image.fromarray(nat[..., :3]).resize(scaled_wh, Image.Resampling.NEAREST)
                _save_jpeg(up, src, quality=85)
                original_bytes = src.read_bytes()

                self.call(str(src), '--size', '36x36', '--quality', '--study', '--out', str(dst))
                self.assertEqual(src.read_bytes(), original_bytes)

                report = json.loads((dst / 'report.json').read_text(encoding='utf-8'))
                self.assertEqual(report['white_background']['status'], 'removed')
                self.assertGreaterEqual(report['white_background']['enclosed_gaps'], 2)

                with Image.open(dst / 'spritesheet-native.png') as native_im, Image.open(dst / 'spritesheet.png') as study_im:
                    arr = np.asarray(native_im.convert('RGBA'))
                    # Study output must be exact 800% nearest-neighbor enlargement.
                    self.assertEqual(study_im.size, (36 * 8, 36 * 8))
                    np.testing.assert_array_equal(
                        np.asarray(study_im.convert('RGBA')),
                        arr.repeat(8, axis=0).repeat(8, axis=1),
                    )

                vis = arr[..., 3] == 255
                # Crisp binary alpha (no semi-transparent halo fringe).
                self.assertTrue(set(np.unique(arr[..., 3]).tolist()) <= {0, 255})
                # Exterior border completely transparent.
                self.assertTrue(np.all(~vis[0, :]) and np.all(~vis[-1, :]) and np.all(~vis[:, 0]) and np.all(~vis[:, -1]))
                # Both enclosed white gaps removed cleanly.
                self.assertTrue(np.all(~vis[16:20, 17:21]), '4x4 enclosed gap must be transparent')
                self.assertTrue(np.all(~vis[25:27, 11:13]), '2x2 enclosed gap must be transparent')
                # Thin 1px red thread preserved and stays vivid red (not washed-out pink!).
                self.assertTrue(np.all(vis[18, 29:34]), '1px thin red thread must survive')
                thread_rgb = arr[18, 29:34, :3].astype(int)
                redness = thread_rgb[:, 0] - np.maximum(thread_rgb[:, 1], thread_rgb[:, 2])
                self.assertGreaterEqual(int(redness.min()), 70, f'Red thread washed out: {thread_rgb.tolist()}')
                # 1px dark horn tip preserved.
                self.assertTrue(np.all(vis[1:4, 16]), '1px dark horn tip must survive')
                # All five legitimate white interior details preserved opaque and bright.
                self.assertTrue(vis[8, 9], '1x1 pure-white eye glint inside black pupil must survive')
                self.assertGreaterEqual(int(arr[8, 9, :3].mean()), 220)
                self.assertTrue(np.all(vis[9:11, 15:17]), '2x2 white sclera must survive')
                self.assertTrue(np.all(vis[12, 16:18]), '2x1 white teeth must survive')
                self.assertTrue(np.all(vis[15:19, 8:12]), '4x4 shaded white cloth must survive')
                self.assertTrue(np.all(vis[23:26, 24]), '1x3 bright specular highlight must survive')
                # No light gray/white halo pixels stuck on the outer/gap silhouette.
                ring = ndi.binary_dilation(~vis, structure=np.ones((3, 3))) & vis
                ring_rgb = arr[ring, :3].astype(int)
                light_halo = (ring_rgb.mean(axis=1) >= 180) & (np.ptp(ring_rgb, axis=1) <= 40)
                self.assertEqual(int(light_halo.sum()), 0, f'Residual light halos found: {ring_rgb[light_halo].tolist()}')

    def test_thin_red_stroke_straddling_fractional_seam_survives(self):
        # Simulate a 2-raw-px-tall horizontal red thread straddling a 3.55px cell seam.
        raw = np.full((128, 128, 3), 255, np.uint8)
        raw[36:92, 24:64] = [30, 22, 36]
        raw[40:88, 28:60] = [140, 40, 65]
        # 2-raw-px horizontal red thread right at y=63..64 (straddling native row 17/18 seam)
        raw[63:65, 64:92] = [185, 26, 38]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'seam_thread.jpg'
            dst = root / 'out'
            _save_jpeg(Image.fromarray(raw), src, quality=85)
            self.call(str(src), '--size', '36x36', '--out', str(dst))
            with Image.open(dst / 'spritesheet.png') as out_im:
                arr = np.asarray(out_im.convert('RGBA'))
            # Thread extends from x=18..25 across row 17 or 18
            band = arr[17:19, 18:26]
            cols_present = (band[..., 3] == 255).any(axis=0)
            self.assertGreaterEqual(int(cols_present.sum()), 6, 'Straddling thin red thread should stay continuous')
            vis_rgb = band[band[..., 3] == 255, :3].astype(int)
            redness = vis_rgb[:, 0] - np.maximum(vis_rgb[:, 1], vis_rgb[:, 2])
            self.assertGreaterEqual(int(redness.min()), 40)
            self.assertGreaterEqual(float(np.median(redness)), 60.0)
            self.assertLessEqual(float(np.median(vis_rgb.mean(axis=1))), 135.0)

    def test_transparent_png_preserved_by_default(self):
        nat = np.zeros((24, 24, 4), np.uint8)
        nat[6:18, 6:18] = [40, 30, 50, 255]
        nat[8:16, 8:16] = [255, 255, 255, 255]  # white interior
        nat[6:18, 18] = [255, 255, 255, 255]    # white cape touching transparent edge
        nat[4:6, 10:14] = [220, 180, 90, 96]    # translucent glow
        up = Image.fromarray(nat).resize((96, 96), Image.Resampling.NEAREST)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'transparent.png'
            out_default = root / 'default'
            out_explicit = root / 'explicit'
            up.save(src)

            self.call(str(src), '--period', '4', '--out', str(out_default))
            self.call(str(src), '--period', '4', '--remove-white-bg', '--out', str(out_explicit))

            r_def = json.loads((out_default / 'report.json').read_text(encoding='utf-8'))
            r_exp = json.loads((out_explicit / 'report.json').read_text(encoding='utf-8'))
            self.assertNotIn('white_background', r_def)
            self.assertEqual(r_exp['white_background']['status'], 'skipped')
            self.assertEqual(r_exp['white_background']['reason'], 'already-transparent')

            with Image.open(out_default / 'spritesheet.png') as im_def, Image.open(out_explicit / 'spritesheet.png') as im_exp:
                np.testing.assert_array_equal(np.asarray(im_def), nat)
                np.testing.assert_array_equal(np.asarray(im_exp), nat)

    def test_non_white_backgrounds_and_no_remove_opt_out(self):
        for name, bg_rgb in [
            ('parchment', (244, 225, 210)),
            ('cool-gray', (225, 230, 233)),
            ('mid-gray', (95, 95, 95)),
            ('navy', (20, 30, 60)),
        ]:
            with self.subTest(bg=name):
                a = np.full((64, 64, 4), (*bg_rgb, 255), np.uint8)
                a[16:48, 16:48, :3] = (30, 20, 40)
                matte, info = detect_white_background(Image.fromarray(a))
                self.assertIsNone(matte)
                self.assertEqual(info['reason'], 'non-white-border')

        # Opt-out --no-remove-white-bg preserves opaque white background.
        nat = _make_detailed_sprite()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'white.jpg'
            dst = root / 'kept'
            _save_jpeg(Image.fromarray(nat[..., :3]).resize((144, 144), Image.Resampling.NEAREST), src, quality=90)
            self.call(str(src), '--size', '36x36', '--no-remove-white-bg', '--out', str(dst))
            r = json.loads((dst / 'report.json').read_text(encoding='utf-8'))
            self.assertNotIn('white_background', r)
            with Image.open(dst / 'spritesheet.png') as kept:
                self.assertEqual(kept.convert('RGBA').getchannel('A').getextrema(), (255, 255))

    def test_mixed_per_frame_grids_full_rgb_and_empty_slots(self):
        # 1. Mixed per-frame grids (pitches 4, 6, 8) on a white background JPEG.
        rng = np.random.default_rng(77)
        originals = []
        upscaled = []
        for pitch in (4, 6, 8):
            w, h = 192 // pitch, 144 // pitch
            a = np.full((h, w, 3), 255, np.uint8)
            # Crisp dark-outlined textured sprite with distinct interior colors
            m = max(2, min(w, h) // 6)
            a[m:-m, m:-m] = [24, 18, 30]
            a[m + 1:-m - 1, m + 1:-m - 1] = rng.integers(30, 210, (h - 2 * m - 2, w - 2 * m - 2, 3), dtype=np.uint8)
            originals.append(a)
            upscaled.append(Image.fromarray(a).resize((192, 144), Image.Resampling.NEAREST))

        sheet = combine([f.convert('RGBA') for f in upscaled], (3, 1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'mixed.jpg'
            dst = root / 'out'
            _save_jpeg(sheet, src, quality=92)
            self.call(str(src), '--auto', '--layout', '3x1', '--frames', '--study', '--out', str(dst))
            r = json.loads((dst / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(r['grid_search']['method'], 'per-frame')
            self.assertTrue(r['grid_search']['mixed_sizes'])
            self.assertEqual([tuple(c['size']) for c in r['grid_search']['per_frame']],
                             [(a.shape[1], a.shape[0]) for a in originals])
            self.assertEqual(r['white_background']['status'], 'removed')
            for i, orig in enumerate(originals, 1):
                with Image.open(dst / 'frames' / f'{i:03d}.png') as frame_im:
                    self.assertEqual(frame_im.size, (orig.shape[1] * 8, orig.shape[0] * 8))
                    arr = np.asarray(frame_im.convert('RGBA'))
                    self.assertEqual(int(arr[0, 0, 3]), 0)

        # 2. Full RGB (>256 unique opaque RGB colors) + empty white slot in 2x2 sheet.
        slots = []
        for idx in range(3):
            a = np.full((32, 32, 3), 255, np.uint8)
            a[4:28, 4:28] = [25, 20, 30]
            # Fill interior with >120 unique RGB shades per frame (>350 unique across sheet)
            yy, xx = np.mgrid[5:27, 5:27]
            a[5:27, 5:27, 0] = (40 + xx * 7 + idx * 17) % 200
            a[5:27, 5:27, 1] = (30 + yy * 6 + idx * 23) % 190
            a[5:27, 5:27, 2] = (50 + (xx + yy) * 4 + idx * 31) % 210
            slots.append(Image.fromarray(a).resize((128, 128), Image.Resampling.NEAREST).convert('RGBA'))
        # 4th slot is empty pure white!
        slots.append(Image.new('RGBA', (128, 128), (255, 255, 255, 255)))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'fullrgb.jpg'
            dst = root / 'out'
            _save_jpeg(combine(slots, (2, 2)), src, quality=92)
            self.call(str(src), '--layout', '2x2', '--size', '32x32', '--out', str(dst))
            r = json.loads((dst / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(r['white_background']['empty_frames'], 1)
            with Image.open(dst / 'spritesheet.png') as out_im:
                frames = split(out_im.convert('RGBA'), (2, 2))
                # Empty 4th slot is completely transparent.
                self.assertEqual(np.asarray(frames[3])[..., 3].max(), 0)
                arr = np.asarray(out_im.convert('RGBA'))
                unique_rgb = len(np.unique(arr[arr[..., 3] == 255, :3], axis=0))
                self.assertGreater(unique_rgb, 256, 'PNG output must keep full RGB without global 256-color quantization')

    def test_animation_white_bg_and_export_only_flag(self):
        nat = _make_detailed_sprite()
        frames = []
        for shift in (0, 1, 0):
            f = np.full_like(nat, [255, 255, 255, 255])
            f[:, shift:36] = nat[:, :36 - shift]
            frames.append(Image.fromarray(f[..., :3]).resize((144, 144), Image.Resampling.NEAREST).convert('RGBA'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'anim.jpg'
            dst = root / 'out'
            _save_jpeg(combine(frames, (3, 1)), src, quality=88)
            self.call(str(src), '--layout', '3x1', '--size', '36x36', '--animation-refine',
                      '--full-rgb', '--durations', '80,80,80', '--lossless-loop', '--out', str(dst))
            r = json.loads((dst / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(r['white_background']['status'], 'removed')
            self.assertTrue((dst / 'preview.gif').is_file())
            self.assertTrue((dst / 'preview.webp').is_file())
            with Image.open(dst / 'spritesheet.png') as out_im:
                arr = np.asarray(out_im.convert('RGBA'))
                self.assertEqual(int(arr[0, 0, 3]), 0)

        # --export-only preserves opaque white by default, removes only when --remove-white-bg is explicit.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'native.jpg'
            out_keep = root / 'keep'
            out_clean = root / 'clean'
            _save_jpeg(Image.fromarray(nat[..., :3]), src, quality=92)
            self.call(str(src), '--export-only', '--out', str(out_keep))
            self.call(str(src), '--export-only', '--remove-white-bg', '--out', str(out_clean))
            with Image.open(out_keep / 'spritesheet.png') as im_k, Image.open(out_clean / 'spritesheet.png') as im_c:
                self.assertEqual(im_k.convert('RGBA').getchannel('A').getextrema(), (255, 255))
                arr_c = np.asarray(im_c.convert('RGBA'))
                self.assertEqual(int(arr_c[0, 0, 3]), 0)
                self.assertEqual(int(arr_c[8, 9, 3]), 255)

    def test_animation_refine_42pct_matte_halo_and_rgb_contamination(self):
        # Reproduce the exact failure modes seen in --animation-refine --full-rgb --alpha area:
        # 1) Background-majority cell with a 1-raw-px 43% matte blend must become transparent
        #    (not resurrected as a pink-gray halo strip by animation_refine.recover).
        # 2) Foreground-majority outline cell with a 1-raw-px 42% matte blend must keep
        #    alpha=255 with dark observed outline RGB (not contaminated gray ~[156,146,157]).
        # 3) A 2-cell-deep light/white reentrancia pocket must be cleared iteratively.
        frame = np.full((128, 128, 3), 255, np.uint8)
        # Main dark-outlined body: native cells x=[8..23], y=[8..25] -> raw [32..96, 32..104]
        frame[32:104, 32:96] = [24, 14, 28]
        frame[36:100, 36:92] = [145, 42, 68]
        # Top dark-red hair band at native row y=8 (raw y=32..36)
        frame[32:36, 36:92] = [72, 4, 28]
        # Case 1 (background-majority cell at native row y=7, raw y=28..32):
        # 3 white rows + 1 row of 43% linear matte blend of hair + white -> must be transparent!
        frame[31, 36:92] = [176, 139, 152]
        # Case 2 (foreground-majority cell at native col x=8, raw x=32..36, y=52..88):
        # 1 white col + 1 col of 42% matte blend + 2 dark outline cols -> must stay opaque DARK!
        frame[52:88, 32] = [255, 254, 255]
        frame[52:88, 33] = [156, 146, 157]
        frame[52:88, 34:36] = [19, 5, 22]
        # Case 3 (2-cell-deep light/white notch on right side at native x=22..23, y=14):
        # outer cell x=23 is light matte, inner cell x=22 is trapped white pocket touching it.
        frame[56:60, 92:96] = [225, 210, 218]
        frame[56:60, 88:92] = [253, 248, 252]
        # Keep legitimate 1x1 white glint in dark pupil, 1px red thread, and 1px dark tip.
        frame[44:56, 44:56] = [15, 15, 18]
        frame[48:52, 48:52] = [255, 255, 255]
        frame[68:72, 96:116] = [192, 26, 40]
        frame[20:32, 60:64] = [24, 14, 28]

        sheet = combine([Image.fromarray(frame).convert('RGBA')] * 2, (2, 1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'anim_halo.jpg'
            dst = root / 'out'
            _save_jpeg(sheet, src, quality=88)
            self.call(str(src), '--layout', '2x1', '--size', '32x32',
                      '--animation-refine', '--full-rgb', '--alpha', 'area', '--out', str(dst))
            rep = json.loads((dst / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(rep['white_background']['status'], 'removed')
            with Image.open(dst / 'spritesheet.png') as out_im:
                f0 = np.asarray(split(out_im.convert('RGBA'), (2, 1))[0])

            # Case 1: background-majority row y=7 above hair (x=9..14 and x=16..22) is transparent.
            hair_halo_cols = [x for x in range(9, 23) if x != 15]
            self.assertTrue(
                np.all(f0[7, hair_halo_cols, 3] == 0),
                f'43% matte row above hair must be transparent, got alpha={f0[7, hair_halo_cols, 3].tolist()} rgb={f0[7, hair_halo_cols, :3].tolist()}',
            )
            # Case 2: foreground-majority outline col x=8 (y=13..21) stays opaque with dark outline RGB.
            self.assertTrue(np.all(f0[13:22, 8, 3] == 255), 'Foreground-majority outline must remain opaque')
            outline_lums = f0[13:22, 8, :3].mean(axis=1)
            self.assertLessEqual(
                float(outline_lums.max()), 75.0,
                f'Outline RGB remained contaminated by 42% gray matte: {f0[13:22, 8, :3].tolist()}',
            )
            # Case 3: both cells of the 2-cell light/white notch cleared to transparent.
            self.assertEqual(int(f0[14, 23, 3]), 0, 'Outer notch halo cell must be transparent')
            self.assertEqual(int(f0[14, 22, 3]), 0, 'Exposed inner white notch cell must be transparent')
            # Preserved details: 1x1 eye glint, 1px red thread, 1px dark tip.
            self.assertEqual(int(f0[12, 12, 3]), 255)
            self.assertGreaterEqual(int(f0[12, 12, :3].mean()), 220)
            self.assertTrue(np.all(f0[17, 24:29, 3] == 255))
            self.assertTrue(np.all(f0[5:8, 15, 3] == 255))
            self.assertIn('frames', rep['white_background'])

    def test_narrow_1cell_enclosed_jpeg_crack_removed_while_glints_survive(self):
        # Narrow 2-raw-px pinched 1x2 enclosed white crack (darkened to ~[240,236,237] by JPEG)
        # and 3x1 crack bordered by dark burgundy hair must be cleared, while a 1x1 white glint
        # in black and a 1x3 warm cream horn highlight survive.
        nat = np.full((36, 36, 4), [255, 255, 255, 255], np.uint8)
        nat[4:32, 5:31] = [28, 20, 34, 255]
        nat[5:31, 6:30] = [145, 42, 68, 255]
        # Narrow 1x2 enclosed crack housing
        nat[14:18, 9:12] = [24, 18, 30, 255]
        # Narrow 3x1 enclosed white crack bordered by burgundy hair on top & dark outline below
        nat[22, 14:21] = [92, 34, 52, 255]
        nat[23, 14:21] = [28, 20, 34, 255]
        nat[24, 14:21] = [28, 20, 34, 255]
        nat[23, 16:19] = [255, 255, 255, 255]
        # 1x1 pure-white catchlight inside solid black pupil
        nat[7:10, 8:11] = [15, 15, 18, 255]
        nat[8, 9] = [255, 255, 255, 255]
        # 1x3 warm cream specular highlight on brown horn patch
        nat[7:13, 21:26] = [145, 92, 65, 255]
        nat[8:11, 23] = [255, 244, 231, 255]

        raw = np.asarray(Image.fromarray(nat[..., :3]).resize((128, 128), Image.Resampling.NEAREST)).copy()
        # Pinch the 1x2 enclosed crack at cell x=10, y=15..16 to 2 raw cols wide (like a real tight sleeve/hip gap)
        # with JPEG-darkened neutral white ~[243,238,240]
        raw[53:61, 36:38] = [243, 238, 240]
        up = Image.fromarray(raw).convert('RGBA')
        sheet = combine([up, up], (2, 1))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'narrow_cracks.jpg'
            dst = root / 'out'
            _save_jpeg(sheet, src, quality=82)
            self.call(str(src), '--layout', '2x1', '--size', '36x36',
                      '--animation-refine', '--full-rgb', '--alpha', 'area', '--out', str(dst))
            with Image.open(dst / 'spritesheet.png') as out_im:
                f0 = np.asarray(split(out_im.convert('RGBA'), (2, 1))[0])

            # Both narrow enclosed white cracks must be transparent!
            self.assertTrue(np.all(f0[15:17, 10, 3] == 0), f'1x2 pinched enclosed crack survived: {f0[15:17, 10].tolist()}')
            self.assertTrue(np.all(f0[23, 16:19, 3] == 0), f'3x1 enclosed crack survived: {f0[23, 16:19].tolist()}')
            # Both legitimate highlights must survive!
            self.assertEqual(int(f0[8, 9, 3]), 255, '1x1 pure-white glint inside black pupil must survive')
            self.assertGreaterEqual(int(f0[8, 9, :3].mean()), 215)
            self.assertTrue(np.all(f0[8:11, 23, 3] == 255), '1x3 warm horn highlight must survive')


if __name__ == '__main__':
    unittest.main()
