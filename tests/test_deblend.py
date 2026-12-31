import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter
from weft.internal_deblend import snap_edges, deblend_frames
from spriteweft import main


def edge():
    y, x = np.mgrid[:96, :96]
    a = np.empty((96, 96, 4), np.uint8)
    a[:, :, :3] = np.where((x > y)[..., None], [230, 210, 160], [25, 70, 110])
    a[:, :, 3] = 255
    return Image.fromarray(a)


def _blur_linear(im, sigma=0.65):
    a = np.array(im.convert('RGBA'))
    x = a[:, :, :3].astype(np.float32) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    out = gaussian_filter(lin, sigma=(sigma, sigma, 0.0), mode='nearest')
    srgb = np.where(out <= 0.0031308, out * 12.92, 1.055 * np.maximum(out, 0.0) ** (1.0 / 2.4) - 0.055)
    a[:, :, :3] = np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(a)


class DeblendTests(unittest.TestCase):
    def test_clean_and_gradient_unchanged(self):
        ramp = np.full((96, 96, 4), 255, np.uint8)
        ramp[:, :, :3] = np.arange(96, dtype=np.uint8)[None, :, None] + 80
        for source in (edge(), Image.fromarray(ramp)):
            for profile in ('conservative', 'strong'):
                out, _, _ = snap_edges(source, profile)
                np.testing.assert_array_equal(out, source)

    def test_blurred_edge_restored(self):
        clean = edge()
        blurred = clean.filter(ImageFilter.GaussianBlur(.65))
        ref = np.asarray(clean).astype(int)
        before = np.abs(ref - np.asarray(blurred).astype(int)).mean()
        for profile in ('conservative', 'strong'):
            im, stats = deblend_frames([blurred], profile)
            self.assertGreater(stats['changed'], 0)
            self.assertLess(np.abs(ref - np.asarray(im[0]).astype(int)).mean(), before)
            self.assertTrue(stats['alpha_unchanged'])

    def test_alpha_and_observed_colors(self):
        a = np.array(edge().filter(ImageFilter.GaussianBlur(.65)))
        a[:8, :, 3] = 0
        a[10:18, :, 3] = 127
        src = Image.fromarray(a)
        outputs, stats = deblend_frames([src, src], 'strong')
        result = np.asarray(outputs[0])
        np.testing.assert_array_equal(result[:, :, 3], a[:, :, 3])
        np.testing.assert_array_equal(result[a[:, :, 3] != 255], a[a[:, :, 3] != 255])
        original_colors = set(map(tuple, a[a[:, :, 3] == 255, :3]))
        self.assertTrue(set(map(tuple, result[result[:, :, 3] == 255, :3])).issubset(original_colors))
        self.assertEqual(stats['changed'], 2 * stats['frames'][0]['changed_pixels'])
        np.testing.assert_array_equal(outputs[0], outputs[1])

    def test_cli_export_default_and_optional(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            source = p / 'source.png'
            im = edge().filter(ImageFilter.GaussianBlur(.65))
            im.save(source)
            original = source.read_bytes()
            with contextlib.redirect_stdout(io.StringIO()):
                main([str(source), '--export-only', '--out', str(p / 'off')])
                main([str(source), '--export-only', '--deblend', 'strong', '--study', '--out', str(p / 'on')])
            expected = deblend_frames([im], 'strong')[0][0]
            with Image.open(p / 'off' / 'spritesheet.png') as off_im:
                np.testing.assert_array_equal(off_im.convert('RGBA'), im)
            with Image.open(p / 'on' / 'spritesheet-native.png') as on_nat:
                np.testing.assert_array_equal(on_nat.convert('RGBA'), expected)
            with Image.open(p / 'on' / 'spritesheet.png') as on_up:
                self.assertEqual(on_up.size, (768, 768))
            off = json.loads((p / 'off' / 'report.json').read_text(encoding='utf-8'))
            on = json.loads((p / 'on' / 'report.json').read_text(encoding='utf-8'))
            self.assertNotIn('deblend', off)
            self.assertEqual(on['deblend']['profile'], 'strong')
            self.assertGreater(on['deblend']['changed'], 0)
            self.assertEqual(source.read_bytes(), original)

    def test_conflict_and_diagnostic_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            src = p / 'source.png'
            edge().save(src)
            for flags in (['--diagnose'], ['--export-only', '--pixel-aa', 'strong']):
                with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main([str(src), *flags, '--deblend', 'strong', '--out', str(p / 'bad')])
                self.assertFalse((p / 'bad').exists())

    # --- Regression tests for v0.8.4 Deblend improvements ---

    def test_diagonal_mirror_symmetry(self):
        """Both / and \\ blurred diagonals must recover symmetrically."""
        y, x = np.mgrid[:64, :64]
        base = np.full((64, 64, 4), 255, np.uint8)
        base[:, :, :3] = np.where((x > 2 * y - 32)[..., None], [232, 206, 154], [34, 58, 92])
        mirrored = np.fliplr(base)
        b1 = Image.fromarray(base).filter(ImageFilter.GaussianBlur(0.65))
        b2 = Image.fromarray(mirrored).filter(ImageFilter.GaussianBlur(0.65))
        for profile in ('conservative', 'strong'):
            o1, m1, _ = snap_edges(b1, profile)
            o2, m2, _ = snap_edges(b2, profile)
            self.assertGreater(int(m1.sum()), 40)
            np.testing.assert_array_equal(np.asarray(o1), np.fliplr(np.asarray(o2)))

    def test_low_contrast_similar_materials_restored(self):
        """Perceptually distinct similar-color edges (L_inf < 34) must recover cleanly."""
        y, x = np.mgrid[:64, :64]
        # Terracotta vs darker tile: L_inf=26, OKLab dE≈7.56 -> both Conservative and Strong
        terra = np.full((64, 64, 4), 255, np.uint8)
        terra[:, :, :3] = np.where((x * 1.1 > y * 0.9 + 8)[..., None], [184, 92, 58], [158, 70, 42])
        deg_t = Image.fromarray(terra).filter(ImageFilter.GaussianBlur(0.6))
        ref_t = terra[:, :, :3].astype(float)
        before_t = np.abs(ref_t - np.asarray(deg_t)[:, :, :3].astype(float)).mean()
        for profile in ('conservative', 'strong'):
            out, mask, _ = snap_edges(deg_t, profile)
            after = np.abs(ref_t - np.asarray(out)[:, :, :3].astype(float)).mean()
            self.assertGreater(int(mask.sum()), 20)
            self.assertLess(after, before_t * 0.55)
        # Subtle slate blue vs warm grey: L_inf=29, OKLab dE≈5.69 -> Strong only (protects subtle shading in Conservative)
        slate = np.full((64, 64, 4), 255, np.uint8)
        slate[:, :, :3] = np.where((x * 1.1 > y * 0.9 + 8)[..., None], [109, 130, 153], [138, 137, 134])
        deg_s = Image.fromarray(slate).filter(ImageFilter.GaussianBlur(0.6))
        ref_s = slate[:, :, :3].astype(float)
        before_s = np.abs(ref_s - np.asarray(deg_s)[:, :, :3].astype(float)).mean()
        out_s, mask_s, _ = snap_edges(deg_s, 'strong')
        self.assertGreater(int(mask_s.sum()), 20)
        self.assertLess(np.abs(ref_s - np.asarray(out_s)[:, :, :3].astype(float)).mean(), before_s * 0.55)

    def test_linear_rgb_blended_edge_restored(self):
        """High-contrast cyan/orange edges blended in linear light must recover."""
        y, x = np.mgrid[:64, :64]
        a = np.full((64, 64, 4), 255, np.uint8)
        a[:, :, :3] = np.where((x * 0.8 + y * 0.6 > 44)[..., None], [32, 168, 224], [232, 118, 36])
        deg = _blur_linear(Image.fromarray(a), 0.65)
        ref = a[:, :, :3].astype(float)
        before = np.abs(ref - np.asarray(deg)[:, :, :3].astype(float)).mean()
        for profile in ('conservative', 'strong'):
            out, mask, _ = snap_edges(deg, profile)
            after = np.abs(ref - np.asarray(out)[:, :, :3].astype(float)).mean()
            self.assertGreater(int(mask.sum()), 40)
            self.assertLess(after, before * 0.45)

    def test_curved_arch_and_thin_outline_preserved(self):
        """Curved edges recover without destroying thin dark outlines or clean interiors."""
        y, x = np.mgrid[:80, :80]
        a = np.full((80, 80, 4), 255, np.uint8)
        a[:, :, :3] = [240, 210, 186]
        d = x - 0.6 * y - 16
        a[d > 0, :3] = [242, 238, 228]
        a[np.abs(d) < 0.72, :3] = [62, 40, 32]
        deg = Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.6))
        ref = a[:, :, :3].astype(float)
        before = np.abs(ref - np.asarray(deg)[:, :, :3].astype(float)).mean()
        for profile in ('conservative', 'strong'):
            out, _, _ = snap_edges(deg, profile)
            after = np.abs(ref - np.asarray(out)[:, :, :3].astype(float)).mean()
            self.assertLess(after, before)

    def test_steep_gradient_dither_and_fine_details_preserved(self):
        """Steep smooth ramps, checkerboards, Bayer dithers, stripes, sparks & uniform bevels stay intact."""
        y, x = np.mgrid[:64, :64]
        # Steep intentional gradient (~6 RGB/px across 64px span, would break old strong mode)
        grad = np.full((64, 64, 4), 255, np.uint8)
        t = np.clip((x - 16) / 28.0, 0.0, 1.0)
        grad[:, :, 0] = np.rint(30 + 190 * t).astype(np.uint8)
        grad[:, :, 1] = np.rint(35 + 185 * t).astype(np.uint8)
        grad[:, :, 2] = np.rint(45 + 170 * t).astype(np.uint8)
        # Checkerboard dither
        chk = np.full((64, 64, 4), 255, np.uint8)
        chk[:, :, :3] = np.where((((x + y) % 2) == 0)[..., None], [42, 66, 98], [152, 188, 208])
        # 1px vertical alternating stripes
        stripes = np.full((64, 64, 4), 255, np.uint8)
        stripes[:, :, :3] = np.where(((x % 2) == 0)[..., None], [168, 128, 86], [112, 78, 48])
        # Bayer 4x4 ordered dither ramp
        bayer4 = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16.0
        bimg = np.full((64, 64, 4), 255, np.uint8)
        bimg[:, :, :3] = np.where(((x / 63.0) > bayer4[y % 4, x % 4])[..., None], [232, 214, 174], [42, 66, 98])
        for arr in (grad, chk, stripes, bimg):
            src = Image.fromarray(arr)
            for profile in ('conservative', 'strong'):
                out, _, _ = snap_edges(src, profile)
                np.testing.assert_array_equal(out, src)

        # Conservative must preserve 1px uniform horizontal bevel & isolated 1px sparks
        det = np.full((48, 48, 4), 255, np.uint8)
        det[:24, :, :3] = [36, 48, 68]
        det[24:, :, :3] = [198, 212, 226]
        det[23, :, :3] = [117, 130, 147]
        det[10, 10, :3] = [255, 240, 180]
        det[14, 30, :3] = [255, 240, 180]
        det_im = Image.fromarray(det)
        out_c, _, _ = snap_edges(det_im, 'conservative')
        np.testing.assert_array_equal(out_c, det_im)

    def test_real_midtone_junction_does_not_grow_dark_teeth(self):
        """An intentional narrow third tone carries through a widening junction."""
        y, x = np.mgrid[:40, :40]
        d = x - 0.3 * y - 8
        mid = (d > 0) & (d < 1.4 + np.maximum(0, (y - 20) * .16))
        src = np.full((40, 40, 4), 255, dtype=np.uint8)
        src[..., :3] = np.where((d >= 0)[..., None], [201, 215, 228], [49, 69, 80])
        src[mid, :3] = [109, 133, 143]
        # These are supported original tones, not blends. The RC1 assigned
        # distant bright or dark endpoints, creating a staggered row of teeth.
        probes = [(3, 10), (6, 11), (9, 12), (10, 12), (13, 13)]
        for src_case in (src, np.fliplr(src).copy()):
            result, report = deblend_frames([Image.fromarray(src_case)], 'conservative')
            result = np.asarray(result[0])
            mirrored = src_case is not src
            for yy, xx in probes:
                px = 39 - xx if mirrored else xx
                np.testing.assert_array_equal(result[yy, px], src_case[yy, px])
            self.assertGreaterEqual(report['frames'][0]['midtone_protected'], len(probes))
            np.testing.assert_array_equal(result[..., 3], src_case[..., 3])
        # This guard is not merely bypassed by a subsequent temporal pass.
        frames, _ = deblend_frames([Image.fromarray(src)] * 3, 'conservative', loop=True, motion_comp=True)
        for frame in frames:
            for yy, xx in probes:
                np.testing.assert_array_equal(np.asarray(frame)[yy, xx], src[yy, xx])

    def test_supported_tonal_strip_at_multitone_junction(self):
        """A real tonal stripe is not an antialiased edge just because it lies between light/dark."""
        y, x = np.mgrid[:36, :44]
        a = np.full((36, 44, 4), 255, np.uint8)
        a[..., :3] = [38, 52, 65]
        a[y < 16, :3] = [115, 139, 152]
        a[(y < 16) & (x < 20), :3] = [195, 210, 221]
        a[(y < 14) & (x > 30), :3] = [150, 165, 176]
        a[y == 16, :3] = [52, 68, 81]
        a[(y == 16) & (x < 12), :3] = [110, 130, 140]
        a[(y == 16) & (x > 34), :3] = [65, 83, 98]
        a[(y == 17) & (x < 20), :3] = [82, 105, 118]
        outputs, stats = deblend_frames([Image.fromarray(a)], 'conservative')
        out = np.asarray(outputs[0])
        for yy, xx in [(15,20),(15,21),(16,20),(16,21)]:
            np.testing.assert_array_equal(out[yy, xx], a[yy, xx])
        self.assertGreater(stats['frames'][0]['midtone_protected'], 0)

    def test_true_tonal_blur_still_recovers_and_does_not_flicker(self):
        y, x = np.mgrid[:60, :60]
        for slope in (0, 0.5, 1, 1.5, 2):
            a = np.full((60, 60, 4), 255, np.uint8)
            a[..., :3] = np.where((x > slope*y+10)[...,None], [200,215,228], [40,62,74])
            blur = Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.65))
            before = np.abs(a.astype(float) - np.asarray(blur)).mean()
            out, _ = deblend_frames([blur], 'conservative')
            self.assertLess(np.abs(a.astype(float) - np.asarray(out[0])).mean(), before * 0.30)
        # A noisy, stationary, achromatic straight edge is a genuine two-color blur,
        # not a locally supported intermediate strip. No new temporal threshold popping.
        a = np.full((60, 60, 4), 255, np.uint8)
        a[..., :3] = np.where((x > 10)[...,None], [200,215,228], [40,62,74])
        base = np.array(Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.7)))
        rng = np.random.default_rng(7)
        frames = []
        for i in range(6):
            f = base.copy()
            f[..., :3] = np.clip(base[..., :3].astype(int) + rng.integers(-3,4,size=base[..., :3].shape), 0, 255)
            frames.append(Image.fromarray(f))
        out, _ = deblend_frames(frames, 'conservative')
        v = np.array([np.asarray(i).astype(int)[...,:3] for i in out])
        self.assertEqual(np.count_nonzero(np.max(abs(np.diff(v,axis=0)),axis=-1)>=20), 0)

    def test_alpha_zero_garbage_rgb_never_bleeds(self):
        """Transparent pixels with extreme RGB next to opaque edges never leak color."""
        a = np.array(edge().filter(ImageFilter.GaussianBlur(0.65)))
        a[:20, :, 3] = 0
        a[:20, :, :3] = [255, 0, 255]
        a[20:24, :, 3] = 128
        src = Image.fromarray(a)
        for profile in ('conservative', 'strong'):
            out, _, _ = snap_edges(src, profile)
            res = np.asarray(out)
            np.testing.assert_array_equal(res[:, :, 3], a[:, :, 3])
            np.testing.assert_array_equal(res[a[:, :, 3] != 255], a[a[:, :, 3] != 255])
            self.assertFalse(np.any(np.all(res[a[:, :, 3] == 255, :3] == [255, 0, 255], axis=-1)))

    def test_temporal_stability_and_glint_preservation(self):
        """Stationary noisy edges must not flicker; 1-frame glints must remain intact."""
        rng = np.random.default_rng(7)
        base = np.array(edge().filter(ImageFilter.GaussianBlur(0.7)))
        frames = []
        glint = (12, 72)
        for idx in range(6):
            f = base.copy()
            noise = rng.integers(-3, 4, size=f[:, :, :3].shape)
            f[:, :, :3] = np.clip(f[:, :, :3].astype(int) + noise, 0, 255).astype(np.uint8)
            if idx == 2:
                f[glint[0], glint[1], :3] = [255, 255, 240]
            frames.append(Image.fromarray(f))
        out, stats = deblend_frames(frames, 'conservative')
        arrs = [np.asarray(im)[:, :, :3].astype(int) for im in out]
        # Exclude the intentional 1-frame glint coordinate when checking stationary flicker
        mask = np.ones((96, 96), dtype=bool)
        mask[glint[0], glint[1]] = False
        flips = sum(int((mask & (np.max(np.abs(arrs[i] - arrs[i - 1]), axis=-1) >= 20)).sum()) for i in range(1, len(arrs)))
        self.assertEqual(flips, 0)
        self.assertEqual(tuple(arrs[2][glint[0], glint[1]]), (255, 255, 240))
        self.assertTrue(stats['alpha_unchanged'])

    def test_tiny_image_and_invalid_profile(self):
        tiny = Image.new('RGBA', (6, 6), (120, 80, 40, 255))
        out, mask, _ = snap_edges(tiny, 'conservative')
        np.testing.assert_array_equal(out, tiny)
        self.assertFalse(mask.any())
        with self.assertRaises(ValueError):
            snap_edges(tiny, 'ultra')
