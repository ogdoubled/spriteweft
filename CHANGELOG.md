# Changelog

The first public preview candidate was 0.9.0-rc.5. Earlier entries describe internal development; they do not imply prior public releases.

## 0.9.0-rc.6 - PSF Core transparency bug fix

- Correct ordinary manual-size PSF Core: disregard RGB evidence under zero alpha while retaining alpha coverage and selecting visible contributing source colors when necessary. This is an internal fix, not a new flag, tool or desktop control.
- Opaque reconstruction, other estimators, adaptive/deformable/framewise grids and the separate Color Inverse mode retain their previous behavior. Reports identify when the transparency guard was active; no general fidelity guarantee.
- Six synthetic regression tests cover invisible-color invariance, fractional coverage, exact RGBA and opacity behavior, and the real CLI. See [transparency fix](docs/PSF-ALPHA-GUARD.md).

## 0.9.0-rc.5 - experimental PSF color inversion

- New separate opt-in estimator for manual-size, single opaque images. Fits a separable blur model to RAW, predicts the observed pixels, and accepts only bounded corrections with strong evidence. It can estimate unobserved colors; regular PSF Core remains unchanged. No changes to native grid or alpha.
- Inverse color mode is not supported for animations, transparency, uncertain fits, or adaptive/framewise grids. Reports when the model abstains. The controlled stress test restores the marked dither colors without using the reference; 60 independent cases tested, with abstention where uncertain.

## 0.9.0-rc.4 - guided PSF phase candidate

- Guided PSF Core now estimates a conservative sub-cell origin for fixed native dimensions using spatial edge-band phase agreement. Weak, conflicting, half-cell-ambiguous or already-aligned axes abstain. Animation retains one shared phase; existing automatic, framewise and adaptive paths are unchanged.
- Legacy fixed origin is available via `--psf-phase zero`. Report includes applied offset and evidence per axis.
- Four regression tests cover shifted thin/dither detail, exact inputs, noise, conflicting animation phases, half-cell ambiguity and the real CLI. 84 controlled cases evaluate RGB and alpha; nine example RAWs already aligned remain unchanged. This does not claim exact color recovery under all degradation levels.

## 0.9.0-rc.3 - tonal structure candidate

- Conservative Deblend: distinguish real tonal strips and complex junctions from locally planar two-color blurs. A higher-evidence contour veto uses source continuity, tonal projection and two-dimensional neighborhood structure; no positions or artwork-specific exceptions.
- Preserve smooth, genuinely blurred lights/darks, including noisy stationary cycles; added two synthetic regressions.
- Existing Strong profile remains at the RC2 guard behavior.

## 0.9.0-rc.2 - contour protection candidate

- Deblend: protect locally supported intermediate tones at contour junctions against large uncertain snaps to distant light or dark endpoints. The same guard is applied after temporal consensus.
- Report: per-frame midtone_protected counts vetoed edits, not proven artistic defects.
- Added a three-tone junction regression, including mirrored and looping cases. Alpha, grid and existing color invariant retained.

## 0.9.0-rc.1 — release candidate

Based on the previously validated 0.8.7-framewise experimental workflow and the private 0.8.3 repository snapshot. The original stable branch is preserved.

- Opt-in Deblend (conservative/strong) for mixed internal edge colors; alpha and native size are preserved.
- Opt-in PSF Core and other previously experimental cell reconstruction estimators.
- Independent grid and phase recovery per animation frame, with diagnostics and confidence reports.
- Motion-compensated RGB stabilization; compare against the approved master and preserve intentional shading.
- English/Brazilian Portuguese desktop UI, presets, and JSON report schema.
- Existing Mothlyn and Bastion demonstrations retained with artwork notices.

Experimental flags remain opt-in. The independent 0.8.8 linear-unmix experiment and separate MP4/GIF prototype are not part of this RC. Existing source files are not overwritten by conversions. Retain original inputs and verify the native output.

Run python -B -m unittest discover and python -m pip check after installation. See the linked guides in README.md.
