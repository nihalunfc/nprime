# Changelog

## Unreleased
- Study P8, Pillai's conjecture with data: `nprime pillai` (pre-registered tests, census, counting law, gap growth, occupancy with hold-outs), paper draft in `docs/paper/pillai/`.

## 1.0.0 (7 December 2026): Prime Atlas
- New scenes: `twins` (twin primes on the Ulam spiral) and `gaussian` (Gaussian primes).
- New animations: `sacks-grow` and `ulam-grow`; `explicit` now holds each step for one second.
- `nprime list` shows every scene, animation, preset, theme and overlay.
- `nprime pack` renders the release pack: stills, wallpapers, GIFs and MP4s.
- Wallpaper presets accept any `WxH`; Ulam, twin and Gaussian scenes fill the whole frame; the Sacks spiral fits portrait screens.
- Releases are published by `.github/workflows/release.yml` with the render pack attached.

## 0.1.0 (6 December 2026)
- First public version: sieve, prime store, formula harness, layouts, renderer, export with watermark, phase 1 atlas.
