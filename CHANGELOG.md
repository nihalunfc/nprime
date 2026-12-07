# Changelog

## Unreleased
- `nprime kaprekar`: phase 7 study of Kaprekar's routine (every base and digit length, reduced difference-vector engine), self numbers and Kaprekar numbers; 11 pre-registered checks. Paper draft in docs/paper/kaprekar/.

## 1.0.0 (7 December 2026): Prime Atlas
- New scenes: `twins` (twin primes on the Ulam spiral) and `gaussian` (Gaussian primes).
- New animations: `sacks-grow` and `ulam-grow`; `explicit` now holds each step for one second.
- `nprime list` shows every scene, animation, preset, theme and overlay.
- `nprime pack` renders the release pack: stills, wallpapers, GIFs and MP4s.
- Wallpaper presets accept any `WxH`; Ulam, twin and Gaussian scenes fill the whole frame; the Sacks spiral fits portrait screens.
- Releases are published by `.github/workflows/release.yml` with the render pack attached.

## 0.1.0 (6 December 2026)
- First public version: sieve, prime store, formula harness, layouts, renderer, export with watermark, phase 1 atlas.
