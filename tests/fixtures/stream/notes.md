# Fixtures for `tests/stream.rs`

Streams written by a black-box encoder from one 96 × 60 synthetic
picture (`fx.ppm`, not committed), to cover scan layouts the crate's
own encoder does not write: sequential frames split into several scans,
and progressive frames with successive approximation. The `*.scans`
files are the scan scripts used (component list: `Ss-Se, Ah, Al`).

```sh
ffmpeg -f lavfi -i "testsrc2=size=97x61:rate=1,noise=alls=12:allf=t" -frames:v 1 fx.ppm
cjpeg -quality 85 -sample 2x2 fx.ppm                          > pic_420.jpg
cjpeg -quality 85 -sample 2x2 -scans e.scans fx.ppm           > pic_420_y_then_cbcr.jpg
cjpeg -quality 85 -sample 2x2 -scans d.scans fx.ppm           > pic_420_three_scans.jpg
cjpeg -quality 85 -sample 2x2 -arithmetic fx.ppm              > pic_420_arith.jpg
cjpeg -quality 85 -sample 2x2 -arithmetic -scans e.scans fx.ppm > pic_420_arith_y_then_cbcr.jpg
cjpeg -quality 85 -sample 2x2 -scans a.scans fx.ppm           > pic_420_prog_a.jpg
cjpeg -quality 85 -sample 2x1 -scans c.scans -restart 3B fx.ppm > pic_422_prog_c_rst.jpg
cjpeg -quality 85 -sample 1x1 -scans b.scans fx.ppm           > pic_444_prog_b.jpg
cjpeg -quality 85 -sample 4x1 -scans a.scans -restart 2 fx.ppm > pic_411_prog_a_rst.jpg
cjpeg -quality 85 -sample 1x2 -scans c.scans fx.ppm           > pic_440_prog_c.jpg
cjpeg -grayscale -quality 80 -scans g.scans -restart 2 fx.ppm > pic_grey_prog_g_rst.jpg
```

The five `pic_420*` sequential files hold the same quantised
coefficients, so they decode to the same samples whatever the scan
layout or entropy coder.

The `grey_*` files are one 49 × 33 grey picture (`g.ppm`, a crop of a
synthetic test pattern) whose single component declares different
sampling factors; they too hold the same coefficients.

```sh
cjpeg -grayscale -quality 85 g.ppm                          > grey_1x1.jpg
cjpeg -grayscale -sample 2x2 -quality 85 g.ppm              > grey_2x2.jpg
cjpeg -grayscale -sample 2x2 -quality 85 -restart 2 g.ppm   > grey_2x2_rst.jpg
cjpeg -grayscale -sample 4x1 -quality 85 g.ppm              > grey_4x1.jpg
cjpeg -grayscale -sample 1x2 -quality 85 -progressive g.ppm > grey_1x2_prog.jpg
cjpeg -grayscale -sample 3x3 -quality 85 -arithmetic g.ppm  > grey_3x3_arith.jpg
```
