# Numerical conventions

These rules are normative for Pecha 1.0 and are repeated in the in-app help
(`Help → Numerical Conventions & Shortcuts`, `F1`).

## Coordinates

- Coordinates address the **stored pixel grid**, not the displayed preview.
- Origin is the top-left pixel. `x` increases to the right; `y` increases down.
- EXIF orientation is metadata only. It is never applied to the stored array.
- ROIs are **half-open** rectangles `[x, x + width) × [y, y + height)`. A 1×1
  ROI at `(0, 0)` contains exactly pixel `(0, 0)`.

## Statistics

- 8-bit and 16-bit integer images use exact integer accumulation. Minimum,
  maximum, count, median and moments are computed without converting samples to
  floating point. Means are reported as rational values rendered in decimal.
- Floating-point images are accumulated in float64.
- The standard deviation is the **population** value, `ddof = 0`.
- NaN and ±Inf are excluded from sums and moments and are counted separately
  (`nan_count`, `inf_count`). They are never silently replaced by zero.
- Luminance uses Rec. 709 coefficients: `0.2126 R + 0.7152 G + 0.0722 B`. It is
  computed at source precision, not from the 8-bit preview.
- CMYK images expose C, M, Y and K channels and do not produce luminance.
- Alpha channels are reported as their own channel; they are not premultiplied.

## Histograms

- Integer images use native bins: 256 for 8-bit, 65,536 for 16-bit.
- Float images use 1,024 bins spanning the finite minimum and maximum.
- Bin `i` covers `[min + i·width, min + (i+1)·width)`. The final bin includes
  the maximum.
- Counts always sum to the number of finite samples in that channel.
- Rebinned display histograms merge adjacent bins; the total is preserved.

## Regions of interest

- ROI measurements slice the **source array**, never the display image.
- Geometry is clipped to the image on creation and validated on edit.
- A changed ROI triggers recomputation of its measurement.
- Every analysis run records the source SHA-256. A run is **stale** when the
  current checksum differs; stale results are labelled and never silently
  reused.

## Rounding and export

- CSV and JSON values are locale-independent. Floats use Python `repr`, which
  round-trips to the same float64 value.
- `NaN`, `Inf` and `-Inf` have explicit spellings.
- Statistics exported without a stored run are recomputed from the source; the
  method id and version identify the algorithm.
- CSV writers quote per RFC 4180 and use CRLF row endings. Text beginning with
  `=`, `+`, `-` or `@` is prefixed with an apostrophe to prevent spreadsheet
  formula injection.
