# Day 2 v2 ratio outliers

## Scope

This analysis uses the 293 training-site samples and v2 mask features. It does not use Lu Xi River Ecological Region labels, masks, depth, or predictions. No model was trained and no earlier mask or result was changed.

For each sample,

`r = DBH / (mask width * median depth)`.

Within each site, `r` is too small if it is less than `0.5 * median(r)`, and too large if it is greater than `2 * median(r)`. A “too small” r has product too large relative to DBH. A “too large” r has product too small relative to DBH.

## Per-site ratios and outliers

| Site | N | Median r | Q1 | Q3 | IQR | Too small count | Too large count | Total outliers |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bechtel Park | 15 | 0.3380 | 0.3307 | 0.3656 | 0.0349 | 0 | 0 | 0 |
| Chulalongkorn Centenary Park | 16 | 0.3519 | 0.3397 | 0.3602 | 0.0205 | 0 | 0 | 0 |
| Lumphini Park | 83 | 0.3233 | 0.2926 | 0.3553 | 0.0626 | 1 | 0 | 1 |
| Qingcheng Mountain | 179 | 0.3246 | 0.2991 | 0.3668 | 0.0677 | 7 | 6 | 13 |

Across the 293 training samples, 8 samples have r too small and 6 have r too large.

## Outlier lists

### r too small: product too large for DBH

| Index | Site | True DBH (cm) | Mask width (px) | Median depth | Product | r | Occlusion | Low-confidence fraction | Earlier mask flag |
|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 127 | Lumphini Park | 71.8 | 318.0 | 1.6050 | 510.3900 | 0.1407 | 0 | 0.0 | No |
| 308 | Qingcheng Mountain | 9.5 | 330.0 | 2.1910 | 723.0300 | 0.0131 | 3 | 0.0 | Yes |
| 313 | Qingcheng Mountain | 29.9 | 270.0 | 1.2490 | 337.2300 | 0.0887 | 3 | 0.0 | No |
| 345 | Qingcheng Mountain | 1.9 | 9.0 | 2.1240 | 19.1160 | 0.0994 | 0 | 0.0 | No |
| 356 | Qingcheng Mountain | 20.1 | 237.0 | 2.6320 | 623.7840 | 0.0322 | 0 | 0.0 | No |
| 379 | Qingcheng Mountain | 16.9 | 261.0 | 3.4020 | 887.9220 | 0.0190 | 0 | 0.0 | No |
| 387 | Qingcheng Mountain | 17.3 | 138.0 | 3.1800 | 438.8400 | 0.0394 | 0 | 0.0 | No |
| 388 | Qingcheng Mountain | 13.1 | 168.0 | 0.7020 | 117.9360 | 0.1111 | 0 | 0.0 | No |

### r too large: product too small for DBH

| Index | Site | True DBH (cm) | Mask width (px) | Median depth | Product | r | Occlusion | Low-confidence fraction | Earlier mask flag |
|---:|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| 269 | Qingcheng Mountain | 29.4 | 9.0 | 1.2450 | 11.2050 | 2.6238 | 3 | 0.0 | No |
| 281 | Qingcheng Mountain | 85.8 | 24.0 | 1.2090 | 29.0160 | 2.9570 | 0 | 0.0 | No |
| 359 | Qingcheng Mountain | 34.1 | 3.0 | 0.8415 | 2.5245 | 13.5076 | 0 | 0.0 | No |
| 365 | Qingcheng Mountain | 89.1 | 6.0 | 2.0290 | 12.1740 | 7.3189 | 1 | 0.0 | No |
| 396 | Qingcheng Mountain | 25.9 | 24.0 | 1.1670 | 28.0080 | 0.9247 | 2 | 0.0 | No |
| 409 | Qingcheng Mountain | 28.0 | 33.0 | 0.9520 | 31.4160 | 0.8913 | 0 | 0.0 | No |

The listed low-confidence fraction is 0.0 for every outlier. Thus these 14 outliers are not marked by the separate low-confidence-depth rule.

## Outliers not caught by the earlier mask flag

| Site | Total outliers | Not caught by mask flag |
|---|---:|---:|
| Bechtel Park | 0 | 0 |
| Chulalongkorn Centenary Park | 0 | 0 |
| Lumphini Park | 1 | 1 |
| Qingcheng Mountain | 13 | 12 |
| Total | 14 | 13 |

Of the 14 outliers, 13 were not marked by the earlier mask flag. Only sample 308 was already flagged.

## Pooled and per-site robust ratios

The pooled median of r over all 293 training samples is **0.32874**.

| Site | Median r | Difference from pooled median | Relative difference |
|---|---:|---:|---:|
| Bechtel Park | 0.3380 | 0.00926 | 2.82% |
| Chulalongkorn Centenary Park | 0.3519 | 0.02318 | 7.05% |
| Lumphini Park | 0.3233 | -0.00547 | -1.66% |
| Qingcheng Mountain | 0.3246 | -0.00418 | -1.27% |

The two Qingcheng and Lumphini medians are close to the pooled median. Chulalongkorn is the most different: 7.05% above the pooled median. Bechtel is 2.82% above. This is a numeric comparison only.

## Contact sheets

- r too small: [r_too_small_01.png](figures/day2_outliers/r_too_small_01.png)
- r too large: [r_too_large_01.png](figures/day2_outliers/r_too_large_01.png)

## What the sheets show

The r-too-small sheet shows the mask on sample 308 covering a very large portion of the image, and samples 379 and 387 also contain wide masks relative to their DBH. Other r-too-small examples have narrower masks and are not visually uniform.

The r-too-large sheet shows several very narrow masks, including samples 269, 359, 365, 396 and 409. Samples 281 and 365 have low mask widths combined with relatively high DBH values.

These observations describe the generated sheets. They do not establish whether the masks omit the full trunk, whether the depth values are wrong, or whether annotation or camera effects explain an outlier.
