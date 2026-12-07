# Verified research results

The exact-4× benchmark measures reconstruction of a surrogate reference derived from the archived JPEG. The full-image panels compare upscales of the available JPEG. [Methodology](../docs/methodology.md) · [Limitations](../docs/limitations.md)

## Source and spatial structure

The Instagram-derived RGB JPEG measures **960 × 1191** (1,143,360 pixels), is **234,198 bytes**, and records 144 × 144 DPI, EXIF, and an ICC profile. The actual 4× output is 3840 × 4764 (18,293,760 pixels). [Profile](../metrics/original_profile.json) · [Profile implementation](../scripts/01_profile_original.py) · [Expansion formula](../docs/mathematical_framework.md)

| Source statistic | Value |
|---|---:|
| Grayscale marginal entropy, bits | 7.752791 |
| Sobel gradient mean / median / p95 | 5.301563 / 1.036549 / 26.620050 |
| Mean local variance, 16 × 16 window | 487.534515 |

The RGB means are 118.235838, 137.342777, and 168.195882 in channel order. Correlations are directional grayscale Pearson lag correlations. [RGB table](../metrics/rgb_statistics.csv) · [Structure table](../metrics/structural_statistics.csv) · [Spatial implementation](../scripts/02_exploratory_analysis.py)

| Lag, pixels | Horizontal | Vertical |
|---:|---:|---:|
| 1 | 0.988094 | 0.976195 |
| 2 | 0.975479 | 0.953505 |
| 4 | 0.965680 | 0.933445 |
| 8 | 0.953642 | 0.897187 |
| 16 | 0.941466 | 0.836969 |
| 32 | 0.928712 | 0.785766 |
| 64 | 0.916254 | 0.713704 |

[Autocorrelation table](../metrics/spatial_autocorrelation.csv) · [Spatial implementation](../scripts/02_exploratory_analysis.py)

## Exact seven-method benchmark

The 960 × 1188 reference is the original JPEG decoded and cropped by three rows from the bottom. Pillow bicubic yields the 240 × 297 synthetic input. All four metric columns below were independently checked against the saved image pairs in Phase 12. The historical interpolation-only table used a different vertical scale. [Early table](../metrics/classical_interpolation.csv) · [Early implementation](../scripts/03_classical_interpolation.py)

| Method | RGB MSE | PSNR, dB | RGB SSIM | Consistency MSE | Reconstruction, s |
|---|---:|---:|---:|---:|---:|
| Nearest | 219.163882 | 24.723114 | 0.815295 | 5.011752 | 0.001218 |
| Bilinear | 191.722648 | 25.304069 | 0.815347 | 14.991849 | 0.006175 |
| Bicubic | 178.440182 | 25.615877 | 0.827440 | 6.795515 | 0.008817 |
| Lanczos | 173.092631 | 25.748018 | 0.831522 | 4.604382 | 0.012088 |
| Real-ESRGAN x4plus | 234.624834 | 24.427064 | 0.804437 | 36.937098 | 0.244468 |
| Classical SwinIR x4 | 128.871138 | 27.029247 | 0.867391 | 0.263707 | 1.370784 |
| ZSSR-inspired CNN | 150.004615 | 26.369757 | 0.846408 | 5.409437 | 0.104975 |

[Baseline and Real-ESRGAN table](../metrics/controlled_exact4x.csv) · [Implementation](../scripts/05_controlled_evaluation.py) · [SwinIR table](../metrics/swinir_controlled_exact4x.csv) · [Implementation](../scripts/06_swinir_inference.py) · [Internal CNN table](../metrics/zssr_controlled_exact4x.csv) · [Implementation](../scripts/07_zssr_internal_learning.py)

## Single-run timing

| Task | Training, s | Inference/resize, s | Peak allocated/reserved GPU memory, GiB |
|---|---:|---:|---:|
| Full-image nearest | — | 0.019490 | — |
| Full-image bilinear | — | 0.099706 | — |
| Full-image bicubic | — | 0.145885 | — |
| Full-image Lanczos | — | 0.183509 | — |
| Full-image Real-ESRGAN | — | 6.219558 | 1.235479 / 3.837891 |
| Full-image SwinIR | — | 32.370711 | 1.069638 / 3.265625 |
| Full-image ZSSR-inspired CNN | 28.443772 | 1.523070 | — |
| Controlled ZSSR-inspired CNN | 27.813936 | 0.104975 | — |

CPU figures time the resize. GPU timings reflect individual synchronized reconstruction paths, generally excluding model loading and output serialization. The full-image pretrained runs use tiles, the controlled pretrained runs are untiled, and internal-CNN training times are reported separately. No repeated speed benchmark exists. [CPU metrics](../metrics/classical_interpolation.csv) · [Script](../scripts/03_classical_interpolation.py) · [Real-ESRGAN metrics](../metrics/realesrgan_inference.json) · [Script](../scripts/04_realesrgan_inference.py) · [SwinIR metrics](../metrics/swinir_inference.json) · [Script](../scripts/06_swinir_inference.py) · [Internal model configuration](../metrics/zssr_configuration.json) · [Script](../scripts/07_zssr_internal_learning.py)

## Bootstrap ensemble and spatial error

The controlled bootstrap drew 63 blocks with replacement from 63 overlapping 64 × 64 low-resolution blocks at nominal stride 32. It used ten resamples with seeds 1001–1010, fixed initialization/training seed 42, 3,000 steps per replicate, and 37–44 unique blocks per replicate. Total recorded wall time was 254.931186 s. The logs cover 630 block draws and 30,000 training steps. [Summary](../metrics/bootstrap_summary.json) · [Block draws](../metrics/bootstrap_sampled_blocks.csv) · [Training log](../metrics/bootstrap_training.csv) · [Implementation](../scripts/08_spatial_bootstrap.py)

| Ensemble metric | Value |
|---|---:|
| MSE | 156.747107 |
| PSNR, dB | 26.178808 |
| SSIM | 0.841961 |
| Consistency MSE | 2.404106 |

By PSNR the ensemble beat nine of ten replicates. The best replicate, number 6, reached 26.216859 dB. Replicate PSNR mean and sample SD were 25.911924 and 0.196842 dB. SSIM mean and sample SD were 0.837320 and 0.006706. Mean, median and p95 spread were 1.508645, 0.354860 and 7.459769 intensity levels. A Phase 12 calculation from the saved RGB standard deviations found 32.3893% of pixels had zero spread. [Summary](../metrics/bootstrap_summary.json) · [Replicate table](../metrics/bootstrap_replicates.csv) · [Spread implementation](../scripts/08_spatial_bootstrap.py)

| Predictor | Full Pearson / Spearman | Interior Pearson / Spearman |
|---|---:|---:|
| Bootstrap spread | 0.622185 / 0.734407 | 0.629064 / 0.746407 |
| Gradient | 0.586836 / 0.743937 | 0.603867 / 0.747066 |
| Local variance | 0.366239 / 0.729302 | 0.526185 / 0.750831 |

Pooled band-validation R² for spatial features and combined features was 0.323553 and 0.362462 full-frame, and 0.314123 and 0.380281 on the interior. Interior mean pixel error went from 0.659729 to 22.974912 intensity levels across the first and seventh realized quantile groups. The first group contains 404,206 pixels. [Correlations](../metrics/spatial_correlations.csv) · [Band scores](../metrics/spatial_block_validation.csv) · [Border results](../metrics/border_sensitivity.csv) · [Quantile groups](../metrics/variability_deciles.csv) · [Implementation](../scripts/09_spatial_error_analysis.py)

## Five-model ablation and robustness

Primary results pool 1,007,104 interior pixels across five buffered folds, with block 128 and buffer 32. Coverage is for one-sided upper thresholds of controlled pixel error. Phase 11 uses the same folds as Phase 10 for the reproduction comparison. The archived scores were preserved. [Phase 10 table](../metrics/interval_coverage.csv) · [Calibration implementation](../scripts/10_uncertainty_calibration.py) · [Ablation table](../metrics/robustness_model_comparison.csv) · [Quantile loss](../metrics/quantile_loss.csv) · [Robustness implementation](../scripts/11_robustness_analysis.py)

| Model | RMSE | MAE | R² | Coverage 90 | Coverage 95 | Mean q90 | Mean q95 | Pinball 90 | Pinball 95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0_unconditional | 11.100136 | 6.269801 | -0.019648 | 0.889624 | 0.941369 | 14.053412 | 25.114131 | 2.823658 | 2.085000 |
| M1_bootstrap | 8.314243 | 3.621991 | 0.427943 | 0.903023 | 0.956398 | 11.239649 | 14.833160 | 1.166046 | 0.766794 |
| M2_combined | 8.272280 | 3.584095 | 0.433703 | 0.907547 | 0.953326 | 11.186019 | 14.661735 | 1.144742 | 0.750150 |
| M3_spatial | 8.630349 | 3.813083 | 0.383617 | 0.906383 | 0.951420 | 11.462073 | 15.425412 | 1.279360 | 0.859006 |
| M4_nonlinear | 8.188474 | 3.526468 | 0.445119 | 0.899040 | 0.948020 | 11.042326 | 14.256892 | 1.103915 | 0.721039 |

### Coverage across 16 regions

| Model | q90 range | q95 range |
|---|---:|---:|
| M0_unconditional | 67.3287%–100.0000% | 78.7377%–100.0000% |
| M1_bootstrap | 82.6258%–97.9980% | 91.9231%–99.6198% |
| M2_combined | 84.7515%–97.3415% | 91.1847%–98.8721% |
| M3_spatial | 82.7703%–97.5589% | 90.0454%–99.1696% |
| M4_nonlinear | 84.0833%–95.2360% | 90.4717%–98.3181% |

[Regional results](../metrics/regional_coverage.csv) · [4 × 4 grid implementation](../scripts/11_robustness_analysis.py)

### Block and buffer sensitivity

Each cell gives pooled R² / q95 coverage (%). M4 was fitted only at 128/32. The 32/64 setting was infeasible under the minimum training-size rule.

| Block / buffer, reference pixels | M0 | M1 | M2 | M3 |
|---|---:|---:|---:|---:|
| 32 / 16 | -0.008797 / 94.7355 | 0.430713 / 95.5372 | 0.436292 / 95.4554 | 0.389667 / 95.3617 |
| 32 / 32 | -0.026860 / 93.4493 | 0.425516 / 95.3649 | 0.430687 / 95.4136 | 0.385263 / 95.3480 |
| 64 / 16 | -0.008894 / 94.8644 | 0.426853 / 95.4999 | 0.432690 / 95.3588 | 0.385341 / 95.1765 |
| 64 / 32 | -0.012776 / 94.6929 | 0.424168 / 95.2432 | 0.429838 / 95.1771 | 0.383876 / 95.1440 |
| 64 / 64 | -0.037362 / 92.5964 | 0.404532 / 94.3197 | 0.410556 / 94.5971 | 0.366354 / 94.5968 |
| 128 / 16 | -0.014559 / 94.4700 | 0.429607 / 95.7168 | 0.435428 / 95.4489 | 0.385953 / 95.2246 |
| 128 / 32 | -0.019648 / 94.1369 | 0.427943 / 95.6398 | 0.433703 / 95.3326 | 0.383617 / 95.1420 |
| 128 / 64 | -0.037054 / 93.3939 | 0.424070 / 95.0183 | 0.429261 / 95.0762 | 0.377449 / 94.9324 |

[Full sensitivity results, including q90, pinball loss, and fold scores](../metrics/spatial_sensitivity.csv) · [Implementation](../scripts/11_robustness_analysis.py)

## Interpretation limits

The study has one photo and one synthetic degradation, no high-resolution capture, no formal perceptual comparison, no cross-image calibration, ten overlapping-block replicates, no matched fixed-pool ensemble, and no independent-seed or ensemble-size stability experiment. Reported runtimes are single runs. The reconstruction used the entire low-resolution input, and held-out evaluation concerns the calibration labels. Small metric differences and nominal coverage do not establish generalization. [Full limitations](../docs/limitations.md) · [Metric definitions and precision](../docs/methodology.md)
