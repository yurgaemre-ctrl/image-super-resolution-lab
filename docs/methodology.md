# Experimental methodology

## Reconstruction protocols

The full-image task treats the available 960 × 1191 JPEG as the observed low-resolution input and generates 3840 × 4764 output pixels. Full-image comparisons are descriptive. For exact 4× validation, crop to 960 × 1188 from the top-left, degrade with Pillow bicubic to 240 × 297, and compare each reconstruction with the crop. The early interpolation-only experiment used the original 1191-row reference and a floor-divided low-resolution height, so its scores belong to a separate protocol. [Preliminary protocol](../scripts/03_classical_interpolation.py) · [Exact protocol](../scripts/05_controlled_evaluation.py)

Four Pillow baselines use nearest, bilinear, bicubic and Lanczos. The pretrained models are Real-ESRGAN x4plus and classical DIV2K SwinIR-M x4, using Spandrel. Full-image inference uses 256-pixel input tiles and 32 pixels of context. Controlled pretrained inference is untiled. The internal model is a **ZSSR-inspired CNN**, a local residual CNN over a bicubic base, distinct from the original published ZSSR implementation. Separate models use the full input and the synthetically degraded input. For each, augmented 64 × 64 patches supply targets, PyTorch antialiased bicubic downsampling supplies the inputs, and Adam/L1 training runs 3,000 steps at batch size 16, initial learning rate 0.001, halving at steps 1,500 and 2,500. Reconstruction uses 128-pixel tiles and 16 pixels of context. [Internal implementation](../scripts/07_zssr_internal_learning.py) · [Original ZSSR implementation](https://github.com/assafshocher/ZSSR)

## Error definitions and units

Reference MSE is the mean squared difference across all pixels and RGB channels in 8-bit intensity units squared. PSNR is `10 log10(255² / MSE)` in dB. SSIM is the scikit-image RGB calculation with `channel_axis=2`, `data_range=255`, and other arguments at defaults. Downsampling consistency MSE compares the Pillow bicubic projection of the reconstruction with the degraded input. The exact benchmark does not apply a border shave. The calibration response at a pixel is the square root of the mean of the three squared RGB residuals, using the rounded and clipped 8-bit bootstrap ensemble mean. It has units of 8-bit intensity levels. Error-model RMSE in the calibration tables is a second aggregation, across the residuals of predicted versus observed pixel error.

## Three spatial designs

1. **Bootstrap training blocks** are overlapping 64 × 64 patches on the 240 × 297 degraded input, with nominal stride 32 and edge-aligned terminal blocks. Each replicate draws 63 blocks with replacement, then samples minibatches from its resampled pool. Initialization and training seed are fixed at 42. Sampling seeds are 1001–1010. Pixel spread is the RMS across the RGB sample standard deviations of ten reconstructed images, using `ddof=1`. The training-loss trace uses a 100-step moving average. It gives no evidence of convergence as ensemble size grows. [Bootstrap](../scripts/08_spatial_bootstrap.py) · [Training trace](../scripts/09_spatial_error_analysis.py)
2. **Spatial validation bands** are five contiguous horizontal bands on the reference grid with a 32-pixel training exclusion on either side of the test band. The error regressions are evaluated both across the reference and in an interior with 32 pixels removed from every edge. [Band validation](../scripts/09_spatial_error_analysis.py)
3. **Calibration folds** assign reference-grid blocks to five folds after seeded permutation. The primary design uses 128-pixel blocks and excludes training pixels within 32 pixels Euclidean distance of the test mask. It evaluates only the 32-pixel-shaved interior. Gradient and 4 × 4 local variance are computed from the degraded grayscale image and bilinearly aligned to the reference. Calibration held out error labels by spatial fold, while the image reconstruction and its spread came from the complete observed low-resolution image. [Calibration](../scripts/10_uncertainty_calibration.py) · [Sensitivity](../scripts/11_robustness_analysis.py)

## Quantile convention

Coverage is the fraction of held-out pixels satisfying `observed_error <= predicted_upper_quantile`, including ties. Upper q90 and q95 are conditional thresholds for a scalar pixel error. They are neither RGB intervals nor simultaneous bounds over an image. Phase 10 models bin their training-fold scores by empirical quantiles, collapsing duplicate edges. Phase 11 adds unconditional and spatial-only models and histogram gradient boosting. For the nonlinear model, negative predictions are clipped to zero and q95 is raised to q90 wherever the quantiles cross.

**Phase 12 precision convention.** Compute errors and quantiles and compare them in float64, and persist new prediction arrays as float64. The published CSVs already use the pre-serialization values. Archived prediction arrays were cast to float32 and must be compared with errors cast to float32 when verifying historical coverage. The common-float32 verification exactly reproduced the four pooled coverage fractions below, while mixed precision lost some ties. This verification does not imply that all float32 evaluations are equivalent to float64 ones. No metric revision was needed.

| Model | Quantile | Recorded float64 fit | Archived array vs float64 errors | Shared float32 archival check |
|---|---|---:|---:|---:|
| M1 | q90 | 90.3023% | 89.1864% | 90.3023% |
| M1 | q95 | 95.6398% | 95.6081% | 95.6398% |
| M2 | q90 | 90.7547% | 89.9029% | 90.7547% |
| M2 | q95 | 95.3326% | 95.0404% | 95.3326% |

Display clipping changes map colors only. [Precision implementation](../scripts/calibration_metrics.py) · [Historical coverage](../metrics/interval_coverage.csv) · [Display details](../article/figure_inventory.md)
