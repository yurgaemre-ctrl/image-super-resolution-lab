# Figure inventory and captions

## Photographic comparisons

Use the [Phase 12 panels](visuals/phase12/) for publication. The [historical panels](visuals/) are retained. Left to right, top then bottom, the order is source JPEG, nearest, bilinear, bicubic, Lanczos, Real-ESRGAN, SwinIR, and ZSSR-inspired CNN. Each panel portrays the full-image upscaling task. The source is the available Instagram JPEG. The historical controlled benchmark instead starts from an extra synthetic degradation. All eight overview image placements and all 40 crop placements were verified against the input pixels and planned resampling.

| Panel | Source-pixel box `(left, top, right, bottom)` | Caption |
|---|---|---|
| [01 Overview](visuals/phase12/01_full_image_comparison.png) | Full frame | Cappadocia source and seven 4× outputs at a common display size. The source is 960 × 1191 and every output is 3840 × 4764. Previews use Lanczos display resampling. |
| [02 Left balloon](visuals/phase12/02_left_balloon.png) | (15, 550, 115, 675) | Left balloon detail. Compare the rim, vertical seams, and silhouette against the sky. |
| [03 Central balloon](visuals/phase12/03_central_balloon.png) | (410, 475, 510, 600) | Central balloon detail. Compare the envelope outline, lettering area, and thin structures beneath the balloon. |
| [04 Upper balloon](visuals/phase12/04_upper_balloon.png) | (680, 310, 780, 435) | Upper balloon detail. Compare the small silhouette, color transitions, and surrounding blue sky. |
| [05 Rocky landscape](visuals/phase12/05_rocky_landscape.png) | (550, 725, 700, 850) | Rocky landscape detail. Compare the edges and apparent fine-scale texture along the slopes. |
| [06 Sky and clouds](visuals/phase12/06_sky_clouds.png) | (60, 110, 210, 235) | Sky and clouds detail. Compare tonal transitions and fine structure in a low-texture region. |

Append to each crop caption: “Matched fields of view. Source pixels enlarged 4× by nearest neighbor for display. Reconstruction crops shown at native 4× sampling. Photograph by the author.” Coordinate bounds are half-open. For the results, the box coordinates are multiplied by four.

## Scientific figures

Error and spread maps use 8-bit RGB intensity units. Controlled pixel error is RGB RMSE of the rounded ensemble mean relative to the synthetic experiment's reference crop. Display caps affect colors only. The 32-pixel exclusions in calibration figures refer to reference pixels.

| Figure | Caption and plotting details |
|---|---|
| [01](../figures/01_rgb_histograms.png) | Source RGB histograms across all 1,143,360 pixels. |
| [02](../figures/02_spatial_autocorrelation.png) | Directional grayscale Pearson correlation over 1–64 source-pixel lags. |
| [03](../figures/03_gradient_map.png) | Source grayscale Sobel magnitude. Color scale saturates at the 99th percentile. |
| [04](../figures/04_local_variance.png) | Source grayscale local variance in a 16 × 16 window, in squared intensity units. The display caps at the 99th percentile. |
| [05](../figures/05_bootstrap_variability.png) | Controlled bootstrap spread across ten reconstructions, with RGB sample standard deviations aggregated by RMS. Full reference area, display capped at the 99th percentile. |
| [06](../figures/06_bootstrap_error.png) | Observed controlled ensemble pixel error. Full reference area, display capped at the 99th percentile. |
| [07](../figures/07_bootstrap_performance.png) | PSNR by bootstrap replicate, with ensemble and baseline reference lines. The ensemble beats nine replicates and trails replicate 6. |
| [08](../figures/08_variability_error_relationship.png) | Spread versus ensemble pixel error in a seeded sample of 100,000 interior pixels, with logarithmic count shading. |
| [09 revised](../figures/phase12/09_variability_quantile_groups.png) | Mean pixel error across seven realized variability quantile groups. Duplicate quantile cut points were dropped. Full-frame and 32-pixel-shaved interior results are shown. |
| [10](../figures/10_bootstrap_convergence.png) | Per-replicate training L1 loss, a 100-step moving average on the normalized training scale. This is a training-step diagnostic. Ensemble-size convergence was unevaluated. |
| [11](../figures/11_observed_predicted_error.png) | Predicted mean error versus observed error for M2, on a seeded 100,000-pixel sample from the spatially held-out interior. Shading shows log counts. |
| [12](../figures/12_quantile_calibration.png) | Empirical coverage for one-sided q90 and q95 thresholds, pooled over five buffered folds in the 32-pixel-shaved interior. |
| [13 revised](../figures/phase12/13_predicted_upper_error_quantile.png) | M2 predicted 95th percentile of controlled reconstruction error, in 8-bit intensity units. The 32-pixel border is masked. The archived display scale runs from 0 to the interior q95-map 99th percentile (70.339653 intensity units). |
| [14](../figures/14_spatial_coverage_failures.png) | Interior locations where observed ensemble error exceeds M2's predicted q95. Values are binary and the 32-pixel border is masked. |
| [15](../figures/15_model_comparison.png) | Pooled held-out R² for five error-prediction models at the reference split. |
| [16](../figures/16_quantile_loss.png) | Pooled q90 and q95 pinball losses in intensity units. Lower values indicate better quantile scores for this benchmark. |
| [17](../figures/17_coverage_sharpness.png) | Mean upper q95 threshold versus empirical held-out coverage. |
| [18](../figures/18_spatial_sensitivity.png) | Combined model pooled R² as reference-grid block size and exclusion buffer vary. Block 32 / buffer 64 was infeasible under the minimum training-size rule. |
| [19](../figures/19_regional_calibration.png) | M2 q95 coverage across a 4 × 4 grid using interior held-out pixels. The color scale spans 85–100% and cell labels show coverage. |

[Publication figure generator](../scripts/22_publication_figures.py) · [Methodology and precision](../docs/methodology.md)
