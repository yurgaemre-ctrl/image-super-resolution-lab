# Research inventory and publication readiness

**The repository supports a Substack article framed as a single-image case study. It needs a reproducibility and permissions pass before public GitHub release.** The strongest result is that classical SwinIR achieved **27.029247 dB PSNR and 0.867391 SSIM** on an exact 4× synthetic bicubic task. The internally trained CNN beat Lanczos by **0.621740 dB** on the same task. A separate experiment found that bootstrap reconstruction variability helped predict where that ensemble made larger errors, with calibration that varied meaningfully across regions of the photograph.

This record describes the pre-Phase-12 repository at `cbc0d0c`. The read-only audit covered the tracked source and Git history, ignored local artifacts, numerical tables, and all 25 figure and publication PNGs. It checked the source, pretrained weights, and full-image neural output hashes against the recorded values. It recomputed controlled MSE, PSNR, and downsampling consistency from saved images, checked bootstrap arrays against the replicate PNGs, and checked held-out coverage against the saved predictions. It used recorded SSIM and runtime values. No files were changed, no models were retrained, and no commits or pushes were made during the audit.

## 1. Repository and Git inventory

| Location | What exists |
|---|---|
| `scripts/` | 15 Python scripts. 00–02 cover CUDA, source profiling, and spatial exploration. 03–07 cover interpolation, pretrained inference, controlled evaluation, and internal learning. 08–11 cover bootstrap, error analysis, calibration, input diagnostics, and robustness. 20–21 generate publication panels. |
| `metrics/` | 34 tracked files, including source and model fingerprints, run summaries, reconstruction scores, training logs, block draws, fold results, calibration tables, and regional and spatial sensitivity analyses. |
| `figures/` | 19 tracked scientific PNGs spanning spatial exploration, bootstrap results, error prediction, calibration, and robustness. |
| `article/visuals/` | Six tracked publication PNGs. One full-image comparison and five crops. No article draft was tracked. |
| `docs/`, `configs/`, root | Research journal, methodology, mathematical framework, three requirements files, and pinned upstream revisions for Real-ESRGAN, SwinIR, and ZSSR. |
| Local ignored artifacts | Source JPEG, preliminary degraded image, full and controlled reconstruction PNGs, ten bootstrap PNGs, ensemble PNG, bootstrap error and spread arrays, two calibration prediction arrays, two pretrained weights, two internal-learning checkpoints, ten bootstrap checkpoints, and `.venv/`. |
| Local empty directories | `benchmarks/`, `tests/`, `ground_truth/`, and `repositories/`. |

There were **83 tracked files and 24 commits** across available local refs, dated December 5–7, 2026. `main` was clean at `cbc0d0c`, matching the local `origin/main` ref. There were no local tags. The history traces environment setup and an initial Windows dependency failure, successful spatial analysis, classical and pretrained reconstruction, internal learning, bootstrap, calibration, robustness, and publication panels. The last journal update covers internal learning, so the bootstrap and calibration phases were documented primarily by code, tables, figures, and commits. Remote visibility and remote branch state were outside the local audit. [Research journal](../docs/research_journal.md) · [Model revisions](../configs/model_revisions.txt)

## 2. Completed reconstruction experiments

The source is a **960 × 1191 RGB JPEG** with **1,143,360 pixels**, sourced from Instagram according to the project documentation. The full-image runs produced **3840 × 4764** outputs with **18,293,760 pixels**. The photograph’s original high-resolution capture is unavailable.

For the controlled task, the pipeline removes the bottom three rows of the source to create a **960 × 1188** reference, then applies Pillow bicubic downsampling to **240 × 297**. Both relationships were confirmed pixel for pixel. The table evaluates reconstructions against that observed JPEG crop. Downsampling consistency MSE compares each reconstruction after bicubic projection to the synthetic low-resolution input. The earlier interpolation-only run used a different vertical scale in its controlled task and should appear separately if included. [Exact 4× script](../scripts/05_controlled_evaluation.py) · [Preliminary interpolation results](../metrics/classical_interpolation.csv)

| Method | RGB MSE | PSNR, dB | RGB SSIM | Consistency MSE |
|---|---:|---:|---:|---:|
| Nearest | 219.163882 | 24.723114 | 0.815295 | 5.011752 |
| Bilinear | 191.722648 | 25.304069 | 0.815347 | 14.991849 |
| Bicubic | 178.440182 | 25.615877 | 0.827440 | 6.795515 |
| Lanczos | 173.092631 | 25.748018 | 0.831522 | 4.604382 |
| Real-ESRGAN x4plus | 234.624834 | 24.427064 | 0.804437 | 36.937098 |
| Classical SwinIR x4 | 128.871138 | 27.029247 | 0.867391 | 0.263707 |
| ZSSR-inspired CNN | 150.004615 | 26.369757 | 0.846408 | 5.409437 |
| Bootstrap CNN ensemble | 156.747107 | 26.178808 | 0.841961 | 2.404106 |

[Classical and Real-ESRGAN metrics](../metrics/controlled_exact4x.csv) · [SwinIR metrics](../metrics/swinir_controlled_exact4x.csv) · [Internal-learning metrics](../metrics/zssr_controlled_exact4x.csv) · [Bootstrap summary](../metrics/bootstrap_summary.json)

- **SwinIR led all four metrics** under this degradation. Its PSNR exceeded Lanczos by **1.281229 dB**, with approximately **25.55% lower MSE**. Its classical bicubic training objective makes the evaluation a close fit for that checkpoint.
- **Internal learning improved reference fidelity over Lanczos.** The single CNN reduced MSE by about **13.34%** and increased SSIM by **0.014885**, while increasing consistency MSE from **4.604382** to **5.409437**. The implementation trains a residual CNN over a bicubic base using patches and derived low-resolution pairs from the input itself. It uses no external pretrained weights and is ZSSR-inspired.
- **The bootstrap ensemble outperformed nine of ten replicates by PSNR.** Its **26.178808 dB** exceeded the **replicate mean of 25.911924 dB**. Replicate 6 reached **26.216859 dB** and the standalone internal CNN reached **26.369757 dB**. The ensemble’s strongest relative result was downsampling consistency.
- **Real-ESRGAN scored lowest on all four controlled metrics.** The panels support a qualitative discussion of contour, texture, and smoothing differences. The repository contains no formal perceptual scores or blinded ratings, so a measured perception–distortion trade-off would overstate the evidence.

Full-image runs on the **RTX 3080**, with **PyTorch 2.9.1+cu128** and **CUDA 12.8**, recorded **6.219558 s** for Real-ESRGAN and **32.370711 s** for SwinIR, with peak allocated GPU memory of **1.235479** and **1.069638 GiB**, respectively. The internal CNN recorded **28.443772 s training** and **1.523070 s inference** for the full image, and **27.813936 s training** and **0.104975 s inference** for the controlled input. These are single-run measurements with different timing scopes and tiling paths. [Real-ESRGAN run](../metrics/realesrgan_inference.json) · [SwinIR run](../metrics/swinir_inference.json) · [Internal-learning configuration](../metrics/zssr_configuration.json)

## 3. Spatial statistics and bootstrap

**Exploratory spatial analysis.** Horizontal and vertical grayscale correlations were **0.988094 / 0.976195** at lag 1 and **0.916254 / 0.713704** at lag 64. Grayscale marginal entropy was **7.752791 bits**. Sobel gradient magnitude had mean **5.301563**, median **1.036549**, and 95th percentile **26.620050**. Mean local variance in a 16 × 16 window was **487.534515**. The maps and lag curves show directional structure and heterogeneous texture in this scene. Broad scene composition and edge rows can influence the global statistics. Marginal entropy gives no estimate of how much missing detail can be recovered. [Spatial autocorrelation](../metrics/spatial_autocorrelation.csv) · [Structural statistics](../metrics/structural_statistics.csv) · [RGB statistics](../metrics/rgb_statistics.csv)

**Bootstrap design.** Ten models each drew **63 overlapping 64 × 64 blocks** with replacement from a pool of 63 blocks on the controlled low-resolution image, using nominal stride 32. The draws contained **37–44 unique blocks** per replicate. Resampling seeds were **1001–1010**. Initialization and training randomness were reset to seed **42** for each replicate. Each model ran for **3,000 steps** with batch size 16, Adam, and L1 loss. The ten-run experiment recorded **254.931186 s**. The repository retains all **630 block draws**, **30,000 loss entries**, individual reconstructions, and checkpoints. [Bootstrap script](../scripts/08_spatial_bootstrap.py) · [Block draws](../metrics/bootstrap_sampled_blocks.csv) · [Replicate metrics](../metrics/bootstrap_replicates.csv)

**Spread and error.** Replicate PSNR was **25.911924 ± 0.196842 dB** and SSIM **0.837320 ± 0.006706**, using sample standard deviations across ten runs. Pixel variability was the RMS across RGB of the per-channel sample standard deviation. Its mean, median, and 95th percentile were **1.508645**, **0.354860**, and **7.459769** intensity units. **32.3893%** of pixels had zero spread across the ten quantized reconstructions. Four replicates clustered near **25.700 dB** and were each within **0.47 mean absolute intensity units** of the saved Pillow bicubic reconstruction. Their similar outputs merit a residual and training diagnostic before assigning a cause. Spread measures sensitivity to the observed patch-resampling design. Shared errors, alternative degradations, and other model choices remain outside that estimate. [Bootstrap summary](../metrics/bootstrap_summary.json) · [Replicate metrics](../metrics/bootstrap_replicates.csv)

**Within-image spatial validation.** Spread correlated with the ensemble’s per-pixel RGB RMSE at Pearson **0.622185** and Spearman **0.734407** across the full controlled image. After excluding 32 reference pixels per edge, those values were **0.629064** and **0.746407**. In five held-out horizontal bands with a 32-pixel training buffer, interior pooled R² rose from **0.314123** for gradient and local variance to **0.380281** with spread added. Across the entire controlled image, it rose from **0.323553** to **0.362462**. The plotted “deciles” were **seven realized bins** because duplicate quantile cut points were dropped. In the interior, mean error rose from **0.659729** in the first bin, which contains 404,206 pixels, to **22.974912** in the highest bin. [Spatial correlations](../metrics/spatial_correlations.csv) · [Border sensitivity](../metrics/border_sensitivity.csv) · [Variability bins](../metrics/variability_deciles.csv)

## 4. Uncertainty calibration and robustness

The calibration target is the **per-pixel RGB RMSE of the rounded bootstrap ensemble against the controlled reference**. The 90% and 95% thresholds are **one-sided upper quantiles of that scalar error**. Phase 10 used **1,007,104 interior pixels**, five folds of seeded **128-pixel spatial blocks**, and a **32-pixel Euclidean exclusion buffer**. The calibrators were fitted using the training portions of each fold. The reconstruction and its spread were computed using the full observed low-resolution image, so held-out performance measures calibration within this image. [Calibration script](../scripts/10_uncertainty_calibration.py)

| Error model | Pooled RMSE | Pooled R² | 90% coverage | 95% coverage | Mean q95 | q95 pinball loss |
|---|---:|---:|---:|---:|---:|---:|
| M0 unconditional | 11.100136 | −0.019648 | 88.9624% | 94.1369% | 25.114131 | 2.085000 |
| M1 bootstrap spread | 8.314243 | 0.427943 | 90.3023% | 95.6398% | 14.833160 | 0.766794 |
| M2 spread + spatial features | 8.272280 | 0.433703 | 90.7547% | 95.3326% | 14.661735 | 0.750150 |
| M3 spatial features | 8.630349 | 0.383617 | 90.6383% | 95.1420% | 15.425412 | 0.859006 |
| M4 nonlinear combined | 8.188474 | 0.445119 | 89.9040% | 94.8020% | 14.256892 | 0.721039 |

[Robustness results](../metrics/robustness_model_comparison.csv) · [Quantile loss](../metrics/quantile_loss.csv)

- **Spread carried most of the improvement over the unconditional model.** Adding gradient and local variance to spread increased pooled R² by **0.005760**. The nonlinear model had the lowest point and quantile losses at the reference split, with both pooled coverages slightly below nominal.
- **Pooled coverage concealed regional misses.** Across 16 spatial regions, M2 95% coverage ranged from **91.1847% to 98.8721%**, and M4 ranged from **90.4717% to 98.3181%**. Across feasible block-and-buffer configurations, M2 pooled R² ranged from **0.410556 to 0.436292** and 95% coverage from **94.5971% to 95.4554%**. The 32-pixel block with a 64-pixel buffer was skipped under the minimum training-size rule. M4 ran only at the reference configuration. [Regional coverage](../metrics/regional_coverage.csv) · [Spatial sensitivity](../metrics/spatial_sensitivity.csv) · [Robustness script](../scripts/11_robustness_analysis.py)
- **The saved predictions have a precision-dependent coverage check.** Phase 10 scores thresholds before saving them as float32. Comparing the saved thresholds directly with the float64 error array gave **89.1864%** and **89.9029%** q90 coverage for M1 and M2. Using common float32 precision reproduced all four published M1/M2 coverage values. Many pixels sit at quantile ties. Save the evaluation precision or specify a comparison convention and test it before release. The Phase 11 agreement is an internal consistency check on the same data and folds. [Recorded coverage](../metrics/interval_coverage.csv)

## 5. Figures and publication images

All 25 tracked PNGs were inspected in a contact sheet. The **19 scientific figures** cover source statistics (01–04), bootstrap spread, error and performance (05–07), spatial association and training loss (08–10), held-out predictions and exceedance maps (11–14), and ablation, quantile loss, sensitivity and regional coverage (15–19). Figures **05–06** show where spread and error coincide and diverge. Figures **12 and 19** show pooled coverage and regional variation. Figure 13 should be called **predicted 95th-percentile controlled reconstruction error**, with intensity units, border exclusion, and display clipping in the caption. Figure 10 shows a 100-step moving average of training loss. It provides no test of whether ten replicates are sufficient. [Scientific figures](../figures/)

The **six article panels** cover the full image, left balloon, central balloon, upper balloon, rocky landscape, and sky/clouds. All use the same eight source/method tiles across two rows. The full-image overview shrinks each output to fit a common display box. The crops show matched fields of view, with the source pixels enlarged by nearest neighbor and the method outputs cropped at native 4× resolution. They depict upscaling of the available photograph, a different task from the exact-4× benchmark table. At audit time, the generators depended on the repository working directory, local ignored inputs and outputs, and `arial.ttf`. [Publication panels](visuals/) · [Overview generator](../scripts/20_article_visuals.py) · [Crop generator](../scripts/21_article_crop_comparisons.py)

## 6. Publication readiness at the audit baseline

| Priority | Finding and release requirement |
|---|---|
| Public-release blocker — rights and provenance | The source was described as Instagram-derived. The repository had no documented photographer attribution, permission, asset license, or project license. Tracked panels embed the source and derivatives despite the JPEG being ignored. Confirm rights for the photograph and panels and provide a redistributable image if exact asset access remains restricted. |
| Public-release blocker — fresh-clone execution | Inputs, checkpoints and intermediate arrays were ignored. The README described the preliminary Mac environment. The local virtual environment pointed to an unavailable Python 3.12 executable. A tested CUDA setup needs the package index, checkpoint and input acquisition, hashes, ordered commands, outputs, and a small test. |
| Article correction — claim scope | The study establishes the ranking for one previously compressed JPEG and exact synthetic degradation. Full-image appearance, authentic detail, and generalization are distinct questions. |
| Article correction — definitions and labels | Document RGB metrics, ensemble rounding, one-sided quantile coverage, precision, and seven realized bins. Distinguish bootstrap blocks, validation bands and calibration folds. Update the methodology and reconcile the journal’s historical status. |
| Evidence for broader conclusions | Add independent images and degradations, multiple training seeds, more bootstrap replicates and a stability analysis, and a matched fixed-block-pool ensemble. Generalizable calibration requires image-level holdouts and dependence-aware uncertainty. Perception, timing, and tile effects need dedicated tests. |

**Publication decision at audit:** The results can anchor a scoped article about what one photograph can teach a reconstruction model and what patch-resampling spread can predict. Immediate release gates were permission to publish image assets and a verified fresh-clone reproduction path. See the [Phase 12 checklist](publication_checklist.md) for current status.
