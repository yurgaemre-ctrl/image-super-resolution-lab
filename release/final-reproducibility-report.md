# Phase 16 final reproducibility validation

## Environment and input

The rerun uses an isolated Windows repository copy, CPython 3.12.14, NVIDIA RTX 3080, driver 610.88, CUDA runtime 12.8, and the fresh install of the pinned CUDA dependencies verified in [Phase 15](reproducibility-verification.md). The two model files came from their official release downloads and passed SHA-256 verification. The data input is the committed metadata-scrubbed JPEG (SHA-256 `4ae07cb14c7fe9321e571306dde8b236b220c95aff1747f53a5c1881564bc2b2`). The private original was absent from the rerun copy. Its decoded pixels and ICC profile match the public file.

Historical output files in the primary workspace were preserved. Scripts now use a common SHA-256-verified source resolver, preferring the private archive where present and otherwise using the public file. The first clean attempt exposed an additional legacy byte-hash assertion in each pretrained inference script. Those checks now use the common resolver. The model hashes remain checked separately. The restart resumed at script 04 after source profiling, spatial statistics, and CPU interpolation had passed.

## Comparison criteria

Comparison criteria are diagnostic thresholds for this rerun. They are neither confidence intervals nor portability guarantees. Timings and GPU memory usage are reported as run observations. Source profile fields (filename, file length, byte hash, and EXIF availability) and PNG serialized length or hash are examined separately from numeric accuracy.

| Scope | Comparison criterion |
|---|---|
| CPU/statistical baselines and controlled pretrained metrics | Absolute error ≤ `1e-9 × max(1, abs(reference))`. Check controlled references and decoded output pixels separately. |
| Exact experiment structure | Equal row structure, fold and draw assignments, design settings, and block coordinates. |
| Trained model and ensemble fidelity | PSNR within 0.05 dB, SSIM within 0.001, MSE and consistency MSE within 2% of the archived magnitude (absolute floor 0.02). |
| Training trace diagnostic | Absolute per-step L1 loss difference ≤ 0.001. This compares trace stability instead of treating minibatches as independent replicates. |
| Error prediction and calibration | Absolute R² and correlation difference ≤ 0.01. Absolute coverage difference ≤ 0.005 (0.5 percentage points). Other numeric fields within 2% of the archived magnitude with absolute floor 0.02. Inspect counts and quantile assignment changes separately. |

## Results

All sixteen numbered experimental and publication scripts completed, `pip check` passed, and all four regression tests passed. This demonstrates end-to-end execution on the test host from the public input. **The retrained and downstream results did not all reproduce within tolerance.** The manuscript continues to cite the archive.

### Reconstruction and bootstrap

| Quantity | Archive | Full rerun | Assessment |
|---|---:|---:|---|
| Real-ESRGAN controlled PSNR, dB | 24.427064 | 24.427064 | Exact across all four fidelity metrics |
| SwinIR controlled PSNR, dB | 27.029247 | 27.029247 | Exact across all four fidelity metrics |
| ZSSR-inspired CNN controlled PSNR, dB | 26.369757 | 26.345544 | Within tolerance |
| ZSSR-inspired CNN controlled SSIM | 0.846408 | 0.845922 | Within tolerance |
| ZSSR-inspired CNN controlled consistency MSE | 5.409437 | 4.777001 | Outside tolerance |
| Bootstrap ensemble PSNR, dB | 26.178808 | 26.253073 | Outside tolerance |
| Bootstrap ensemble SSIM | 0.841961 | 0.846449 | Outside tolerance |
| Bootstrap ensemble consistency MSE | 2.404106 | 2.082510 | Outside tolerance |
| Spread–error Pearson correlation | 0.622185 | 0.637887 | Outside tolerance |

The four exact-4× CPU methods, the early interpolation table and the exploratory spatial statistics matched exactly. The cropped reference, degraded input and controlled pretrained images were pixel-identical. Both full-image pretrained PNG file hashes matched. Source metadata differed as expected. Full-image runtimes were 6.228 s for Real-ESRGAN and 32.561 s for SwinIR. The bootstrap run took 257.564 s versus 254.931 s archived.

All 630 bootstrap block draws matched. Eight of ten replicate PSNRs exceeded the 0.05 dB difference limit. The full-image CNN training trace differed by at most 0.0000004331 in L1 loss. The controlled CNN traces first differed at step 8 and differed by up to 0.001651. The rerun's controlled CNN averaged 1.583 absolute intensity levels of decoded RGB change against the archived prediction.

### Error prediction and robustness

| Model | Archived / rerun R² | Archived / rerun q90 coverage | Archived / rerun q95 coverage |
|---|---:|---:|---:|
| M0 unconditional | −0.019648 / −0.019800 | 88.9624% / 88.8981% | 94.1369% / 94.1222% |
| M1 bootstrap | 0.427943 / 0.443640 | 90.3023% / 90.1687% | 95.6398% / 95.0523% |
| M2 combined | 0.433703 / 0.444884 | 90.7547% / 90.7814% | 95.3326% / 95.3345% |
| M3 spatial | 0.383617 / 0.382381 | 90.6383% / 90.6465% | 95.1420% / 95.1121% |
| M4 nonlinear | 0.445119 / 0.454441 | 89.9040% / 89.9687% | 94.8020% / 94.7944% |

The combined model's pooled coverages remained within tolerance, while its R² shifted by 0.011181. Bootstrap-only pooled q95 fell by 0.5875 percentage points, outside tolerance. Phase 11 reproduced the Phase 10 pooled results within the rerun. Several archived regional and sensitivity-grid scores were outside tolerance. The analysis yielded 16 realized variability rows across the full and interior datasets, versus 14 in the archive. Training quantile calibration yielded 174 rows versus 168. These data-dependent bins were compared structurally because row-wise alignment changes when duplicate boundaries are dropped.

The fresh prediction arrays are float64 by the Phase 12 precision decision. Archived arrays are float32. Their finite/missing masks matched. Mean absolute change across eligible prediction entries was 2.073544 intensity units for M1 and 1.435131 for M2. Across the controlled image, the ensemble error map and per-channel standard deviation array had mean absolute changes of 0.588619 and 0.452382 intensity units.

### Discrepancy investigation

The matching reference, degradation, pretrained images and block draws rule out changes in the decoded input, deterministic preprocessing, checkpoint downloads and sampled block indices. The second standalone CNN fit on the same public pixels, RTX 3080, fresh environment and seeds gave **26.362793 dB**, **0.846362 SSIM** and **5.464679 consistency MSE**. This differs from the first rerun and confirms training variation under the recorded procedure. The exact CUDA kernel or execution detail responsible was not isolated. Enforcing deterministic algorithms would be a separate methodological change. [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)

As a control, scripts 09?11 were rerun with the archived bootstrap error and spread arrays in the same fresh environment. Spatial correlations, buffered-band validation, interval coverage, the five-model comparison, regional coverage, and block/buffer sensitivity all matched the archived tables at absolute and relative tolerance 1e-8. This isolates the downstream drift to changes in the upstream ensemble outputs rather than a failure to reproduce the archived calibration from the same inputs.

The rerun produced eight realized variability groups per analysis region, compared with seven in the archived figure. The figure scripts now use a title without a fixed group count. The pipeline regenerated the publication panels in isolation. The nine reviewed figures linked by the manuscript and the packaged copies remain the historical assets, byte for byte. The author approved publication with the documented training deviations and unchanged comparison tolerances. The archived results remain the values used in the manuscript.
