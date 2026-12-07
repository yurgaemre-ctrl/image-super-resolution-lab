# Phase 15 reproduction verification

## Scope

An isolated repository copy was built from tracked and non-ignored candidate files in a temporary directory. Historical metrics, outputs and images in the primary workspace were preserved. The test host used Windows, CPython **3.12.14**, NVIDIA RTX 3080 with driver **610.88**, PyTorch **2.9.1+cu128** and CUDA runtime **12.8**. This distinguishes the verification host from the archived CPython 3.12.10 environment.

| Check | Result |
|---|---|
| Fresh Windows dependency install | Passed. In a new CPython 3.12.14 venv, installed the pinned CUDA wheels from the official PyTorch index followed by the complete Windows requirements file. Pip used cached wheels where available and fetched index content successfully. `pip check` found no broken requirements. |
| Official checkpoint acquisition | Both GitHub release downloads succeeded in temporary storage. SHA-256 matched the archive for Real-ESRGAN and SwinIR. The test copies are outside the release tree. |
| Source requirements | The authorized archived JPEG matched profile SHA-256 and generated the exact 960 × 1188 reference and 240 × 297 degraded input. The metadata-scrubbed JPEG is a pixel-identical display candidate with a different file hash. |
| CPU unit tests | Three synthetic tests passed with no local outputs. The optional archival test skipped as expected. With archived error and prediction arrays provided, all four passed in both the archived package set and the newly installed venv. |
| CUDA and script 00 | The RTX 3080 was visible, and PyTorch successfully performed the synchronized 2048 × 2048 CUDA matrix operation in the isolated copy using both the archived package set and the newly installed venv. |
| Scripts 01–03 | Source profiling, spatial tables, and preliminary CPU interpolation executed in order. The resulting scientific numeric fields matched the archives within the tolerance below. |
| Script 05 | The exact-4× CPU baselines and controlled Real-ESRGAN inference ran successfully in the isolated copy using the archived package set. All four fidelity metrics for all five rows matched exactly. The runtime was treated separately. |
| Archived seven-method benchmark | Recomputed RGB MSE, PSNR, SSIM, and bicubic consistency MSE from all seven archived prediction PNGs. All 28 values matched exactly. This checks saved scores and images. |
| Scripts 20–22 | Regenerated six comparison panels and three scientific figures in the isolated copy using local inputs, archived neural reconstructions and the existing calibration prediction. All expected PNG paths were written and decoded. These scripts need image assets and an Arial font for the photographic panels. |
| Scope left open | Full-image neural inference, SwinIR controlled execution, neural training, bootstrap fitting, and refitting the calibration and robustness models were outside this smoke run. Script order beyond the exercised phases was checked against file dependencies and the execution guide. |

## Numerical checks used

- Source and checkpoints require exact file SHA-256 agreement. Verified SHA-256 values appear in the [artifact manifest](../docs/artifact_manifest.md).
- CPU profile/table comparisons used absolute error up to `1e-9 × max(1, |reference|)` for scientific fields. Timing and encoded output byte sizes were excluded from these scientific comparisons.
- Saved exact-4× metrics and rerun CPU metrics used absolute tolerance `1e-10`. For the controlled Real-ESRGAN smoke check, the provisional acceptance thresholds were 0.05 dB PSNR, 0.001 SSIM, and 2% relative error on each MSE. The observed deviations were all zero.
- Coverage regression uses the documented shared-float32 convention for archived thresholds. Fresh calibration predictions use float64. No cross-machine neural-training or calibration tolerances have been validated.
- Expected figure paths and input relationships are in the [execution guide](../docs/reproducibility.md). Figure regeneration tests checked file presence and decoding. The editorial package uses the reviewed historical publication PNGs and preserves their bytes.

A successful smoke run establishes the selected commands and artifacts on the test host. A full independent reproduction requires access to the exact JPEG, the complete ordered run, and approval for model retraining.
