# Reproducing the case study

## Verification status

See the [Phase 15 verification report](../release/reproducibility-verification.md) for the isolated Windows checks, checkpoint downloads, numerical tolerances, and scope of the smoke run.

Phase 12 tested the CPU smoke suite with the local archive, recomputed image metrics from saved PNGs, and regenerated publication graphics from existing artifacts. It did not install a clean CUDA environment or rerun training or inference. The archived virtual environment launcher points at an unavailable executable. Its configuration records Windows CPython **3.12.10**. Phase 12 CPU checks used CPython **3.12.14** and the archived Windows package directory.

The experimental records show RTX 3080, CUDA 12.8, PyTorch **2.9.1+cu128**, torchvision **0.24.1+cu128**, and Spandrel **0.4.2**. Use the complete [Windows package pins](../requirements-windows-cuda.txt), which include NumPy **2.5.4**, Pillow **13.0.0**, SciPy **1.18.1**, pandas **3.1.2**, Matplotlib **3.11.2**, scikit-image **0.26.0**, and scikit-learn **1.9.1**. The Windows build number, NVIDIA driver version, CPU, and exact host timing conditions were not captured. The generic and macOS requirements are historical and do not include the complete later calibration/inference stack.

## Fresh environment recipe

Use a separate disposable checkout for a full reproduction. The historical experiment scripts write fixed filenames under `metrics/`, `figures/`, `models/`, and `outputs/`. Run the following from the disposable checkout root after installing Windows CPython 3.12 and a compatible NVIDIA driver. Phase 15 installed these pins in a fresh CPython 3.12.14 venv and passed pip check, CUDA validation, and the regression tests on the test host.

```powershell
py -3.12 -m venv .venv
$researchPython = ".\.venv\Scripts\python.exe"
& $researchPython -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128" "torchvision==0.24.1+cu128"
& $researchPython -m pip install -r requirements-windows-cuda.txt
& $researchPython -m pip check
& $researchPython -B -m unittest discover -s tests -v
```

[PyTorch CUDA installation matrix](https://pytorch.org/get-started/previous-versions/)

## Inputs

The scripts use the bundled [metadata-scrubbed JPEG](../article/visuals/cappadocia_public.jpg) when the private archived JPEG is absent. The source loader verifies the SHA-256 of either input. The public image preserves all decoded RGB pixels and the ICC profile. Source hash, filename, byte count, and EXIF availability differ by design. See the [source verification](../release/privacy-review.md).

Download only the trusted release checkpoints and verify against the [manifest](artifact_manifest.md) before loading. Save [RealESRGAN_x4plus.pth](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth) as `models/RealESRGAN_x4plus.pth`. Save [001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth](https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth) as `models/SwinIR_classical_x4.pth`. The filenames and release locations were checked against upstream listings. Phase 12 did not download the weights again.

```powershell
Get-FileHash article/visuals/cappadocia_public.jpg, models/RealESRGAN_x4plus.pth, models/SwinIR_classical_x4.pth -Algorithm SHA256
```

[Upstream revision records](../configs/model_revisions.txt) document source revisions separately from checkpoint release tags. The current neural inference uses Spandrel. The original ZSSR repository is a methodological reference and is unnecessary at runtime. The publication comparison generators require Arial resolvable as `arial.ttf`. No font is bundled.

## Ordered full-run commands

Run when the required assets are in place. Stop if any command fails. Run from the disposable checkout root.

| Order | Run with `& $researchPython -B scripts/<filename>` | Expected outputs |
|---:|---|---|
| 1 | `00_validate_cuda.py`, `01_profile_original.py`, `02_exploratory_analysis.py` | CUDA diagnostic on stdout, original profile, three spatial-statistics tables, figures 01–04 |
| 2 | `03_classical_interpolation.py`, `04_realesrgan_inference.py` | Preliminary interpolation metrics, full 4× classical and Real-ESRGAN PNGs, Real-ESRGAN run JSON |
| 3 | `05_controlled_evaluation.py`, `06_swinir_inference.py` | Exact reference and degradation, controlled baseline and pretrained PNGs/metrics, full SwinIR PNG/run JSON |
| 4 | `07_zssr_internal_learning.py`, `08_spatial_bootstrap.py` | Retrains two internal CNNs and ten bootstrap models, writes reconstructions, checkpoints, training and block logs, error/spread arrays, figures 05–07 |
| 5 | `09_spatial_error_analysis.py`, `10_verify_calibration_inputs.py`, `10_uncertainty_calibration.py`, `11_robustness_analysis.py` | Band validation, diagnostic stdout, buffered calibration, predictions, robustness tables, figures 08–19 |
| 6 | `20_article_visuals.py`, `21_article_crop_comparisons.py`, `22_publication_figures.py` | Six full/crop panels in `article/visuals/phase12/` and three figure revisions in `figures/phase12/` |

Steps 20–22 can run directly from the existing archived inputs without training. Script 22 uses a prior M2 calibration prediction array, archived float32 or newly saved float64. For a clean CPU smoke test, Python and NumPy suffice. The synthetic regression tests need no assets, and the archived case-study test skips if local prediction files are absent. See [verified results](../article/verified_results.md) for numerical comparisons and [methodology](methodology.md) for the precision convention.
