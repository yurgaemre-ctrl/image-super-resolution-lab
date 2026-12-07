# Image Super-Resolution Lab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24938281.svg)](https://doi.org/10.5281/zenodo.24938281)

A computational photography case study by **Emre Yurga**. A colleague asked for a travel photograph for digital and printed cards. Only the Instagram copy of my Cappadocia photograph remained. I wanted to make a usable enlargement and understand what I could infer about the extra pixels and their errors.

![Cappadocia source photograph](article/visuals/cappadocia_public.jpg)

*Source photograph © Emre Yurga. This public research input preserves the decoded pixels and removes EXIF and IPTC metadata. See the [photographic rights notice](LICENSES/PHOTOGRAPHIC-RIGHTS.md).*

![Source and seven full-image enlargements](article/visuals/phase12/01_full_image_comparison.png)

*Source and seven 4× enlargements shown at a common display size. The panel illustrates appearance. The controlled benchmark below uses a separately degraded input.* [Matched balloon crop](article/visuals/phase12/03_central_balloon.png) · [Matched landscape crop](article/visuals/phase12/05_rocky_landscape.png)

## Research questions

1. How closely can classical interpolation, pretrained networks, and a model trained on the photograph reconstruct a known image after synthetic degradation?
2. How much do reconstructions change when the internal model is trained on different resamples of spatial blocks?
3. Does that variation predict reconstruction error beyond gradient and local variance, and how well do upper error thresholds cover held-out regions?

The source is an RGB tensor with shape 1191 × 960 × 3. At 4× in each dimension, the grid grows from 1,143,360 to 18,293,760 pixel positions. The observation model is $Y = D(X) + \varepsilon$, where $X$ is the unknown higher-resolution image, $D$ is degradation, and $Y$ is the observed image. The original capture and Instagram degradation process are unavailable. The additional positions hold estimates derived from the JPEG and the model. [Mathematical framework](docs/mathematical_framework.md)

## Controlled reconstruction

For the exact 4× task, crop the available JPEG to 960 × 1188, downsample with Pillow bicubic to 240 × 297, and compare each reconstruction with the crop. MSE measures average squared RGB error, PSNR expresses that error on a logarithmic scale, and SSIM compares local structure. Consistency MSE measures how closely downsampling the result reproduces the degraded input. The full-image display uses the separate 960 × 1191 → 3840 × 4764 experiment.

| Method | RGB MSE ↓ | PSNR (dB) ↑ | RGB SSIM ↑ | Consistency MSE ↓ |
|---|---:|---:|---:|---:|
| Nearest | 219.163882 | 24.723114 | 0.815295 | 5.011752 |
| Bilinear | 191.722648 | 25.304069 | 0.815347 | 14.991849 |
| Bicubic | 178.440182 | 25.615877 | 0.827440 | 6.795515 |
| Lanczos | 173.092631 | 25.748018 | 0.831522 | 4.604382 |
| Real-ESRGAN x4plus | 234.624834 | 24.427064 | 0.804437 | 36.937098 |
| Classical SwinIR x4 | 128.871138 | 27.029247 | 0.867391 | 0.263707 |
| ZSSR-inspired CNN | 150.004615 | 26.369757 | 0.846408 | 5.409437 |

SwinIR led the controlled task, which aligns with its bicubic training objective. The ZSSR-inspired CNN learned from downsampled patches of the input using a local residual architecture and outscored Lanczos by 0.622 dB. Real-ESRGAN was my visual preference for the print despite its lower controlled scores. [Verified results and scripts](article/verified_results.md) · [Methodology](docs/methodology.md)

## Bootstrap, error prediction, and calibration

Each of ten internal CNNs trained on a pool of 63 overlapping 64 × 64 low-resolution blocks drawn with replacement, at nominal stride 32 and with fixed initialization and training random sequences. The ensemble scored **26.178808 dB**, ahead of nine individual replicates. RGB spread across the ensemble correlated **0.622185** with controlled per-pixel reconstruction error. In buffered horizontal-band validation, adding spread to gradient and local variance raised interior pooled R² from **0.314123** to **0.380281**.

On a separate buffered five-fold spatial calibration design, the combined model achieved **90.75%** and **95.33%** pooled coverage at nominal 90% and 95% upper error thresholds. Its regional 95% coverage ranged from **91.18% to 98.87%**. The nonlinear model reduced quantile loss at the reference split and attained **94.80%** pooled q95 coverage. These are one-sided thresholds for RGB reconstruction error within one image. [Robustness tables](article/verified_results.md#five-model-ablation-and-robustness) · [Calibration figures](article/figure_inventory.md)

The study uses one previously compressed image, one synthetic degradation, ten bootstrap fits, and spatially dependent data. Calibrators held out error labels within the image. The underlying reconstructions still used the entire observed low-resolution input. There is no external-image calibration, repeated speed benchmark, formal perceptual test, or ensemble-size stability test. [Limitations](docs/limitations.md)

## Reproduce on Windows

The research runs used **Windows, CPython 3.12.10** as recorded by the archived environment, an **NVIDIA RTX 3080**, **CUDA 12.8**, **PyTorch 2.9.1+cu128**, **torchvision 0.24.1+cu128**, and **Spandrel 0.4.2**. Use a disposable copy for the experimental scripts because they write fixed output paths.

```powershell
py -3.12 -m venv .venv
$researchPython = ".\.venv\Scripts\python.exe"
& $researchPython -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128" "torchvision==0.24.1+cu128"
& $researchPython -m pip install -r requirements-windows-cuda.txt
& $researchPython -m pip check
& $researchPython -B -m unittest discover -s tests -v
& $researchPython -B scripts/00_validate_cuda.py
```

Phase 15 verified a fresh installation, CUDA execution, both official checkpoint hashes, and all four regression tests with the archived calibration arrays present. See the [Phase 16 validation report](release/final-reproducibility-report.md) for end-to-end rerun scope and comparison results. For a CPU-only smoke test, install NumPy and run `python -B -m unittest discover -s tests -v`. The archived-data test skips when its optional inputs are absent. For the complete run, use the verified public JPEG and acquire and verify both upstream checkpoints, and work through scripts 01–11 in the documented order. Scripts 07 and 08 train models. Scripts 20–22 regenerate the publication panels and selected scientific figures from existing outputs. The public JPEG has the same decoded RGB pixels as the archived source and a separate file hash. [Commands, inputs, and output paths](docs/reproducibility.md) · [Artifact hashes](docs/artifact_manifest.md) · [Release test results](release/reproducibility-verification.md)

## Repository map

| Path | Contents |
|---|---|
| [scripts/](scripts/) and [tests/](tests/) | Numbered experimental scripts, figure generators, and CPU regression tests |
| [metrics/](metrics/) | Recorded experiment outputs and model fingerprints |
| [figures/](figures/) | Scientific figures, including publication revisions under `phase12/` |
| [article/](article/) | [Final manuscript](article/substack_article_final.md), [figure inventory](article/figure_inventory.md), [verified results](article/verified_results.md), and [bibliography](article/references.bib) |
| [docs/](docs/) and [configs/](configs/) | Methods, environment and artifact documentation, model revisions |
| [release/](release/) | Release review, reproducibility evidence, privacy findings, and Zenodo instructions |

## Author and citation

Research, manuscript, and Cappadocia photograph by **Emre Yurga**. Cite the project as *Image Super-Resolution Lab* by Emre Yurga. For this release, cite [version 1.0.0](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/releases/tag/v1.0.0). Use [CITATION.cff](CITATION.cff) for machine-readable metadata and [references.bib](article/references.bib) for the literature. See the [software, documentation, and photographic rights notices](LICENSE.md) and [Zenodo registration instructions](release/zenodo-registration.md).

### Cite the archived release

> Yurga, E. (2026). Image Super-Resolution Lab: Spatial Bootstrapping and Reconstruction Uncertainty (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24938281

[Zenodo record](https://zenodo.org/records/24938281) ? [Concept DOI for all versions](https://doi.org/10.5281/zenodo.24938280)
