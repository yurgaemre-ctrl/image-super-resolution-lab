# Research Journal

This journal records the project through the standalone ZSSR-inspired CNN phase. For the completed bootstrap and calibration phases, see the [verified results](../article/verified_results.md) and [methodology](methodology.md).

## Project
Bootstrapping a Photograph: Can an Image Learn to Reconstruct Itself?

## December 5-6, 2026

### Motivation
A workplace request for a high-resolution travel photograph
initiated an investigation into image super-resolution.

The original high-resolution photograph was unavailable.
Only an Instagram-derived JPEG remained.

### Initial intellectual approach
- Treat the photograph as a spatial numerical dataset.
- Interpret upscaling as estimation at additional spatial locations.
- Investigate spatial dependence between neighbouring pixels.
- Explore recurring patterns within the photograph.
- Examine the analogy with statistical bootstrapping.
- Distinguish information recovery from artificial detail generation.

### Technical journey
- Established a preliminary macOS research environment.
- Created a private GitHub repository.
- Profiled and fingerprinted the source photograph.
- Migrated experimentation to Windows with NVIDIA CUDA.
- Established an isolated Python virtual environment.
- Successfully validated GPU matrix computation.
- Verified source photograph integrity using SHA256.

### Research decision
All subsequent neural network experiments will use the
Windows NVIDIA CUDA environment.

### Outstanding work
- Exploratory spatial data analysis.
- Traditional interpolation.
- Pretrained neural network reconstruction.
- Image-specific self-supervised learning.
- Bootstrap-based reconstruction variability.
- Quantitative and qualitative evaluation.

### Exploratory analysis - initial execution failure

Windows Application Control blocked a compiled Pandas
dependency during import (strptime).

The analytical script was committed successfully,
but no statistical outputs or figures were generated.

CUDA validation and source image integrity remain valid.
Dependency-level diagnostic testing is required.

### Exploratory spatial analysis - successful execution

The initial dependency failure did not recur.
All four analytical figures and three CSV datasets
were successfully generated.

### Empirical findings

- Source image contains 1,143,360 spatial observations.
- Horizontal lag-1 correlation: 0.988094.
- Vertical lag-1 correlation: 0.976195.
- Horizontal lag-64 correlation: 0.916254.
- Vertical lag-64 correlation: 0.713704.
- Grayscale marginal entropy: 7.752791 bits.
- Mean gradient: 5.301563.
- Median gradient: 1.036549.
- Mean local variance: 487.534515.

### Interpretation

The photograph exhibits strong spatial dependence,
directional anisotropy and local spatial heterogeneity.

These findings motivate spatial prediction and
image-specific learning approaches but do not establish
reconstruction accuracy.

### Methodological consideration

The gradient and variance maps reveal strong horizontal
boundary transitions. A border-excluded sensitivity
analysis should be considered.

Global correlations may reflect broad scene structure.
Marginal entropy does not measure recoverable detail.

### Status

Exploratory analysis completed.
Results committed under b09b686.
Reconstruction experiments remain outstanding.

### Classical interpolation - completed

Four deterministic interpolation methods were evaluated.

| Method | PSNR (dB) | SSIM | Resize time (s) |
|---|---:|---:|---:|
| Nearest | 24.4999 | 0.813132 | 0.0195 |
| Bilinear | 25.1850 | 0.815290 | 0.0997 |
| Bicubic | 25.4845 | 0.826908 | 0.1459 |
| Lanczos | 25.6563 | 0.830892 | 0.1835 |

### Findings

Lanczos achieved the highest PSNR and SSIM.
Relative to nearest-neighbour interpolation, Lanczos
reduced controlled reconstruction MSE by approximately
23.38 percent.

Lanczos is selected as the strongest classical baseline
under the current synthetic degradation conditions.

All four methods generated 3840 x 4764 pixel outputs,
equivalent to 18.29 megapixels.

### Limitations

The controlled experiment uses synthetic bicubic
degradation rather than the unknown Instagram process.

The vertical scaling ratio is not exactly four.
Source borders remain included.

Execution times represent individual CPU resize operations,
excluding file writing, rather than repeated benchmarks.

The original high-resolution photograph is unavailable.

### Reproducibility

Code and quantitative results committed under 5b9848c.

### Real-ESRGAN reconstruction - completed

- Model: RealESRGAN_x4plus
- GPU: NVIDIA GeForce RTX 3080
- Precision: FP32
- Scaling factor: 4
- Tile size: 256
- Context padding: 32
- Tiles processed: 20
- Output dimensions: 3840 x 4764
- Output pixels: 18,293,760
- Inference time: 6.219558 seconds
- Peak allocated VRAM: 1.235479 GiB
- Peak reserved VRAM: 3.837891 GiB
- Output size: 18,623,521 bytes

### Preliminary visual interpretation

The reconstruction exhibits sharper balloon contours,
smoother sky regions and more pronounced landscape textures.

The overall scene composition appears preserved.

However, learned texture generation and noise suppression
cannot be distinguished from authentic detail recovery
without additional validation.

### Limitations

- Original high-resolution ground truth is unavailable.
- Controlled PSNR and SSIM evaluation remains outstanding.
- Potential tile-boundary artifacts require assessment.
- Visual improvement does not establish reconstruction accuracy.
- Execution time represents a single inference run.


### Standardized exact 4x controlled evaluation

Reference dimensions: 960 x 1188
Degraded dimensions: 240 x 297
Degradation kernel: bicubic

| Method | MSE | PSNR | SSIM | Consistency MSE | Time (s) |
|---|---:|---:|---:|---:|---:|
| Nearest | 219.1639 | 24.7231 | 0.815295 | 5.0118 | 0.0012 |
| Bilinear | 191.7226 | 25.3041 | 0.815347 | 14.9918 | 0.0062 |
| Bicubic | 178.4402 | 25.6159 | 0.827440 | 6.7955 | 0.0088 |
| Lanczos | 173.0926 | 25.7480 | 0.831522 | 4.6044 | 0.0121 |
| Real-ESRGAN | 234.6248 | 24.4271 | 0.804437 | 36.9371 | 0.2445 |

### Empirical findings

Lanczos outperformed all evaluated methods on
MSE, PSNR, SSIM and downsampling consistency.

Relative to Lanczos, Real-ESRGAN produced:

- 35.55 percent higher reconstruction MSE.
- 1.321 dB lower PSNR.
- 0.027085 lower SSIM.
- 8.02 times higher downsampling consistency MSE.

### Theoretical interpretation

The results are consistent with the perception-distortion
trade-off described by Blau and Michaeli (2018).

Reference:
https://arxiv.org/abs/1711.06077

Visual sharpness does not necessarily imply greater
reconstruction fidelity.

### Limitations

- Single-image experiment.
- Synthetic bicubic degradation.
- Original high-resolution photograph unavailable.
- Perceptual quality not formally quantified.
- Source borders remain included.
- Controlled neural inference is untiled.
- Execution times are single-run measurements.

The results do not establish that Real-ESRGAN
hallucinates specific photographic details, nor that
Lanczos universally outperforms neural reconstruction.


### SwinIR model selection

Model: 001_classicalSR_DIV2K_s48w8_SwinIR-M_x4
Training dataset: DIV2K
Task: Classical single-image super-resolution
Scaling factor: 4
Inference framework: Spandrel / PyTorch / CUDA

Research hypothesis:

A distortion-oriented transformer reconstruction may
achieve higher numerical fidelity than adversarial
Real-ESRGAN reconstruction under bicubic degradation.

Reference:
https://arxiv.org/abs/2108.10257

Repository:
https://github.com/JingyunLiang/SwinIR


### SwinIR reconstruction and controlled evaluation

Model: Classical SwinIR x4
Device: NVIDIA RTX 3080
Precision: FP32

Full-image reconstruction:

- Inference time: 32.370711 seconds
- Peak allocated VRAM: 1.069638 GiB
- Peak reserved VRAM: 3.265625 GiB
- Output size: 11000690 bytes
- Output dimensions: 3840 x 4764

Controlled exact 4x evaluation:

- MSE: 128.871138
- PSNR: 27.029247 dB
- SSIM: 0.867391
- Downsampling consistency MSE: 0.263707
- Reconstruction time: 1.370784 seconds

### Empirical findings

SwinIR outperformed all five previously evaluated
methods across all four quantitative accuracy metrics.

Relative to Lanczos:

- Reconstruction MSE decreased by 25.55 percent.
- PSNR increased by 1.281 dB.
- SSIM increased by 0.035869.
- Downsampling consistency MSE decreased by 94.27 percent.

### Preliminary visual interpretation

SwinIR appears to retain a more conservative
photographic representation than Real-ESRGAN.

### Limitations

Classical SwinIR was trained for a degradation process
aligned with our synthetic bicubic evaluation.

This alignment may favour SwinIR over Real-ESRGAN.

The original high-resolution photograph remains
unavailable. Authentic detail recovery cannot be
established directly.

Perceptual quality has not been formally quantified.
Computational measurements are single-run observations.


### ZSSR-inspired internal self-supervised learning

Architecture: Residual convolutional neural network
External pretrained weights: None
External training images: None
Training iterations: 3000 per model
Batch size: 16
Patch size: 64 x 64
Optimizer: Adam
Loss function: L1
Random seed: 42
Device: NVIDIA RTX 3080

Two independent models were trained for full-image
reconstruction and controlled evaluation.

### Controlled evaluation results

- MSE: 150.004615
- PSNR: 26.369757 dB
- SSIM: 0.846408
- Downsampling consistency MSE: 5.409437

### Empirical findings

The image-specific network ranked second among
seven reconstruction methods in MSE, PSNR and SSIM.

Relative to Lanczos:

- Reconstruction MSE decreased by 13.34 percent.
- PSNR increased by 0.622 dB.
- SSIM increased by 0.014885.
- Downsampling consistency error increased.

These results demonstrate that internal image
information can support improved reconstruction
under the specified controlled degradation protocol.

### Methodological limitations

The implementation is inspired by ZSSR rather than
an exact reproduction of the published algorithm.

Random patch sampling is not equivalent to formal
statistical bootstrapping.

Only one training seed has been evaluated.
Training variability remains unquantified.

The original high-resolution photograph is unavailable.

