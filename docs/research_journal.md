# Research Journal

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
- Initial workplace Upscayl installation attempt.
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

