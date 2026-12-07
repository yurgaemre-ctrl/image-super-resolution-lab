# Experimental Methodology

## Research question

To what extent can a single low-resolution photograph
support a plausible and faithful high-resolution reconstruction?

## Experimental methods

1. Nearest-neighbour interpolation
2. Bilinear interpolation
3. Bicubic interpolation
4. Lanczos interpolation
5. Real-ESRGAN
6. SwinIR
7. Zero-Shot Super-Resolution (ZSSR)
8. Experimental bootstrap-based reconstruction

## Experimental controls

- Identical source photograph
- SHA256 source verification
- Common 4x output scale
- Documented model versions
- Recorded model parameters
- Recorded random seeds where applicable
- Consistent evaluation procedures
- CUDA for neural network computation

## Validation strategy

### Experiment A: Controlled reconstruction
Artificially degrade a known reference image and compare
its reconstruction against the reference.

### Experiment B: Real-world reconstruction
Upscale the actual Cappadocia photograph and assess
visual fidelity and consistency with the observed source.

### Experiment C: Reconstruction variability
Investigate repeated image-patch resampling and training
to assess sensitivity to the available observations.

## Limitations

- Original high-resolution ground truth is unavailable.
- Instagram degradation history is unknown.
- Image patches are spatially dependent.
- Perceptual quality does not establish factual accuracy.
- Bootstrap variability does not measure all reconstruction error.

All experiments are currently proposed.
