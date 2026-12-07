# Bootstrapping a Photograph: Can an Image Learn to Reconstruct Itself?

It started with a rather ordinary request at work. A colleague was collecting travel photographs for gratitude cards, both digital and printed, and asked if I had one I could share in high resolution. I thought of a photograph I’d taken in Cappadocia, with balloons above a rocky landscape. The only copy I could find was the one I’d posted to Instagram. It was 960 pixels wide.

I tried AI enhancement first. The enlargements showed details I couldn’t verify. If a balloon seam looked sharper, I had no way to tell from the JPEG whether the model had recovered the seam as it was or estimated a plausible version of it. I still needed a photograph I could use for the cards, but I also wanted to understand what I was asking the software to do.

![Full-frame comparison of the source photograph and seven upscales](visuals/phase12/01_full_image_comparison.png)

*Cappadocia, photographed by the author. The source JPEG and seven 4× outputs share a display size here. The source is 960 × 1191 and the outputs are 3840 × 4764.*

## A photograph as a dataset

I tend to approach problems as datasets. Once I looked at the JPEG that way, I had **1,143,360 spatial observations**, each with three values on a scale from 0 to 255. In mathematical terms, the decoded photograph is a three-dimensional RGB tensor. Its axes are height, width, and color channel.

$$
Y\in\{0,\ldots,255\}^{1191\times960\times3}.
$$

Fourfold enlargement along both axes creates a grid of 3840 × 4764. I counted the increase in spatial positions:

$$
(3840\times4764)-(960\times1191)
=18{,}293{,}760-1{,}143{,}360
=17{,}150{,}400.
$$

Those **17,150,400 additional pixel positions** need estimated RGB values. The JPEG supplies the observed values on its own grid. An upscaler can use those observations, along with rules or learned patterns, to estimate values on the larger grid. The larger grid adds room to represent detail. The estimates themselves add no independent observations of the scene.

I could also think about the problem from the other direction. If \(X\) is the unavailable high-resolution image, then

$$
Y=D(X)+\varepsilon,
$$

where \(D\) represents the processes that reduced the image to the observed grid, and \(\varepsilon\) stands for noise and other discrepancies the model of degradation leaves out. I had \(Y\), with an incomplete account of \(D\) for the Instagram copy. Several different versions of \(X\) could yield much the same \(Y\). That is the inverse problem behind the balloon seam.

One way to write that estimation problem is

$$
\widehat{I}(x,y)=\sum_i w_i(x,y) I(x_i,y_i).
$$

The weights specify which observed pixels influence the estimate and by how much. If nearby pixels tend to resemble one another, they give me a starting point for estimating a value between them. I wanted to see how far that resemblance extended and whether it depended on the direction I looked.

The grayscale correlation one pixel apart was **0.988 horizontally** and **0.976 vertically**. At 64 pixels apart it was **0.916 horizontally** and **0.714 vertically**. The sky and terrain structure contribute to those correlations. The local maps showed much more variation around edges and in the terrain than in large areas of sky. That gave me a reason to try local prediction, and a reason to expect it to work differently in different parts of the photograph. [Spatial analysis code](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/02_exploratory_analysis.py)

![Grayscale correlation by pixel distance in the horizontal and vertical directions](../figures/02_spatial_autocorrelation.png)

*Pearson correlation for pairs of grayscale pixels separated by 1 to 64 source pixels. Both curves come from the same photograph.*

## From interpolation to learned reconstruction

My first baselines were nearest, bilinear, bicubic, and Lanczos. Nearest neighbor assigns a value from one observed pixel. The other three combine neighbors using different weighting rules. Keys’s work on cubic convolution describes how a cubic weighting rule can be used to resample an image. In the balloon crops, I could inspect what those choices did to the curve of an envelope or to the thin structures underneath it. [Keys, 1981](https://doi.org/10.1109/TASSP.1981.1163711)

I also compared two pretrained models. Real-ESRGAN uses adversarial learning and is designed for real-world degradation. I used the classical SwinIR checkpoint trained for bicubic super-resolution. A stronger outline or a more textured slope could make an enlargement more pleasing to me. Without the original capture, I could only judge how those details looked. Blau and Michaeli’s work on perception and distortion helped me keep that visual judgment separate from the question of fidelity. [Real-ESRGAN paper](https://arxiv.org/abs/2107.10833) · [Real-ESRGAN code](https://github.com/xinntao/Real-ESRGAN) · [SwinIR paper](https://arxiv.org/abs/2108.10257) · [SwinIR code](https://github.com/JingyunLiang/SwinIR) · [Perception–distortion paper](https://arxiv.org/abs/1711.06077)

![Matched central balloon crops across eight source and method panels](visuals/phase12/03_central_balloon.png)

*Central balloon detail. The source crop is enlarged by nearest neighbor and the reconstruction crops are shown at native 4× sampling. Compare the envelope outline and structures beneath it. Photograph by the author.*

![Matched rocky landscape crops showing texture differences between methods](visuals/phase12/05_rocky_landscape.png)

*Rocky landscape detail. All panels cover the same field of view. The source crop is enlarged by nearest neighbor. Photograph by the author.*

Thinking of the photograph as a dataset reminded me of statistical bootstrapping. When I have only one dataset, resampling gives me a way to ask how much an estimate depends on which observations it uses. That suggested a related question I could ask first. Could I use the photograph itself to make the examples a model would need to learn how to enlarge it? [Efron, 1979](https://doi.org/10.1214/aos/1176344552)

I took 64 × 64 patches from the image and made smaller versions of them. Each smaller patch was an input, and the observed patch was its training target. I gave the convolutional neural network (CNN) a bicubic enlargement as a starting point and trained it to predict the correction. Then I applied it one scale up, to the image from which I’d drawn the patches. The idea draws on an observation described by Glasner and colleagues: patches can recur within the same photograph, including across scales. [Glasner et al., 2009](https://doi.org/10.1109/ICCV.2009.5459271)

This is internal self-supervised learning. Downsampling creates the input–target pairs from the photograph itself. The actual bootstrap comes later, when I draw whole blocks with replacement, train on different resampled pools, and compare the resulting reconstructions.

I call this CNN **ZSSR-inspired** because the learning idea comes from Shocher, Cohen, and Irani’s work on internal learning. I used my own architecture and training procedure. The basic hope was that relationships learned across smaller scales would help on the next scale up. [ZSSR paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Shocher_Zero-Shot_Super-Resolution_Using_CVPR_2018_paper.html) · [Original ZSSR implementation](https://github.com/assafshocher/ZSSR) · [Case-study CNN](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/07_zssr_internal_learning.py)

## A test where I knew the reference

I could give myself a reference by making the problem one step harder. I cropped the available JPEG to **960 × 1188**, shrank it with Pillow bicubic resampling to **240 × 297**, and asked each method to reconstruct the crop. The internal CNN for this test learned from the smaller image alone. I scored the outputs against the reserved crop, using RGB mean squared error, PSNR, and structural similarity. I also checked how closely each output reproduced the degraded input when downsampled again.

$$
\operatorname{PSNR}=10\log_{10}\left(\frac{255^2}{\operatorname{MSE}}\right).
$$

**Mean squared error (MSE)** averages the squared differences between corresponding color values, so larger misses count more and lower is better. **Peak signal-to-noise ratio (PSNR)** expresses that same error on a logarithmic scale relative to the maximum pixel value. Higher PSNR means lower MSE. **Structural similarity (SSIM)** compares local brightness, contrast, and structure with the reference. Higher SSIM means stronger agreement on those features. [Wang et al., 2004](https://doi.org/10.1109/TIP.2003.819861)

| Method | PSNR (dB) | RGB SSIM |
|---|---:|---:|
| Nearest | 24.723 | 0.8153 |
| Bilinear | 25.304 | 0.8153 |
| Bicubic | 25.616 | 0.8274 |
| Lanczos | 25.748 | 0.8315 |
| Real-ESRGAN | 24.427 | 0.8044 |
| Classical SwinIR | 27.029 | 0.8674 |
| ZSSR-inspired CNN | 26.370 | 0.8464 |

Lanczos led the interpolation baselines. The internal CNN gained **0.622 dB** over Lanczos. SwinIR led the benchmark, under a degradation close to the one its classical checkpoint was trained for. Real-ESRGAN scored lowest on this test. Those scores answer a specific question about recovering a known crop from a synthetic input. For the full-image crops, I still had to judge appearance without the original capture. [Exact benchmark code](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/05_controlled_evaluation.py) · [SSIM paper](https://doi.org/10.1109/TIP.2003.819861) · [Complete benchmark](verified_results.md)

## What changed when I resampled the photograph?

The controlled test told me how one trained model performed. I went back to the bootstrap question because I wanted to see how much the reconstruction depended on the examples it had seen. I resampled blocks because drawing individual pixels would lose local arrangements such as the pixels along a balloon edge.

I walked a 64 × 64 window over the 240 × 297 input at nominal stride 32 and kept 63 overlapping blocks. Each of ten runs drew 63 blocks with replacement. Some blocks appeared more than once and others were left out. I used the same internal learning procedure on each pool, fixing the initialization and training random sequences so I could examine sensitivity to the block draws. [Block bootstrap background](https://doi.org/10.1214/aos/1176347265) · [Case-study bootstrap code](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/08_spatial_bootstrap.py)

At a location \(p\), I averaged the ten reconstructions and computed a sample standard deviation for each color channel. I combined those three standard deviations into a single spread:

$$
s(p)=\sqrt{\frac{1}{3}\sum_c
 \left[\frac{1}{B-1}\sum_{b=1}^B
 (\widehat X_{b,c}(p)-\overline X_c(p))^2\right]},
 \qquad B=10.
$$

The ensemble reached **26.179 dB**, ahead of nine replicates. The best replicate reached **26.217 dB**, and the independently trained internal CNN reached **26.370 dB**. The spread map was more interesting to me than the ensemble’s ranking. There were areas where the models agreed closely and areas where the training patches seemed to matter much more.

![Bootstrap spread around balloon contours and in the landscape](../figures/05_bootstrap_variability.png)

*RMS spread across RGB channel standard deviations from ten controlled reconstructions, in 8-bit intensity units. The color display saturates at the 99th percentile.*

![Controlled PSNR across the ten bootstrap reconstructions and their ensemble](../figures/phase12/07_bootstrap_performance.png)

*Controlled PSNR for the ten resampled models, their ensemble, the standalone ZSSR-inspired CNN, and Lanczos.*

## Could disagreement predict error?

I could measure each pixel’s error in the controlled experiment. I used the RGB root mean squared residual of the rounded ensemble reconstruction against the reference:

$$
e(p)=\sqrt{\frac{1}{3}\sum_c
 (X_c(p)-\operatorname{round}(\overline X_c(p)))^2}.
$$

Across the image, spread and error had a Pearson correlation of **0.622**. Inside a 32-pixel border exclusion, it was **0.629**. I wanted to know how much of that relationship I could already explain with two measures calculated from the degraded image: the gradient, which measures how quickly brightness changes, and local variance, which measures how much brightness varies within a neighborhood.

I fitted the error models while holding out one horizontal band at a time and leaving a buffer between the test band and the training pixels. Roberts and colleagues explain why keeping nearby observations together in validation matters when the data are spatially dependent. [Roberts et al., 2017](https://doi.org/10.1111/ecog.02881) On the interior, pooled \(R^2\) rose from **0.314** for gradient and local variance to **0.380** when I added bootstrap spread. That gain of about **0.066** is the comparison I care about. Edges and texture already tell me something about where reconstruction is hard. Spread tells me something more about where this particular model changes its answer when the training patches change. The combination still leaves much of the error unexplained, including error at pixels where the ten reconstructions agree. [Spatial band validation](verified_results.md#bootstrap-ensemble-and-spatial-error)

![Mean RGB error increases across seven realized spread groups](../figures/phase12/09_variability_quantile_groups.png)

*Mean controlled pixel RGB RMSE across seven realized spread groups. Repeated quantile edges were dropped. Both the entire controlled reference and the interior are shown.*

## Turning a spread map into an error threshold

The spread map gives a number at every location. I wanted a more specific statement: how large could the reconstruction error be at locations with a given score? I fitted conditional upper thresholds from the other regions and evaluated them on held-out spatial folds. For a 95% threshold, the check was

$$
\widehat{\mathrm{coverage}}_{0.95}
=\frac{1}{n}\sum_{p=1}^{n}\mathbf{1}\{e(p)\leq \widehat q_{0.95}(p)\}.
$$

I excluded 32 reference pixels around the image edge, assigned 128-pixel spatial blocks to five folds, and removed training pixels within 32 pixels of a test mask. These folds held out the error labels used for calibration. The reconstruction itself still used the entire low-resolution input.

With spread, gradient, and local variance, I observed **90.75%** coverage for the nominal 90% threshold and **95.33%** for the nominal 95% threshold. The mean q95 was **14.66 intensity levels**. A single unconditional q95 averaged **25.11** levels and covered **94.14%** of held-out pixels. The conditional map assigns different error thresholds across the photograph. [Calibration code](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/10_uncertainty_calibration.py) · [Coverage and numerical convention](../docs/methodology.md)

![Predicted 95th percentile of controlled ensemble error](../figures/phase12/13_predicted_upper_error_quantile.png)

*Predicted upper q95 for controlled pixel RGB RMSE. The 32-pixel border is masked and the color scale saturates at 70.34 intensity levels for display.*

## Looking for where it broke

I checked that comparison again with the buffered block folds I used for calibration. I compared five error models, from a single unconditional estimate to a nonlinear model using spread and spatial features. Gradient and local variance alone gave pooled \(R^2=0.384\). Spread alone gave **0.428**, and combining all three gave **0.434**. So adding spread to the two conventional features gained about **0.050** in pooled \(R^2\) on this split. Adding the two features to spread alone gained about **0.006**.

The nonlinear model reached **0.445** and had the lowest quantile losses at that split. Its q95 coverage was **94.80%**. I also checked where the combined model missed. Across 16 regions, its nominal 95% coverage ranged from **91.18% to 98.87%**. Changing block and buffer sizes changed the results, and I only fitted the nonlinear model under the reference split.

![Held-out q95 coverage differs across a four-by-four grid](../figures/19_regional_calibration.png)

*Observed q95 coverage for the combined model in 16 regions. The aggregate was 95.33%, while several cells fell below 95%. The color scale spans 85–100%.*

This was one compressed photograph under one controlled degradation. The ten resamples show how this training procedure responded to changes in the observed patch pool. I did not test how many repeats would stabilize the spread, how results would change across training seeds, or how calibration would transfer to a new image. I also lacked a matched ensemble trained on a fixed patch pool, so I cannot isolate the effect of resampling from the effect of averaging. [Robustness code](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/11_robustness_analysis.py) · [Results and limitations](verified_results.md)

## Back to the photograph

For the printed gratitude cards, I wanted a larger file whose balloon edges, sky transitions, and landscape texture looked good at the intended print size. SwinIR gave me the most accurate controlled reconstruction. Its classical checkpoint was trained for bicubic super-resolution, which closely matched the way I made the test input. Given a reference crop and a score for how closely each output reproduced it, SwinIR came first.

Real-ESRGAN was my visual preference for the card. In the full-image comparisons, I preferred the stronger balloon outlines and the way the landscape texture looked. That judgment is about how I’d use the photograph. I could measure fidelity to the reserved crop in the controlled test, and I could choose which enlargement I liked for print. The original capture was unavailable for checking the details in either full-image result.

The original was **960 × 1191 pixels (1.14 megapixels)**. The reconstructed image is **3840 × 4764 pixels (18.29 megapixels)**, or approximately **12.8 × 15.88 inches at 300 pixels per inch (PPI)**. The reconstructed grid has sixteen times as many pixel positions. The amount of authentic photographic information still depends on what the source JPEG can support.

I’d use the Real-ESRGAN enlargement for the cards and describe it as a 4× upscale of my Instagram JPEG. [Project on GitHub](https://github.com/yurgaemre-ctrl/image-super-resolution-lab) · [Reproduction guide](../docs/reproducibility.md) · [Bibliography](references.bib)

**Research software citation**

Yurga, E. (2026). Image Super-Resolution Lab: Spatial Bootstrapping and Reconstruction Uncertainty (Version 1.0.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24938281

What interested me most was how familiar the problem felt. In research, I often start with incomplete or imperfect observations, build a model for what I can’t observe directly, and then ask how much confidence the evidence supports. Here I could deliberately remove information, compare the reconstruction with a reference I still had, and see how those errors varied across the image. For the enlargement I would print, I had to live with the same gap that started the exercise: the original capture was missing.

A photograph turned out to be a particularly useful way of exploring that problem. Unlike many datasets, I could actually see what different statistical and computational assumptions produced.

I now have a photograph that is large enough to print. I also have a better understanding of what those additional 17 million pixels represent.

They are estimates, not additional observations.
