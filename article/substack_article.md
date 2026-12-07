# Bootstrapping a Photograph: Can an Image Learn to Reconstruct Itself?

A colleague asked me for a high-resolution travel photograph. I had taken one in Cappadocia, with balloons above a rocky landscape, but the only version I could find was the one I’d posted to Instagram. It was 960 pixels wide. I could make the file bigger in seconds. I wanted to know what those extra pixels would actually contain.

![Full-frame comparison of the source photograph and seven upscales](visuals/phase12/01_full_image_comparison.png)

*Cappadocia, photographed by the author. The source JPEG and seven 4× outputs share a display size here. The source is 960 × 1191 and the outputs are 3840 × 4764.*

## A photograph as a dataset

I started by treating the JPEG as a grid of **1,143,360 spatial observations**. Each location had three numbers on a scale from 0 to 255. A fourfold increase along both axes would turn that into **18,293,760 pixel positions**. My problem was to estimate the colors at a much denser set of positions from the grid I already had.

One way to write that estimation problem is

$$
\widehat{I}(x,y)=\sum_i w_i(x,y) I(x_i,y_i).
$$

The weights specify which observed pixels influence the estimate and by how much. Nearest neighbor assigns the estimate to one observed pixel. Bilinear, bicubic, and Lanczos resampling use other rules for combining neighbors. To see how much the grid might support, I looked at how pixel values changed with distance and direction.

The grayscale correlation one pixel apart was **0.988 horizontally** and **0.976 vertically**. At 64 pixels apart it was **0.916 horizontally** and **0.714 vertically**. The sky and terrain structure contribute to those correlations. The local maps showed much more variation around edges and in the terrain than in large areas of sky. That gave me a reason to try local prediction, and a reason to expect it to work differently in different parts of the photograph. [Spatial analysis code](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/02_exploratory_analysis.py)

![Grayscale correlation by pixel distance in the horizontal and vertical directions](../figures/02_spatial_autocorrelation.png)

*Pearson correlation for pairs of grayscale pixels separated by 1 to 64 source pixels. Both curves come from the same photograph.*

## From interpolation to learned reconstruction

I began with nearest, bilinear, bicubic, and Lanczos. The balloon crops gave me something concrete to look at: the curve of an envelope, the edge against the sky, and the few pixels that make up the structures beneath it.

Then I tried two pretrained models. Real-ESRGAN was designed for real-world degradation and uses adversarial learning. I also ran the classical SwinIR checkpoint trained for bicubic super-resolution. Looking at the crops made the question harder in a productive way. A stronger outline or a more textured slope could make the enlargement more pleasing to me. I had no high-resolution capture to check whether that outline or texture was faithful. Blau and Michaeli’s work on perception and distortion gave me a framework for keeping those questions separate. [Real-ESRGAN paper](https://arxiv.org/abs/2107.10833) · [Real-ESRGAN code](https://github.com/xinntao/Real-ESRGAN) · [SwinIR paper](https://arxiv.org/abs/2108.10257) · [SwinIR code](https://github.com/JingyunLiang/SwinIR) · [Perception–distortion paper](https://arxiv.org/abs/1711.06077)

![Matched central balloon crops across eight source and method panels](visuals/phase12/03_central_balloon.png)

*Central balloon detail. The source crop is enlarged by nearest neighbor and the reconstruction crops are shown at native 4× sampling. Compare the envelope outline and structures beneath it. Photograph by the author.*

![Matched rocky landscape crops showing texture differences between methods](visuals/phase12/05_rocky_landscape.png)

*Rocky landscape detail. All panels cover the same field of view. The source crop is enlarged by nearest neighbor. Photograph by the author.*

I wondered what the photograph could teach a model on its own. I took 64 × 64 patches from the image, made smaller versions of them, and trained a CNN to predict the observed patches from those smaller copies. I gave the network a bicubic enlargement as a starting point and let it learn a residual. When training was done, I applied it one scale up, to the image from which I had drawn the patches.

I call this CNN **ZSSR-inspired** because the learning idea comes from Shocher, Cohen, and Irani’s work on internal learning. I used my own architecture and training procedure. The basic hope was that relationships learned across smaller scales would help on the next scale up. [ZSSR paper](https://openaccess.thecvf.com/content_cvpr_2018/html/Shocher_Zero-Shot_Super-Resolution_Using_CVPR_2018_paper.html) · [Original ZSSR implementation](https://github.com/assafshocher/ZSSR) · [Case-study CNN](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/07_zssr_internal_learning.py)

## A test where I knew the reference

I could give myself a reference by making the problem one step harder. I cropped the available JPEG to **960 × 1188**, shrank it with Pillow bicubic resampling to **240 × 297**, and asked each method to reconstruct the crop. The internal CNN for this test learned from the smaller image alone. I scored the outputs against the reserved crop, using RGB mean squared error, PSNR, and structural similarity. I also checked how closely each output reproduced the degraded input when downsampled again.

$$
\operatorname{PSNR}=10\log_{10}\left(\frac{255^2}{\operatorname{MSE}}\right).
$$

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

A single trained model gave me no direct view of how much its answers depended on which examples it saw. I borrowed the idea of resampling blocks from work on dependent observations. Patches preserve local arrangements that I would lose by drawing individual pixels. I walked a 64 × 64 window over the 240 × 297 input at nominal stride 32 and kept 63 overlapping blocks. For each of ten runs I drew 63 blocks with replacement and trained on that pool, fixing the initialization and training random sequences across runs. [Block bootstrap background](https://doi.org/10.1214/aos/1176347265) · [Case-study bootstrap code](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/08_spatial_bootstrap.py)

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

Across the image, spread and error had a Pearson correlation of **0.622**. Inside a 32-pixel border exclusion, it was **0.629**. In buffered tests holding out horizontal bands, interior pooled \(R^2\) rose from **0.314** using gradient and local variance to **0.380** with spread included. The association made spread worth using as a predictor. It also left plenty of unexplained error, including places where all ten models could agree on the wrong answer.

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

I compared five error models, from a single unconditional estimate to a nonlinear model using spread and spatial features. Spread alone gave pooled \(R^2=0.428\). Adding gradient and local variance brought it to **0.434**. The nonlinear model reached **0.445** with the lowest quantile losses at that split, and its q95 coverage was **94.80%**. Across 16 regions, the combined model’s nominal 95% coverage ranged from **91.18% to 98.87%**. Changing block and buffer sizes also changed the results. The nonlinear model was only fitted under the reference split.

![Held-out q95 coverage differs across a four-by-four grid](../figures/19_regional_calibration.png)

*Observed q95 coverage for the combined model in 16 regions. The aggregate was 95.33%, while several cells fell below 95%. The color scale spans 85–100%.*

This was one compressed photograph under one controlled degradation. The ten resamples show how this training procedure responded to changes in the observed patch pool. I did not test how many repeats would stabilize the spread, how results would change across training seeds, or how calibration would transfer to a new image. I also lacked a matched ensemble trained on a fixed patch pool, so I cannot isolate the effect of resampling from the effect of averaging. [Robustness code](https://github.com/yurgaemre-ctrl/image-super-resolution-lab/blob/cbc0d0c/scripts/11_robustness_analysis.py) · [Results and limitations](verified_results.md)

## Back to the photograph

I started with a practical request for a larger photograph. I now have several versions to inspect at the intended viewing size. I would use the balloon edges, the landscape texture, and the sky transitions to decide which enlargement I prefer. SwinIR would be my first candidate to inspect because it was closest to the reserved reference in the controlled test. The version I would share is an upscale of my Instagram JPEG, and I would describe it that way.

The experiment gave me a better way to look at that enlargement. One network learned enough from smaller versions of my own patches to beat my best classical baseline on a task I could score. Resampling those patches helped me estimate where a reconstruction of this scene was likely to be less reliable. Looking again at the balloons, I can judge the photograph I have with a clearer sense of what my measurements can support. [Project on GitHub](https://github.com/yurgaemre-ctrl/image-super-resolution-lab) · [Reproduction guide](../docs/reproducibility.md) · [Bibliography](references.bib)
