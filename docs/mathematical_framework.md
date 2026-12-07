# Mathematical Framework

## 1. Image representation

$$
I \in \{0,\ldots,255\}^{1191 \times 960 \times 3}
$$

The observed photograph contains:

- Width: 960 pixels
- Height: 1191 pixels
- Spatial observations: 1,143,360
- RGB channel values: 3,430,080

## 2. Spatial expansion

For scaling factor s:

$$
N_s = s^2 HW
$$

$$
\Delta N = (s^2-1)HW
$$

At 4x scaling:

- Output dimensions: 3840 x 4764
- Output pixels: 18,293,760
- Additional pixel positions: 17,150,400

## 3. Spatial interpolation

$$
\hat{I}(x,y)=\sum_{i=1}^{n}w_i I(x_i,y_i)
$$

## 4. Spatial dependence

$$
C(h)=\operatorname{Cov}[I(p),I(p+h)]
$$

## 5. Image degradation and inverse problem

$$
Y=D(X)+\varepsilon
$$

$$
\hat{X}=\arg\min_X
[\|D(X)-Y\|_2^2+\lambda R(X)]
$$

## 6. Internal patch learning

$$
\mathcal{P}=\{P_1,P_2,\ldots,P_n\}
$$

## 7. Neural network reconstruction

$$
\hat{X}=f_\theta(Y)
$$

## 8. Bootstrap reconstruction variability

$$
\bar{X}(p)=\frac{1}{B}\sum_{b=1}^{B}\hat{X}^{(b)}(p)
$$

$$
\hat{\sigma}^2(p)=
\frac{1}{B-1}\sum_{b=1}^{B}
[\hat{X}^{(b)}(p)-\bar{X}(p)]^2
$$

The completed experiment uses patch-resampling spread and evaluates it as a predictor of controlled reconstruction error within one photograph. See [methodology](methodology.md).

## 9. Evaluation

$$
MSE=\frac{1}{N}\sum_{i=1}^{N}(X_i-\hat{X}_i)^2
$$

$$
PSNR=10\log_{10}\left(\frac{255^2}{MSE}\right)
$$

Additional measures:
- Structural Similarity Index (SSIM)
- Computational execution time
- Reconstruction variability
- Downsampling consistency
- Visual fidelity

## Fundamental limitation

The true high-resolution photograph is unavailable.
Reconstruction is an ill-posed inverse problem.
Additional pixel density does not necessarily imply
additional authentic information.
