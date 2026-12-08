# Matrix refinement with angular and RGB losses

**English** | [简体中文](zh/angular_loss_training.md) · [Documentation](README.md)

`refine_ccm_model` jointly refines six white-point-conditioned CCM coefficient surfaces using paired training patches. Least squares provides initialization; refinement preserves `CCMSyncModel`, matrix structure, and the existing runtime/export interfaces.

## Runtime-consistent target

The AWB model predicts the secondary white point used to select M. Refinement simulates the final secondary chain:

```math
\widehat{p}_{2,j}=\operatorname{AWBSync}(p_{1,j}),\quad
C_{2,j}=(M(\widehat{p}_{2,j})A_{2,j})^{-1}A_{1,j}C_{1,j}.
```

```math
\widehat{y}_{2,c,j}=\widetilde{x}_{2,c,j}A_{2,j}C_{2,j},\qquad
y_{1,c,j}=\widetilde{x}_{1,c,j}A_{1,j}C_{1,j}.
```

Inputs are normalized by G internally. Shared or per-illuminant actual primary AWB/CCM can be supplied. When AWB is omitted, it is derived from the primary white point.

With `clip=True`, AWB inputs use AWB bounds; M conditions use CCM bounds. Secondary AWB uses the predicted white point. For a normal solve, `A2 @ C2 = inv(M) @ A1 @ C1`, so improving AWB white-point angle alone need not improve final color.

## Objective and weighting

Let `α_j` be illuminant weight and `β_jc` raw patch weight:

```math
w_{jc}=\alpha_j\frac{\beta_{jc}}{\sum_c\beta_{jc}},\qquad
s^2=\frac{\sum_{j,c}w_{jc}\|y_{1,c,j}\|^2}{\sum_{j,c}w_{jc}}.
```

```math
L=\lambda_\theta\sum_{j,c}w_{jc}\theta(\widehat y_2,y_1)^2
+\lambda_{\mathrm{RGB}}\sum_{j,c}w_{jc}\frac{\|\widehat y_2-y_1\|^2}{s^2}
+\lambda_{\mathrm{L2}}\sum_{k=1}^{6}\|\Theta_{k,\mathrm{nonconstant}}\|^2.
```

The global target energy `s²` is fixed at training start. It is not a per-patch relative normalization. Defaults are angular weight `1`, RGB weight `1`, and L2 `1e-6`; constant terms are unpenalized.

Every illuminant contributes its weighted mean patch error. Zero-total patch-weight illuminants are excluded. Zero-weight samples contribute neither residual nor target energy, although arrays still require valid shapes, finite values, and positive G. Scaling illuminant weights changes the data/L2 balance.

Training uses squared radians; reporting uses degrees. Unit-vector chord/atan2 residuals avoid the derivative singularity of arccos near an exact match. Signed linear RGB is supported. Zero vectors have no direction and are rejected. Pure angular loss does not constrain vector amplitude, so inspect RGB RMSE as well.

## API

```python
result = refine_ccm_model(
    initial_model=ccm_model,
    main_white_points=train_main_white_points,  # (N, 2)
    main_rgb=train_main_rgb,                    # (N, P, 3)
    sub_rgb=train_sub_rgb,                      # paired by illuminant and patch
    awb_model=awb_model,
    main_ccm=train_main_ccm,                    # (3,3) or (N,3,3)
    main_awb=train_main_awb,                    # optional
    sample_weight=illuminant_weights,           # optional (N,)
    patch_weight=patch_weights,                 # optional (P,) or (N,P)
    angular_weight=1.0,
    rgb_weight=1.0,
    l2=1e-6,
    clip=True,
    cond_max=1e4,
    max_nfev=250,
)
ccm_model = result.model
model_payload = ccm_model.to_dict()
training_report = result.report.to_dict()
```

All six initial surfaces must share degree, bounds, and valid coefficient shapes. Refinement keeps the middle matrix column `[0,1,0]ᵀ`.

## Safeguards and reporting

Singular or over-threshold trial matrices receive a finite penalty larger than the initial residual. Invalid initialization raises `ValueError`; nonconvergence, invalid results, or increased training objective raise `RuntimeError`. Keep the initialization for diagnosis.

Reports include active sample counts, loss weights, initial/final objective and weighted metrics, condition number, optimizer evaluations, and stop reason. Training weights affect these metrics; benchmark reports pool evaluation patches equally.

Training condition checks cover active training illuminants. Evaluation, extrapolation, fixed-point hardware, and application fallback remain separate checks.

## Reproduce the matrix loss comparison

```bash
awb-ccm-spectral --ccm-loss coefficient
awb-ccm-spectral --ccm-loss angular
awb-ccm-spectral --ccm-loss rgb
awb-ccm-spectral --ccm-loss hybrid --ccm-rgb-weight 1
```

These modes share model structure and data; they compare training objectives. The nonlinear extension has a separate [training guide](nonlinear_color_training.md). See [spectral evaluation](public_spectral_simulation.md) for held-out results and per-illuminant regressions.
