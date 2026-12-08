# Public spectral evaluation

**English** | [简体中文](zh/public_spectral_simulation.md) · [Documentation](README.md)

## Spectral inputs

The simulator uses spectra bundled with `colour-science`; no runtime dataset download is required.

| Input | Source used by the implementation |
| --- | --- |
| Illuminant SPD | `colour.SDS_ILLUMINANTS` |
| Reflectances | `colour.SDS_COLOURCHECKERS["BabelColor Average"]` |
| Primary sensitivity | `Nikon 5100 (NPL)` |
| Secondary sensitivity | `Sigma SDMerill (NPL)` |
| Wavelength sampling | 400–700 nm, 10 nm steps |

Camera sensitivities come from `colour.MSDS_CAMERA_SENSITIVITIES`. Spectra are aligned to the shared sampling grid, and small negative interpolation values are clipped to zero.

## Capture model

For illuminant `l`, patch `c`, camera `i`, and channel `q`:

```math
X_{i,c,l,q}=\sum_\lambda E_l(\lambda)\rho_c(\lambda)S_{i,q}(\lambda)\Delta\lambda.
```

Each capture is exposure-normalized by the G channel of `neutral 8 (.23 D)`. Configurable independent Gaussian noise is added, with a positive lower bound. Training/evaluation then normalize each patch by its own G to measure chroma and final color alignment.

## Split

The fixed evaluation illuminants are:

```text
D55, D75, FL4, FL10, LED-B2, LED-V1, HP3, ISO 7589 Photoflood
```

The remaining 51 bundled illuminants train the models under the recorded `colour-science 0.4.7` environment. Training and evaluation share 24 reflectances. Default seed is `13`, noise standard deviation `0.0005`, matrix/AWB degree `2`, and baseline L2 `1e-6`. Reports record library versions and explicit illuminant names.

## Commands

```bash
# Matrix path, including coefficient baseline.
awb-ccm-spectral --ccm-loss hybrid

# Full comparison, including internally selected nonlinear surfaces.
awb-ccm-compare --seed 13 --output reports/method_comparison.json

# Synthetic recovery with known model structure.
awb-ccm-synthetic
```

Repository equivalents are `scripts/run_spectral_simulation.py`, `scripts/compare_methods.py`, and `scripts/run_simulation.py`. Matrix modes are `coefficient`, `angular`, `rgb`, and `hybrid`; `--ccm-rgb-weight` controls the RGB term.

## Metrics

| Report fields | Definition |
| --- | --- |
| `awb_*_error` | Euclidean error in paired white-point ratios. |
| `awb_*_angle_deg` | Angle of full `[r/g,1,b/g]` white-point vectors. |
| `chroma_rmse_*` | RMSE after G normalization. |
| `color_rmse_*`, `relative_rgb_rmse` | RGB RMSE divided by global target RMS. |
| `color_angle_*`, `angle_*_deg` | Final signed linear RGB direction error in degrees. |
| `max_condition_number` | Matrix path's maximum evaluated condition number. |
| `per_illuminant`, `per_patch_*` | Light/patch breakdown when provided by the entrypoint. |

Cross-method angles are pooled equally over 192 evaluation patches; P95 is computed over all errors, not averaged from per-light P95 values. Zero vectors have undefined direction and are rejected.

Matrix loss results at seed 13:

| Objective | Mean angle | P95 angle | Relative RGB RMSE |
| --- | ---: | ---: | ---: |
| Coefficient least squares | 7.0811° | 21.1393° | 0.17780 |
| Angular | 4.3672° | 9.2341° | 0.21835 |
| RGB | 5.5184° | 13.0807° | 0.15592 |
| Hybrid | 5.0133° | 10.6219° | 0.16323 |

Hybrid reduces overall error but regresses FL10 RGB RMSE from `0.13619` to `0.16470`. The nonlinear method reaches mean `2.5096°`, P95 `6.3343°`, and relative RGB RMSE `0.08575`; see the [full comparison](method_comparison.md).

## Evaluation scope

This is diffuse-reflectance spectral simulation using two public camera sensitivities. It does not model a target phone module, lens shading, flare, IR leakage, spatial mixed light, capture timing, quantization, gamut clipping, or tone mapping. Gaussian noise is a perturbation, not a calibrated sensor noise model.

The current comparison measures held-out illumination on familiar materials. The retained evaluation split has been inspected during development; a deployment claim needs fresh target-module data and independently reserved materials/capture batches. RGB angle is not perceptual ΔE and does not evaluate brightness or temporal switching stability.
