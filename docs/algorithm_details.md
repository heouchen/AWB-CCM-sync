# Cross-camera color synchronization: system design

**English** | [简体中文](zh/algorithm_details.md) · [Documentation](README.md)

## Objective and scope

Align a secondary camera's color with the primary camera's current white balance and color correction. Different sensor responses and optical stacks produce different RGB values for the same scene; a common AWB gain alone does not align colored objects.

This repository is a Python calibration and evaluation reference. It provides a matrix path for AWB/CCM pipelines and a nonlinear path for pipelines with a per-pixel color processing stage. The nonlinear path has the lowest measured mean angular error in the current spectral comparison, while the cubic baseline has a lower P95.

## Color conventions

| Quantity | Convention |
| --- | --- |
| `x1`, `x2` | Primary/secondary linear RGB row vectors. |
| `p1`, `p2` | Gray-patch white points `(r/g, b/g)`. |
| `x̃` | Per-patch G-normalized RGB `[r/g, 1, b/g]`. |
| `A1`, `A2` | AWB matrices, applied on the right. |
| `C1`, `C2` | CCMs, applied after AWB. |
| `M(p2)` | Primary-to-secondary mapping in G-normalized color space. |

The output convention is `y = x @ AWB @ CCM`. For a white point `(u,v)`, `AWB = diag(1/u, 1, 1/v)`. Column-vector implementations must transpose both matrices and their order consistently.

Inputs must be black-level corrected, linear, finite, and have positive G. Align channel order and preprocessing such as lens shading correction between cameras. G normalization removes each sample's intensity scale; synchronization in this project does not replace exposure matching.

## Shared white-point mapping

Paired gray patches train `AWBSyncModel`: two bivariate polynomials predict secondary `r/g` and `b/g` from the primary white point. The degree-two basis is `[1,u,v,u²,uv,v²]`. The model exports coefficients and coordinate bounds and supports input range clipping.

## Matrix path

1. Fit one local matrix `M_j` from paired color patches under each training illuminant.
2. Fit six matrix coefficients as polynomial functions of the secondary white point.
3. Refine them against final primary/secondary output using angular and relative RGB losses.
4. At runtime, predict `p2`, construct `A2` and `M(p2)`, and solve for `C2`.

```math
\widetilde{x}_2 \approx \widetilde{x}_1 M(p_2), \qquad
M(p_2)=
\begin{bmatrix}
h_{11} & 0 & h_{13}\\
h_{21} & 1 & h_{23}\\
h_{31} & 0 & h_{33}
\end{bmatrix}.
```

The desired relationship is `x̃1 @ A1 @ C1 ≈ x̃2 @ A2 @ C2`, giving:

```python
ccm2 = np.linalg.solve(mapping @ sub_awb, main_awb @ main_ccm)
```

`sync_runtime` uses model bounds and delegates condition-number checks, regularized solve, or supplied fallback CCM to `solve_ccm2`. The fixed middle column preserves G normalization. At a fixed illuminant, this structure expresses an affine chroma mapping; increasing white-point degree does not add per-color nonlinearity.

The six degree-two CCM surfaces contain 36 coefficients. Shared degree-two AWB contributes another 12. The matrix structure illustration is available [here](../assets/ccm_sync_matrix_slice.png). See [matrix refinement](angular_loss_training.md) for the weighted objective.

## Nonlinear path

Two surfaces learn secondary-to-primary chroma directly, using both pixel chroma and predicted secondary white point. Their feature basis is a tensor product of standardized color and white-point polynomials.

```text
secondary chroma + predicted secondary white point
    → conditional color surfaces
    → [primary r/g, 1, primary b/g]
    → current primary AWB and CCM
```

`train_color_surfaces` selects degrees, L2, RGB weight, and optional model averaging inside training-illuminant folds. AWB and feature normalization are refit within each fold. Selected models are refit on all training data and merged into one coefficient array.

`effective_coefficients()` collapses white-point dependence when the white point updates. `sync_color_runtime` evaluates color polynomials per pixel and applies the current primary AWB/CCM. This output cannot generally be represented by one global CCM. See [nonlinear training](nonlinear_color_training.md) for a runnable example and export contract.

## Calibration and integration

1. Collect paired primary/secondary gray and color patches under representative illuminants. Record exposure, gains, preprocessing, and module versions.
2. Remove saturation, underexposure, reflections, invalid ROIs, and mismatched pairs. Use the [data contract](data_schema.md).
3. Reserve illuminants and capture batches for independent evaluation. Choose hyperparameters inside training data.
4. Train the path your ISP can execute. Use actual primary AWB/CCM for each training condition.
5. Evaluate mean, P95, maximum and per-illuminant errors; inspect gray, skin-tone, and saturated patches. Check RGB amplitude alongside angular error.
6. Export models, training reports, versions, ranges, and application fallback settings. Verify quantization, frame alignment, and temporal stability on hardware.

Public spectral responses can extend coverage but do not replace target-module data. Their forward model integrates illuminant SPD × reflectance × sensor sensitivity; see [spectral evaluation](public_spectral_simulation.md).

## Operational limits

White point does not uniquely determine illumination spectrum. Narrow-band LEDs, mixed light, and similar-white-point spectra may require additional illumination features or independent branches. Scene confidence is an application-level decision.

The matrix path offers explicit clipping and solve guards. The nonlinear model exports white-point bounds but does not silently clip color features; applications must validate calibration coverage and implement an appropriate fallback. High-degree extrapolation needs independent testing.

Match primary and secondary exposure/AWB/CCM effective frames and smooth updates where appropriate. Linear RGB angle is not perceptual color difference. Evaluate display-space color, brightness, gamut clipping, and switching video in the actual pipeline.
