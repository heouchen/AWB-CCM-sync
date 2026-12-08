# Conditional nonlinear color surfaces

**English** | [简体中文](zh/nonlinear_color_training.md) · [Documentation](README.md)

## Model

`ConditionalColorSyncModel` learns two surfaces that map secondary pixel chroma and secondary white point to primary chroma. It extends the matrix path with color nonlinearity while retaining the primary AWB/CCM as the output reference.

```text
q = ((secondary r/g, secondary b/g) - color_center) / color_scale
p = (AWBSync(primary_white_point) - white_center) / white_scale
features = polynomial(q, color_degree) ⊗ polynomial(p, white_degree)
(primary r/g, primary b/g) = features @ coefficients
output = [primary r/g, 1, primary b/g] @ primary_awb @ primary_ccm
```

Features are ordered color-major. Centers and scales come only from the data fitted in the current training fold. `predict()` returns G-normalized primary-domain RGB. `effective_coefficients()` collapses the white-point basis once per update; the per-pixel stage then evaluates two color polynomials.

The original fixed-column matrix has an affine chroma relationship at a fixed illuminant. Its default training mean angle is about `5.1511°`, compared with `5.0133°` on held-out illuminants. That pattern suggests an expression limit rather than a large train/test gap. Extra white-point terms alone do not introduce color curvature.

## Selection and training

`train_color_surfaces` accepts training data only. It creates three training-illuminant folds with `selection_seed=2026`. AWB, feature normalization, and color coefficients are independently fitted within each fold.

| Setting | Default candidates |
| --- | --- |
| `(color_degree, white_degree)` | `(2,1)`, `(3,0)`, `(3,1)`, `(3,2)`, `(4,0)`, `(4,1)`, `(4,2)`, `(5,1)` |
| Coefficient L2 | `0.001`, `0.01`, `0.1` |
| Angular weight | `1` |
| RGB weight | `0`, `0.1`, `1` |
| AWB degree / L2 | `2` / `1e-6` |

Least squares initializes chroma coefficients. Refinement minimizes per-illuminant mean squared angle in radians, relative RGB squared error using fixed global training target energy, and L2 on nonconstant coefficients. The default supplies analytic derivatives for all residual terms. Pure angular fitting still uses a G=1 output structure.

Selection minimizes pooled internal mean angle; P95 breaks ties. An equal-weight average of the best three distinct degree families is an additional candidate and is adopted only if its internal mean is lower. Selected members are refit on all training illuminants and merged into a common polynomial basis. The report records every candidate, fold, selected member, optimizer status, and failure.

For spectral `seed=13`, the selected members are `(5,1,0.001,0.1)`, `(4,2,0.01,1)`, and `(4,1,0.01,0.1)`, ordered as color degree, white degree, L2, RGB weight. Internal mean angle is approximately `2.5227°`.

The merged model has 252 stored color coefficients. Only 216 basis coefficients can be nonzero because unused higher-degree interactions are padded with zero. After white-point collapse, it has 42 effective color coefficients. Shared AWB adds 12 coefficients. This is a different parameter and runtime budget from the cubic baseline.

## Complete example

Run after installing the project:

```python
import json
import numpy as np

from awb_ccm_sync import (
    ConditionalColorSyncModel,
    awb_matrix_from_white_point,
    sync_color_runtime,
    train_color_surfaces,
)
from awb_ccm_sync.spectral_simulation import generate_spectral_dataset

data = generate_spectral_dataset(noise_std=0.0005, seed=13)
trained = train_color_surfaces(
    main_white_points=data.train_main_white_points,
    sub_white_points=data.train_sub_white_points,
    main_rgb=data.train_main_rgb,
    sub_rgb=data.train_sub_rgb,
    main_ccm=data.main_ccm,
)

point = data.validation_main_white_points[0]
output = sync_color_runtime(
    main_white_point=point,
    main_awb=awb_matrix_from_white_point(point),
    main_ccm=data.main_ccm,
    sub_rgb=data.validation_sub_rgb[0],
    awb_model=trained.awb_model,
    color_model=trained.model,
    chunk_size=65536,  # Maximum pixels per shared-white-point feature batch.
)

payload = {
    "awb_sync": trained.awb_model.to_dict(),
    "color_sync": trained.model.to_dict(),
    "training": trained.report,
}
encoded = json.dumps(payload, allow_nan=False)
restored = ConditionalColorSyncModel.from_dict(json.loads(encoded)["color_sync"])
sub_point = trained.awb_model.predict(point, clip=True)
np.testing.assert_allclose(
    restored.predict(data.validation_sub_rgb[0], sub_point),
    trained.model.predict(data.validation_sub_rgb[0], sub_point),
)
print(output.shape)  # (24, 3)
```

For actual calibration, supply paired linear RGB and gray white points from the same illuminants. Optional `main_awb` and `main_ccm` accept shared `(3,3)` or per-illuminant `(N,3,3)` matrices. Use the actual primary chain; omitted AWB is derived from its gray white point.

## Performance and experimental selection

The default retains mean-angle selection and equal model averaging. `analytic_jacobian=False` reproduces the previous numerical derivative path for profiling. Reports include Jacobian type, optimizer evaluations, and actual residual calls; SciPy's `nfev` alone does not count every numerical derivative probe.

For a shared white point, `predict(..., chunk_size=65536)` collapses white features once and evaluates at most 65,536 pixels per color feature batch. It accepts image-shaped arrays and preserves their shape. The output array still scales with image size; temporary color features scale with chunk size. Per-illuminant calibration batches retain vectorized evaluation. `sync_color_runtime` forwards the same keyword.

Reproduce full training timings and inference allocation peaks:

```bash
python scripts/profile_color_surfaces.py --repeats 3 --output reports/optimization_profile.json
```

The [saved profile](../reports/optimization_profile.json) compares identical mean-selection configurations and single-batch versus chunked inference on 921,600 contiguous float64 pixels. Timings are local measurements; memory is the `tracemalloc` peak for output and temporaries, excluding preallocated input, rather than process RSS.

| Local measurement, 3 runs | Previous computation | Optimized computation |
| --- | ---: | ---: |
| Full training median | 18.600 s | 12.442 s |
| Final refit residual calls | 1,998 | 18 |
| Inference median, 921,600 pixels | 166.4 ms | 99.5 ms |
| Tracked inference peak | 344.5 MiB | 55.6 MiB |

Complete training time fell by 33.1%; tracked inference peak fell by 83.9%. Chunked and single-batch outputs matched exactly in this profile. Mean and P95 angle differences between derivative paths were below 0.00001°. Tune chunk size for the target hardware and workload; these timing improvements are observations from this environment.

`selection_policy="balanced"` is an experimental option. It scores internal mean + 0.15 × worst-10% mean + 0.03 × worst-illuminant mean, screens degree-weighted L2, tests a fourth-power angular term scaled by a fixed 5°, and fits convex ensemble weights. It uses training folds only. The CLI exposes `--selection-policy balanced`. AWB defaults to degree 2; `awb_degrees=(2,3,4)` enables training-only AWB selection in the Python API.

These precision experiments were not adopted as defaults: degree-2 AWB with balanced selection yielded about 2.5114° mean, 6.2728° P95 and 0.08683 RGB RMSE on the inspected seed-13 split. P95 improved slightly, but mean angle and RGB error worsened. See the [experimental report](../reports/experimental_balanced.json). This round delivers training and memory improvements while retaining the prior precision configuration.

## Results and boundaries

| Spectral seed 13 | Matrix hybrid | Cubic baseline | Conditional surfaces |
| --- | ---: | ---: | ---: |
| Mean angle | 5.0133° | 2.7452° | **2.5096°** |
| P95 angle | 10.6219° | **5.6401°** | 6.3343° |
| Maximum angle | 15.5488° | **11.0777°** | 11.3503° |
| Relative RGB RMSE | 0.16323 | 0.09540 | **0.08575** |

Mean angle and RGB RMSE improve; P95 and maximum do not outperform the cubic baseline. The improvement holds in mean angle for seeds 7, 13, and 29. A matched-member ablation removes only white-point interactions; see the [complete comparison](method_comparison.md).

Inference requires per-pixel color processing. G normalization does not preserve sample brightness; align exposure separately. White-point bounds are exported, but the nonlinear features are not silently clipped. Validate extrapolation and define application fallback behavior.

The experiment holds out illumination, not material: training and evaluation use the same 24 reflectances. It does not establish performance on new materials, mixed light, the target module, hardware quantization, or perceptual color difference.

## Export and checks

Export uses `model_type="conditional_color_surfaces"`, `version=1`, degrees, coefficients, centers, scales, and white-point bounds. `from_dict()` validates type/version, shape, finite values, positive scales, and ordered bounds. This is separate from the six-surface `CCMSyncModel` format.

Tests cover known nonlinear recovery, exposure invariance, runtime order, export, convex model averaging, complete analytic derivatives against finite differences, chunk equivalence and feature batch bounds, invalid parameters, and optimizer failure. Cross-method tests verify that external evaluation RGB cannot change training parameters and that the default preserves the previous precision.
