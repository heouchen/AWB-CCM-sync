# Cross-camera method comparison

**English** | [简体中文](zh/method_comparison.md) · [Documentation](README.md)

## Protocol

All methods use identical generated data, primary output reference, and primary-to-secondary AWB prediction. The fixed split has 51 training illuminants and 8 held-out illuminants with 24 patches per light. Default settings are `seed=13`, noise standard deviation `0.0005`, and baseline L2 `1e-6`.

Inputs are per-patch G-normalized linear RGB. The reference is `primary_rgb @ primary_awb @ primary_ccm`. Each method produces final output in that same convention. Mean, P95, maximum angle, and relative RGB RMSE pool all 192 held-out patches equally.

The matrix and direct polynomial baselines use fixed settings. Nonlinear surfaces select degrees, L2, RGB weight, and optional averaging within three training-illuminant folds. Each fold refits AWB and feature normalization. External evaluation arrays do not enter fitting or candidate scoring.

The nonlinear method has a different parameter budget and tuning procedure; this is a comparison of implemented systems, not an equal-budget model study. Training/evaluation share ColorChecker reflectances. The retained evaluation split was inspected during development, so treat these as development results rather than an untouched production test.

## Measured results

| Method | Color parameters | Mean angle ↓ | P95 ↓ | Maximum ↓ | Relative RGB RMSE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| AWB only | 0 | 12.5054° | 25.9041° | 29.5640° | 0.41279 |
| Fixed matrix M | 9 | 4.9187° | 11.6504° | 20.4148° | 0.18737 |
| Fixed G-constrained M | 6 | 5.2286° | 11.8273° | 21.6122° | 0.18589 |
| Local M + white-point interpolation | 306 | 6.9282° | 20.6140° | 37.1269° | 0.17288 |
| Quadratic chroma polynomial | 12 | 3.1740° | 6.3757° | 11.8804° | 0.10819 |
| Cubic chroma polynomial | 20 | 2.7452° | **5.6401°** | **11.0777°** | 0.09540 |
| Quadratic root polynomial | 18 | 3.2744° | 6.4610° | 15.5330° | 0.11753 |
| Conditional matrix, coefficient fit | 36 | 7.0811° | 21.1393° | 35.6451° | 0.17780 |
| Conditional matrix, hybrid | 36 | 5.0133° | 10.6219° | 15.5488° | 0.16323 |
| Conditional matrix, angular | 36 | 4.3672° | 9.2341° | 12.0658° | 0.21835 |
| Previous nonlinear surfaces, finite differences | 252 stored | 2.5096° | 6.3343° | 11.3503° | 0.08575 |
| **Conditional nonlinear surfaces** | 252 stored | **2.5096°** | 6.3343° | 11.3503° | **0.08575** |
| Matched surfaces without white features | 42 | 2.6262° | 5.6672° | 11.1878° | 0.09093 |

Counts exclude the shared 12 AWB coefficients and model metadata. Conditional surfaces merge members into a padded basis; white-point collapse yields 42 effective color coefficients per frame.

The nonlinear method improves mean angle and RGB RMSE. The cubic baseline has lower P95 and maximum errors. Removing white features increases the matched model's mean angle, demonstrating a contribution beyond color degree alone.

The current nonlinear path uses analytic derivatives and bounded inference batches. It preserves the previous mean-only selection and validation precision; differences in this comparison are below 0.00001° for mean and P95. The historical row isolates derivative computation. See [performance and experimental selection](nonlinear_color_training.md#performance-and-experimental-selection).

| Seed | Conditional matrix mean | Cubic mean | Nonlinear surfaces mean |
| --- | ---: | ---: | ---: |
| 7 | 4.9668° | 2.7256° | **2.5251°** |
| 13 | 5.0133° | 2.7452° | **2.5096°** |
| 29 | 5.0066° | 2.7389° | **2.5298°** |

## Method definitions

| Stable method ID | Fit and runtime behavior |
| --- | --- |
| `awb_only` | Gray-patch AWB fit; secondary uses primary CCM. |
| `fixed_matrix_9_hybrid` | Fit inverse `N` from secondary to primary RGB, refine final output, then use `M=inv(N)` in the standard CCM solve. |
| `fixed_matrix_6_hybrid` | Fixed middle column `[0,1,0]ᵀ`; zero-degree coefficient surfaces with final-output hybrid refinement. |
| `local_matrix_idw` | Local six-parameter least-squares matrices; interpolate four nearest training white points using inverse squared distance. |
| `chroma_polynomial_2_hybrid` | Secondary `(r/g,b/g)` basis `[1,u,v,u²,uv,v²]` predicts primary chroma. |
| `chroma_polynomial_3_hybrid` | Full cubic two-variable color basis predicts primary chroma. |
| `root_polynomial_2_hybrid` | Secondary `[R,G,B,√(RG),√(GB),√(RB)]` predicts primary RGB. |
| `proposed_coefficient` | Local matrices followed by degree-two white-point coefficient fitting. |
| `proposed_hybrid` | Same matrix structure, refined with final angular and global relative RGB losses. |
| `proposed_angular` | Same matrix structure, refined with angular loss only. |
| `color_surfaces_mean_selection` | Previous nonlinear model selection and equal averaging with numerical derivatives. |
| `proposed_color_surfaces` | Same default mean selection, analytic derivatives and chunked pixel inference; balanced selection is opt-in. |
| `color_surfaces_without_white` | Selected members retain color degrees, L2, RGB weights, and averaging; remove only white-point interactions. |

M always maps primary to secondary. Pixel models directly map secondary to primary, then apply primary AWB/CCM. For invertible M, both directions correspond to `secondary_rgb @ inv(M) @ primary_awb @ primary_ccm`.

Local interpolation uses predicted secondary white point, clipped to training bounds. Distances are scaled by each coordinate's training range. Exact anchor matches use the anchor. Models do not consume the actual secondary white point or primary color patches from evaluation.

Fixed, direct polynomial, and matrix-hybrid baselines optimize the same final-output hybrid data terms. Direct polynomials penalize nonconstant terms; RPCC penalizes all coefficients. Fixed matrix refinement has no L2 on its constant matrix. Local interpolation uses local least squares. The nonlinear model's RGB weight and regularization come from internal selection; see [training details](nonlinear_color_training.md).

## Reproduce and inspect

```bash
awb-ccm-compare --seed 13 --format table --output reports/method_comparison.json
awb-ccm-compare --seed 7 --output reports/method_comparison_seed7.json
awb-ccm-compare --seed 29 --output reports/method_comparison_seed29.json

# Chinese display labels; method IDs, metrics, and parameters remain stable.
awb-ccm-compare --language zh --format table

# Experimental precision policy; keep its report separate from defaults.
awb-ccm-compare --selection-policy balanced --output reports/experimental_balanced.json
```

Alternatively use `python scripts/compare_methods.py`. `--format table` displays methods ranked by mean angle; `--output` always saves the complete JSON. The JSON includes versions, split, configurations, model parameters, optimizer status, internal selection, and per-illuminant errors.

[Seed 13 report](../reports/method_comparison.json) · [Seed 7 report](../reports/method_comparison_seed7.json) · [Seed 29 report](../reports/method_comparison_seed29.json)

Regression checks cover known-mapping recovery, matrix direction, anchor interpolation, export/runtime consistency, and the isolation of training from external evaluation RGB.
