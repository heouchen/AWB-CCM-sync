# AWB · CCM Sync

**English** | [简体中文](README.zh-CN.md)

**White balance and color alignment for multi-camera imaging.**

**2.5096° mean validation angle · 49.0% lower than a fixed `3 × 3` matrix · 8.6% lower than a cubic polynomial.**

[Accuracy comparison](#validation-results) · [Quick start](#quick-start) · [Documentation](docs/README.md)

## Validation results

Public spectral simulation: **51 training illuminants · 8 held-out illuminants · 24 patches**. Shared AWB, G-normalized linear RGB, `seed=13`, noise standard deviation `0.0005`; lower is better.

| Method | Mean angle ↓ | P95 angle ↓ | Relative RGB RMSE ↓ |
| --- | ---: | ---: | ---: |
| **This project: conditional nonlinear color surfaces** | **2.5096°** | 6.3343° | **0.08575** |
| Direct cubic chroma polynomial | 2.7452° | **5.6401°** | 0.09540 |
| Direct quadratic chroma polynomial | 3.1740° | 6.3757° | 0.10819 |
| Root polynomial, RPCC | 3.2744° | 6.4610° | 0.11753 |
| Fixed `3 × 3` matrix, 9 parameters | 4.9187° | 11.6504° | 0.18737 |
| White-point-conditioned matrix, hybrid loss | 5.0133° | 10.6219° | 0.16323 |
| Local matrices + white-point interpolation | 6.9282° | 20.6140° | 0.17288 |

The nonlinear model has the lowest mean angle and RGB RMSE in this comparison. Versus the cubic baseline, mean angle falls **8.6%** and RGB RMSE falls **10.1%**; the cubic baseline retains the lower P95. Versus the conditioned matrix path, mean angle falls **49.9%**.

Results reflect held-out illumination on the same ColorChecker reflectances, not measurements of a target production module. Baselines use fixed settings; nonlinear degrees, regularization, and RGB weights are selected inside the training set. Parameter budgets differ.

[Full comparison and protocol](docs/method_comparison.md) · [JSON report](reports/method_comparison.json) · [Seed 7](reports/method_comparison_seed7.json) · [Seed 29](reports/method_comparison_seed29.json)

## Runtime paths

![Cross-camera color synchronization](assets/readme-banner.svg)

A Python reference implementation that aligns a secondary camera with the primary camera's current AWB and CCM, from calibration and offline training to reproducible evaluation:

- **Matrix sync:** white-point-conditioned `3 × 3` mappings, with range clipping, condition checks, and CCM fallback.
- **Nonlinear color sync:** two white-point-conditioned color surfaces, trained with analytic derivatives and evaluated in bounded pixel batches. Requires a per-pixel processing stage.

A local three-run profile measured **33.1% less training time** and **83.9% lower tracked inference memory** with 921,600 pixels and `chunk_size=65536`, preserving the existing selection and precision. See [measurements and reproduction](docs/nonlinear_color_training.md#performance-and-experimental-selection).

## Quick start

Python **3.10+**, from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"

# Reproduce the accuracy comparison.
awb-ccm-compare --format table --output reports/method_comparison.json

# Exercise the matrix path and run regression tests.
awb-ccm-spectral --ccm-loss hybrid
python -m pytest -q
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. Repository scripts remain available, including `python scripts/compare_methods.py`.

## Documentation

| Guide | Contents |
| --- | --- |
| [System design](docs/algorithm_details.md) | Data domains, matrix direction, both runtime paths, and integration. |
| [Nonlinear training](docs/nonlinear_color_training.md) | Model selection, runtime API, and a complete example. |
| [Matrix refinement](docs/angular_loss_training.md) | Angular/RGB losses, weighting, and optimizer safeguards. |
| [Data contract](docs/data_schema.md) | Paired calibration inputs and versioned model export. |
| [Spectral evaluation](docs/public_spectral_simulation.md) | Sources, held-out illuminants, metrics, and scope. |

English is the default for documentation and reports. Use `awb-ccm-compare --language zh --format table` for a Chinese summary, or open the [中文文档](docs/zh/README.md). Language selection preserves method IDs, numeric metrics, and model parameters.
