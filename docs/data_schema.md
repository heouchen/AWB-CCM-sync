# Calibration data and model contract

**English** | [简体中文](zh/data_schema.md) · [Documentation](README.md)

## Paired capture records

One record represents one camera, illuminant capture, and gray or color ROI. CSV, Parquet, JSONL, or a database can store it; field semantics must be consistent.

| Field | Required | Meaning |
| --- | --- | --- |
| `illuminant_id` | Yes | Capture identity shared across paired cameras. |
| `camera_id` | Yes | Primary/secondary camera or module identity. |
| `sample_type` | Yes | `grey` or `color_checker`. |
| `patch_id` | Yes | Stable ROI/patch identity shared across cameras. |
| `r`, `g`, `b` | Yes | Black-corrected, linear RGB statistics with consistent preprocessing. |
| `weight` | No | Optional calibration weight. |
| `source` | No | `real` or `virtual`. |
| `exposure_time_us` | No | Exposure for scale alignment and diagnostics. |
| `analog_gain`, `digital_gain` | No | Capture gain metadata. |
| `illuminant_label`, `cct` | No | Descriptive light/CCT tags; not a substitute for capture identity. |
| `data_version` | No | Dataset, spectral, preprocessing, or module version. |

All values used for training must be finite, and G must be positive. Pair the same patch IDs under the same capture illuminant. Remove saturated, underexposed, reflective, shadowed, invalid, or missing ROIs before building arrays.

White points are `(gray.r / gray.g, gray.b / gray.g)`. Patch chroma is `[r/g,1,b/g]`. The implementation accepts linear patch RGB and performs G normalization internally.

## Array interfaces

Here `N` is illuminant count and `P` is patch count.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `main_white_points`, `sub_white_points` | `(N,2)` | Paired primary/secondary gray white points. |
| `main_rgb`, `sub_rgb` | `(N,P,3)` | Paired linear RGB, with aligned illuminant and patch axes. |
| `main_ccm` | `(3,3)` or `(N,3,3)` | Shared or illuminant-specific actual primary CCM. |
| `main_awb` | `(3,3)` or `(N,3,3)` | Optional actual AWB; derived from white point if omitted. |
| `sample_weight` | `(N,)` | Optional illuminant weights for matrix refinement. |
| `patch_weight` | `(P,)` or `(N,P)` | Optional patch weights for matrix refinement. |

`AWBSyncModel.fit` uses paired white points. `fit_local_ccm_matrix` takes one illuminant's `(P,3)` RGB arrays. `CCMSyncModel.fit` uses secondary white points and `(N,3,3)` local matrices.

`refine_ccm_model` accepts illuminant/patch weights and retains the matrix model. `train_color_surfaces` consumes training arrays only and currently uses equal illuminant/patch contributions; it does not expose the matrix refinement weighting arguments. Neither API accepts external evaluation data for fitting.

## Export formats

| Model | Export | Restore |
| --- | --- | --- |
| AWB | Two polynomial payloads, each with degree, coefficients, and bounds. | `AWBSyncModel.from_dict()` |
| Matrix sync | Six polynomial payloads: `m11`, `m13`, `m21`, `m23`, `m31`, `m33`. | `CCMSyncModel.from_dict()` |
| Nonlinear sync | `model_type="conditional_color_surfaces"`, `version=1`, degrees, coefficients, centers/scales, and white-point bounds. | `ConditionalColorSyncModel.from_dict()` |

Each model implements `to_dict()` for JSON-compatible export. Matrix refinement preserves the existing matrix payload. Nonlinear export is a distinct model type requiring a per-pixel color stage.

An application export should associate model payloads with:

- Training data, module, preprocessing, and software versions.
- Training illuminants, patch identities, spectral sources, and exposure conventions.
- Loss/weight settings and optimizer or internal cross-validation report.
- Calibration ranges, runtime guards, and application fallback parameters.

The default benchmark JSON includes protocol, metrics, training parameters, and optimizer information. Its English method labels are presentation data; stable `method` IDs and model keys are language-independent. `--language zh` changes labels only.

## Runtime inputs

The matrix API accepts one current primary white point and `(3,3)` primary AWB/CCM, returning secondary white point, AWB, mapping, and CCM.

The nonlinear API additionally accepts secondary RGB `(...,3)` and returns synchronized linear output in the G-normalized convention. Uniform positive exposure scaling leaves normalized color unchanged. Preserve or recover brightness separately in an integration.

See [system design](algorithm_details.md) for matrix direction and [nonlinear training](nonlinear_color_training.md) for a complete export/runtime example.
