# Technical documentation

**English** | [简体中文](zh/README.md) · [Project home](../README.md)

AWB · CCM Sync aligns a secondary camera with a primary camera reference in linear color space. Start with the system design, choose the runtime path supported by your imaging pipeline, then follow its training and evaluation guide.

| Guide | Purpose |
| --- | --- |
| [System design](algorithm_details.md) | Scope, conventions, architecture, and integration sequence. |
| [Nonlinear training](nonlinear_color_training.md) | Conditional color surfaces, training-only selection, and runnable API example. |
| [Matrix refinement](angular_loss_training.md) | Six coefficient surfaces, weighted angular/RGB objective, and safeguards. |
| [Data contract](data_schema.md) | Calibration fields, array shapes, and export formats. |
| [Method comparison](method_comparison.md) | All measured baselines, complete results, ablation, and reproducibility. |
| [Spectral evaluation](public_spectral_simulation.md) | Public spectra, response generation, held-out illuminants, and limitations. |

The matrix path updates AWB/CCM parameters. The nonlinear path evaluates per-pixel color polynomials; it requires a corresponding processing stage. Both use G-normalized input and therefore require separate exposure alignment.

Source modules live in [`src/awb_ccm_sync`](../src/awb_ccm_sync). Reports include configuration, fitted parameters, optimizer status, and per-illuminant metrics. The English and [Chinese documentation](zh/README.md) share the same API names and evaluation values.
