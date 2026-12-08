"""Offline method comparison on the existing spectral hold-out split."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.optimize import least_squares

from .metrics import _angular_residual, relative_rgb_rmse, rgb_angular_error
from .models import (
    AWBSyncModel,
    CCMSyncModel,
    awb_matrix_from_white_point,
    fit_local_ccm_matrix,
    normalize_rgb,
    solve_ccm2,
)
from .polynomial import polynomial_terms
from .spectral_simulation import (
    COLORCHECKER_NAME,
    MAIN_CAMERA_NAME,
    SUB_CAMERA_NAME,
    SpectralDataset,
    colour,
    generate_spectral_dataset,
)
from .training import refine_ccm_model
from .color_surfaces import _average_surfaces, _fit_surfaces, train_color_surfaces
from .localization import format_report_table, localize_report


@dataclass(frozen=True)
class OutputFit:
    coefficients: np.ndarray
    initial_loss: float
    final_loss: float
    nfev: int


def fit_output_mapping(
    features: np.ndarray,
    targets: np.ndarray,
    main_chain: np.ndarray,
    *,
    chroma: bool,
    l2: float,
    constant_index: int | None,
) -> OutputFit:
    """Fit sub-to-main RGB/chroma features using training outputs only."""
    if not np.isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be finite and non-negative.")
    lights, patches, terms = features.shape
    dimensions = 2 if chroma else 3
    # Recover the desired main-camera input for least-squares initialization.
    main_rgb = targets @ np.linalg.inv(main_chain)
    labels = main_rgb[..., [0, 2]] if chroma else main_rgb
    penalty = np.eye(terms)
    if constant_index is not None:
        penalty[constant_index, constant_index] = 0.0
    design = features.reshape(-1, terms)
    initial = np.linalg.lstsq(
        np.vstack([design, np.sqrt(l2) * penalty]),
        np.vstack([labels.reshape(-1, dimensions), np.zeros((terms, dimensions))]),
        rcond=None,
    )[0]
    target_scale = np.sqrt(np.mean(np.sum(targets**2, axis=-1)))

    def residual(flat: np.ndarray) -> np.ndarray:
        mapped = features @ flat.reshape(terms, dimensions)
        if chroma:
            mapped = np.stack(
                [mapped[..., 0], np.ones((lights, patches)), mapped[..., 1]], axis=-1
            )
        predicted = mapped @ main_chain
        return np.concatenate(
            [
                (_angular_residual(predicted, targets) / np.sqrt(patches)).ravel(),
                ((predicted - targets) / target_scale / np.sqrt(patches)).ravel(),
                (np.sqrt(l2) * penalty @ flat.reshape(terms, dimensions)).ravel(),
            ]
        )

    initial_residual = residual(initial.ravel())
    result = least_squares(
        residual,
        initial.ravel(),
        x_scale="jac",
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=250,
    )
    if not result.success:
        raise RuntimeError(f"Output mapping did not converge: {result.message}")
    if not np.all(np.isfinite(result.x)) or not np.all(np.isfinite(result.fun)):
        raise RuntimeError("Output mapping produced non-finite parameters or residuals.")
    final_loss = float(result.fun @ result.fun)
    initial_loss = float(initial_residual @ initial_residual)
    if final_loss > initial_loss + 1e-8 * max(1.0, initial_loss):
        raise RuntimeError("Output mapping increased the training loss.")
    return OutputFit(result.x.reshape(terms, dimensions), initial_loss, final_loss, result.nfev)


def inverse_distance_weights(
    training_points: np.ndarray,
    query_points: np.ndarray,
    *,
    neighbors: int = 4,
) -> np.ndarray:
    """Four-neighbor inverse squared distance in training-range-scaled white points."""
    if neighbors <= 0 or len(training_points) == 0:
        raise ValueError("Interpolation requires training points and positive neighbors.")
    low, high = training_points.min(axis=0), training_points.max(axis=0)
    span = np.where(high > low, high - low, 1.0)
    query = np.clip(query_points, low, high)
    distances = np.sum(((query[:, None, :] - training_points) / span) ** 2, axis=-1)
    weights = np.zeros_like(distances)
    for row, distance in enumerate(distances):
        exact = np.flatnonzero(distance <= 1e-24)
        if exact.size:
            weights[row, exact] = 1.0 / len(exact)
        else:
            nearest = np.argsort(distance, kind="stable")[:neighbors]
            inverse = 1.0 / distance[nearest]
            weights[row, nearest] = inverse / inverse.sum()
    return weights


def _normalized_batch(rgb: np.ndarray) -> np.ndarray:
    return normalize_rgb(rgb.reshape(-1, 3)).reshape(rgb.shape)


def _chroma_features(rgb: np.ndarray, degree: int) -> np.ndarray:
    return polynomial_terms(rgb[..., [0, 2]].reshape(-1, 2), degree).reshape(
        *rgb.shape[:2], -1
    )


def _root_features(rgb: np.ndarray) -> np.ndarray:
    if np.any(rgb < 0):
        raise ValueError("Root polynomial inputs must be non-negative.")
    return np.concatenate(
        [rgb, np.sqrt(rgb[..., [0, 1, 0]] * rgb[..., [1, 2, 2]])], axis=-1
    )


def _mapping_outputs(
    mappings: np.ndarray,
    sub_rgb: np.ndarray,
    sub_awb: np.ndarray,
    main_awb: np.ndarray,
    main_ccm: np.ndarray,
) -> np.ndarray:
    outputs = []
    for matrix, rgb, awb2, awb1 in zip(mappings, sub_rgb, sub_awb, main_awb):
        ccm2 = solve_ccm2(
            awb1, main_ccm, awb2, matrix, cond_max=1e6, regularization=1e-6
        )
        outputs.append(rgb @ awb2 @ ccm2)
    return np.asarray(outputs)


def _summarize(
    method: str,
    label: str,
    loss: str,
    parameters: int,
    predicted: np.ndarray,
    target: np.ndarray,
    illuminants: tuple[str, ...],
    training: dict[str, Any] | None = None,
) -> dict[str, Any]:
    angles = rgb_angular_error(predicted, target)
    return {
        "method": method,
        "label": label,
        "training_loss": loss,
        "color_parameters": parameters,
        "angle_mean_deg": float(angles.mean()),
        "angle_p95_deg": float(np.percentile(angles, 95)),
        "angle_max_deg": float(angles.max()),
        "relative_rgb_rmse": relative_rgb_rmse(predicted, target),
        "per_illuminant": [
            {
                "illuminant": name,
                "angle_mean_deg": float(angles[index].mean()),
                "angle_p95_deg": float(np.percentile(angles[index], 95)),
                "angle_max_deg": float(angles[index].max()),
                "relative_rgb_rmse": relative_rgb_rmse(predicted[index], target[index]),
            }
            for index, name in enumerate(illuminants)
        ],
        "training": training,
    }


def compare_dataset(
    dataset: SpectralDataset,
    *,
    l2: float = 1e-6,
    selection_policy: str = "mean",
) -> list[dict[str, Any]]:
    """Train every method on the training split, then evaluate the held-out RGBs."""
    awb = AWBSyncModel.fit(
        dataset.train_main_white_points, dataset.train_sub_white_points, degree=2, l2=l2
    )
    train_main = _normalized_batch(dataset.train_main_rgb)
    train_sub = _normalized_batch(dataset.train_sub_rgb)
    validation_main = _normalized_batch(dataset.validation_main_rgb)
    validation_sub = _normalized_batch(dataset.validation_sub_rgb)
    train_awb1 = awb_matrix_from_white_point(dataset.train_main_white_points)
    validation_awb1 = awb_matrix_from_white_point(dataset.validation_main_white_points)
    validation_points = awb.predict(dataset.validation_main_white_points, clip=True)
    validation_awb2 = awb_matrix_from_white_point(validation_points)
    train_chain = train_awb1 @ dataset.main_ccm
    validation_chain = validation_awb1 @ dataset.main_ccm
    train_targets = train_main @ train_chain
    validation_targets = validation_main @ validation_chain
    results = []

    def record(
        method: str,
        label: str,
        loss: str,
        parameters: int,
        predicted: np.ndarray,
        training: dict[str, Any] | None = None,
    ) -> None:
        results.append(
            _summarize(
                method, label, loss, parameters, predicted, validation_targets,
                dataset.validation_illuminants, training,
            )
        )

    record(
        "awb_only", "AWB only", "gray-patch least squares", 0,
        validation_sub @ validation_awb2 @ dataset.main_ccm,
    )

    # A general inverse 3x3 is equivalent to fitting a forward M, provided it
    # is invertible. Optimize the inverse directly to avoid inversion in training.
    fixed = fit_output_mapping(
        train_sub, train_targets, train_chain, chroma=False, l2=0.0, constant_index=None
    )
    if not np.isfinite(np.linalg.cond(fixed.coefficients)) or np.linalg.cond(fixed.coefficients) > 1e4:
        raise RuntimeError("Fixed 3x3 inverse mapping is ill-conditioned.")
    record(
        "fixed_matrix_9_hybrid", "Fixed 3x3 matrix M (9 parameters)", "hybrid", 9,
        _mapping_outputs(
            np.broadcast_to(np.linalg.inv(fixed.coefficients), (len(validation_points), 3, 3)),
            validation_sub, validation_awb2, validation_awb1, dataset.main_ccm,
        ),
        {**asdict(fixed), "coefficients": fixed.coefficients.tolist()},
    )

    local = np.stack([
        fit_local_ccm_matrix(main, sub, l2=l2)
        for main, sub in zip(dataset.train_main_rgb, dataset.train_sub_rgb)
    ])
    initial = CCMSyncModel.fit(dataset.train_sub_white_points, local, degree=2, l2=l2)
    global_matrix = fit_local_ccm_matrix(
        dataset.train_main_rgb.reshape(-1, 3), dataset.train_sub_rgb.reshape(-1, 3), l2=l2
    )
    constant = CCMSyncModel.fit(
        dataset.train_sub_white_points,
        np.broadcast_to(global_matrix, local.shape),
        degree=0,
        l2=l2,
    )
    for method, label, model, angular_weight, rgb_weight in (
        ("fixed_matrix_6_hybrid", "Fixed G-constrained M (6 parameters)", constant, 1.0, 1.0),
        ("proposed_hybrid", "White-point-conditioned matrix, hybrid", initial, 1.0, 1.0),
        ("proposed_angular", "White-point-conditioned matrix, angular", initial, 1.0, 0.0),
    ):
        refined = refine_ccm_model(
            model, dataset.train_main_white_points, dataset.train_main_rgb,
            dataset.train_sub_rgb, awb, dataset.main_ccm,
            angular_weight=angular_weight, rgb_weight=rgb_weight, l2=l2,
        )
        record(
            method, label, "hybrid" if rgb_weight else "angular",
            sum(len(surface.coefficients) for surface in refined.model.coefficients.values()),
            _mapping_outputs(
                refined.model.predict(validation_points, clip=True),
                validation_sub, validation_awb2, validation_awb1, dataset.main_ccm,
            ),
            {**refined.report.to_dict(), "model": refined.model.to_dict()},
        )
    record(
        "proposed_coefficient", "White-point-conditioned matrix, coefficient fit", "coefficient", 36,
        _mapping_outputs(
            initial.predict(validation_points, clip=True),
            validation_sub, validation_awb2, validation_awb1, dataset.main_ccm,
        ),
        {"model": initial.to_dict()},
    )

    interpolation = inverse_distance_weights(dataset.train_sub_white_points, validation_points)
    record(
        "local_matrix_idw", "Local matrices with 4-neighbor white-point interpolation", "local least squares", len(local) * 6,
        _mapping_outputs(
            np.einsum("ij,jkl->ikl", interpolation, local),
            validation_sub, validation_awb2, validation_awb1, dataset.main_ccm,
        ),
        {
            "neighbors": 4, "distance_power": 2,
            "white_points": dataset.train_sub_white_points.tolist(),
            "matrices": local.tolist(),
        },
    )

    for degree in (2, 3):
        fit = fit_output_mapping(
            _chroma_features(train_sub, degree), train_targets, train_chain,
            chroma=True, l2=l2, constant_index=0,
        )
        predicted = _chroma_features(validation_sub, degree) @ fit.coefficients
        predicted = np.stack([
            predicted[..., 0], np.ones(validation_sub.shape[:2]), predicted[..., 1]
        ], axis=-1)
        record(
            f"chroma_polynomial_{degree}_hybrid",
            f"Direct {'quadratic' if degree == 2 else 'cubic'} chroma polynomial", "hybrid",
            fit.coefficients.size, predicted @ validation_chain,
            {**asdict(fit), "coefficients": fit.coefficients.tolist()},
        )

    root = fit_output_mapping(
        _root_features(train_sub), train_targets, train_chain,
        chroma=False, l2=l2, constant_index=None,
    )
    record(
        "root_polynomial_2_hybrid", "Quadratic root polynomial (RPCC)", "hybrid", root.coefficients.size,
        (_root_features(validation_sub) @ root.coefficients) @ validation_chain,
        {**asdict(root), "coefficients": root.coefficients.tolist()},
    )
    previous = train_color_surfaces(
        dataset.train_main_white_points, dataset.train_sub_white_points,
        dataset.train_main_rgb, dataset.train_sub_rgb, dataset.main_ccm, awb_l2=l2,
        selection_policy="mean",
        analytic_jacobian=False,
    )
    record(
        "color_surfaces_mean_selection", "Previous nonlinear surfaces, finite differences",
        "angular + train-selected RGB weight", previous.model.coefficients.size,
        previous.model.predict(validation_sub, validation_points) @ validation_chain,
        {**previous.report, "model": previous.model.to_dict()},
    )
    optimized = train_color_surfaces(
        dataset.train_main_white_points, dataset.train_sub_white_points,
        dataset.train_main_rgb, dataset.train_sub_rgb, dataset.main_ccm, awb_l2=l2,
        selection_policy=selection_policy,
    )
    optimized_points = optimized.awb_model.predict(
        dataset.validation_main_white_points, clip=True
    )
    record(
        "proposed_color_surfaces", "Conditional nonlinear color surfaces",
        "angular/RGB loss; analytic Jacobian; " + selection_policy + " selection",
        optimized.model.coefficients.size,
        optimized.model.predict(validation_sub, optimized_points) @ validation_chain,
        {
            **optimized.report, "model": optimized.model.to_dict(),
            "awb_model": optimized.awb_model.to_dict(),
        },
    )
    # The ablation keeps every selected member's degree, regularization, RGB
    # weight and averaging; it removes only the white feature interactions.
    selected = optimized.report["selected"]
    ablations, optimizations = [], []
    for config in selected.get("members", [selected]):
        ablation, optimization = _fit_surfaces(
            train_main, train_sub,
            optimized.awb_model.predict(dataset.train_main_white_points, clip=True),
            train_chain, (config["color_degree"], 0, config["l2"]), config["rgb_weight"],
            config["tail_weight"], config["degree_penalty"],
        )
        ablations.append(ablation)
        optimizations.append(optimization)
    ablation = _average_surfaces(
        ablations, np.asarray(selected["weights"]) if "weights" in selected else None
    )
    record(
        "color_surfaces_without_white", "Matched color surfaces without white-point features", "matched degree/L2/RGB weight",
        ablation.coefficients.size,
        ablation.predict(validation_sub, optimized_points) @ validation_chain,
        {"optimization": optimizations, "source_configuration": selected, "model": ablation.to_dict()},
    )
    return results


def run_method_comparison(
    *, seed: int = 13, noise_std: float = 0.0005, l2: float = 1e-6, language: str = "en",
    selection_policy: str = "mean",
) -> dict[str, Any]:
    if language not in ("en", "zh"):
        raise ValueError("language must be 'en' or 'zh'.")
    if selection_policy not in ("mean", "balanced"):
        raise ValueError("selection_policy must be 'mean' or 'balanced'.")
    dataset = generate_spectral_dataset(seed=seed, noise_std=noise_std)
    report = {
        "protocol": {
            "seed": seed,
            "noise_std": noise_std,
            "l2": l2,
            "selection_policy": selection_policy,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "colour_science_version": colour.__version__,
            "main_camera": MAIN_CAMERA_NAME,
            "sub_camera": SUB_CAMERA_NAME,
            "colorchecker": COLORCHECKER_NAME,
            "train_illuminants": list(dataset.train_illuminants),
            "validation_illuminants": list(dataset.validation_illuminants),
            "patch_names": list(dataset.patch_names),
            "input_domain": "Per-patch G-normalized linear RGB; shared degree-2 AWB by default.",
            "target": "G-normalized main RGB @ main AWB @ shared main CCM.",
            "metric": "RGB angle in degrees, equally pooled over all held-out illuminants and patches.",
            "hybrid_loss": "Sum of per-illuminant mean angle^2 (radians) + RGB squared error / global target energy + coefficient L2.",
            "regularization": "Configured L2 on nonconstant polynomial coefficients and all RPCC coefficients; fixed matrix has only constant coefficients and no refinement L2.",
            "initialization": "Pixel feature models use sub-to-main least squares; constrained M uses main-to-sub least squares then final-output refinement; full 9-parameter M optimizes its inverse.",
            "interpolation": "Local least-squares constrained M, four nearest measured training sub white points, inverse squared distance scaled by training coordinate ranges; query uses shared AWB prediction clipped to training bounds.",
            "same_colorchecker": "Training and validation share 24 reflectances; only illuminants are held out.",
            "tuning": "Default mean policy preserves the original training-only selection and equal averaging with an analytic Jacobian. Experimental balanced policy scores mean + 0.15*tail10 + 0.03*worst-illuminant and tests degree-aware/tail losses plus convex ensemble weights on training folds. Default AWB is fixed at degree 2. The ablation removes only white features.",
            "mapping_direction": "Matrix M maps main to sub; pixel feature models map sub to main before main AWB/CCM.",
            "parameter_count": "Color mapping only; baselines have 12 AWB coefficients, optimized AWB coefficients follow its reported selected degree.",
        },
        "methods": compare_dataset(dataset, l2=l2, selection_policy=selection_policy),
    }
    return localize_report(report, language)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare cross-camera methods on the spectral hold-out split.")
    parser.add_argument("--seed", type=int, default=13, help="Capture noise seed (default: 13).")
    parser.add_argument("--noise-std", type=float, default=0.0005, help="Linear RGB noise standard deviation (default: 0.0005).")
    parser.add_argument("--l2", type=float, default=1e-6, help="Baseline regularization (default: 1e-6).")
    parser.add_argument("--language", choices=("en", "zh"), default="en", help="Method label language (default: en); IDs and parameters stay unchanged.")
    parser.add_argument("--format", choices=("json", "table"), default="json", help="Standard output format (default: json); saved reports always use JSON.")
    parser.add_argument("--selection-policy", choices=("mean", "balanced"), default="mean", help="Nonlinear selection policy (default: mean); balanced is an experimental tail-risk objective.")
    parser.add_argument("--output", type=Path, help="Save the complete JSON report to this path.")
    args = parser.parse_args(argv)
    report = run_method_comparison(
        seed=args.seed, noise_std=args.noise_std, l2=args.l2, language=args.language,
        selection_policy=args.selection_policy,
    )
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(format_report_table(report) if args.format == "table" else encoded)
    return 0
