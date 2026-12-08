"""Train-only model selection for white-point-conditioned nonlinear color sync."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .metrics import _angular_jacobian, _angular_residual, rgb_angular_error, white_point_angular_error
from .models import (
    AWBSyncModel,
    _as_matrix3,
    _as_white_points,
    awb_matrix_from_white_point,
    normalize_rgb,
)
from .polynomial import polynomial_terms
from .training import _matrix_batch

# This grid is fixed before evaluating external test illuminants.
DEFAULT_CANDIDATES = tuple(
    (degree, white_degree, l2)
    for degree, white_degree in ((2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (5, 1))
    for l2 in (1e-3, 1e-2, 1e-1)
)


@dataclass(frozen=True)
class ConditionalColorSyncModel:
    """Two color surfaces mapping sub-camera chroma and white point to main chroma."""

    color_degree: int
    white_degree: int
    coefficients: np.ndarray
    color_center: np.ndarray
    color_scale: np.ndarray
    white_center: np.ndarray
    white_scale: np.ndarray
    white_min: np.ndarray
    white_max: np.ndarray

    def features(self, rgb: np.ndarray, white_points: np.ndarray) -> np.ndarray:
        array = np.asarray(rgb, dtype=float)
        if array.ndim < 1 or array.shape[-1] != 3:
            raise ValueError("RGB must have shape (..., 3).")
        chroma = normalize_rgb(array.reshape(-1, 3))[:, [0, 2]].reshape(*array.shape[:-1], 2)
        points, single = _as_white_points(white_points)
        if single:
            points = np.broadcast_to(points[0], chroma.shape)
        elif chroma.ndim == 3 and len(points) == chroma.shape[0]:
            points = np.broadcast_to(points[:, None, :], chroma.shape)
        elif points.shape != chroma.shape:
            raise ValueError("White points must be shared or match the RGB sample/light axis.")
        color_basis = polynomial_terms(
            ((chroma - self.color_center) / self.color_scale).reshape(-1, 2), self.color_degree
        )
        white_basis = polynomial_terms(
            ((points - self.white_center) / self.white_scale).reshape(-1, 2), self.white_degree
        )
        return (color_basis[:, :, None] * white_basis[:, None, :]).reshape(
            *array.shape[:-1], color_basis.shape[1] * white_basis.shape[1]
        )

    def predict(
        self, sub_rgb: np.ndarray, sub_white_point: np.ndarray, *, chunk_size: int = 65536
    ) -> np.ndarray:
        """Return G-normalized main-domain RGB; white points are not silently clipped."""
        if not isinstance(chunk_size, (int, np.integer)) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        points, single = _as_white_points(sub_white_point)
        if single:
            array = np.asarray(sub_rgb, dtype=float)
            if array.ndim < 1 or array.shape[-1] != 3:
                raise ValueError("RGB must have shape (..., 3).")
            flat = array.reshape(-1, 3)
            coefficients = self.effective_coefficients(points[0])
            output = np.empty_like(flat, dtype=float)
            for start in range(0, len(flat), chunk_size):
                stop = min(start + chunk_size, len(flat))
                colors = normalize_rgb(flat[start:stop])[:, [0, 2]]
                color_basis = polynomial_terms(
                    (colors - self.color_center) / self.color_scale, self.color_degree
                )
                chroma = color_basis @ coefficients
                if not np.all(np.isfinite(chroma)):
                    raise ValueError("Color surface prediction is non-finite.")
                output[start:stop, 0] = chroma[:, 0]
                output[start:stop, 1] = 1.0
                output[start:stop, 2] = chroma[:, 1]
            return output.reshape(array.shape)
        else:
            chroma = self.features(sub_rgb, points) @ self.coefficients
        result = np.stack(
            [chroma[..., 0], np.ones(chroma.shape[:-1]), chroma[..., 1]], axis=-1
        )
        if not np.all(np.isfinite(result)):
            raise ValueError("Color surface prediction is non-finite.")
        return result

    def effective_coefficients(self, sub_white_point: np.ndarray) -> np.ndarray:
        """Collapse white-point dependence once per frame into two color polynomials."""
        point, single = _as_white_points(sub_white_point)
        if not single:
            raise ValueError("Coefficient collapse requires one white point.")
        basis = polynomial_terms(
            (point - self.white_center) / self.white_scale, self.white_degree
        )[0]
        coefficients = self.coefficients.reshape(-1, len(basis), 2)
        return np.einsum("t,ctk->ck", basis, coefficients)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": "conditional_color_surfaces",
            "version": 1,
            "color_degree": self.color_degree,
            "white_degree": self.white_degree,
            **{
                name: getattr(self, name).tolist()
                for name in (
                    "coefficients", "color_center", "color_scale", "white_center",
                    "white_scale", "white_min", "white_max",
                )
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ConditionalColorSyncModel":
        if payload.get("model_type") != "conditional_color_surfaces" or payload.get("version") != 1:
            raise ValueError("Unsupported color surface model type/version.")
        degree, white_degree = int(payload["color_degree"]), int(payload["white_degree"])
        if degree < 0 or white_degree < 0:
            raise ValueError("Polynomial degrees must be non-negative.")
        arrays = {
            name: np.asarray(payload[name], dtype=float)
            for name in (
                "coefficients", "color_center", "color_scale", "white_center",
                "white_scale", "white_min", "white_max",
            )
        }
        terms = (degree + 1) * (degree + 2) // 2 * (white_degree + 1) * (white_degree + 2) // 2
        if arrays["coefficients"].shape != (terms, 2):
            raise ValueError("Color surface coefficient shape does not match degrees.")
        if any(array.shape != (2,) for name, array in arrays.items() if name != "coefficients"):
            raise ValueError("Color and white point coordinates must have shape (2,).")
        if any(not np.all(np.isfinite(array)) for array in arrays.values()):
            raise ValueError("Color surface parameters must be finite.")
        if np.any(arrays["color_scale"] <= 0) or np.any(arrays["white_scale"] <= 0):
            raise ValueError("Feature scales must be positive.")
        if np.any(arrays["white_min"] > arrays["white_max"]):
            raise ValueError("White point bounds must be ordered.")
        return cls(degree, white_degree, **arrays)


@dataclass(frozen=True)
class ColorSurfaceTrainingResult:
    awb_model: AWBSyncModel
    model: ConditionalColorSyncModel
    report: dict[str, Any]


def _average_surfaces(
    models: list[ConditionalColorSyncModel], weights: np.ndarray | None = None
) -> ConditionalColorSyncModel:
    """Average models in one polynomial basis without extra per-pixel inference."""
    if not models:
        raise ValueError("At least one color surface is required.")
    weights = np.full(len(models), 1.0 / len(models)) if weights is None else np.asarray(weights, dtype=float)
    if (
        weights.shape != (len(models),) or not np.all(np.isfinite(weights))
        or np.any(weights < 0) or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=1e-12)
    ):
        raise ValueError("Model weights must be finite, non-negative and sum to one.")
    degree = max(model.color_degree for model in models)
    white_degree = max(model.white_degree for model in models)
    color_terms = (degree + 1) * (degree + 2) // 2
    white_terms = (white_degree + 1) * (white_degree + 2) // 2
    coefficients = np.zeros((color_terms, white_terms, 2))
    for model, weight in zip(models, weights):
        for name in ("color_center", "color_scale", "white_center", "white_scale"):
            if not np.array_equal(getattr(model, name), getattr(models[0], name)):
                raise ValueError("Averaged color surfaces must share feature normalization.")
        count_color = (model.color_degree + 1) * (model.color_degree + 2) // 2
        count_white = (model.white_degree + 1) * (model.white_degree + 2) // 2
        coefficients[:count_color, :count_white] += weight * model.coefficients.reshape(count_color, count_white, 2)
    return replace(
        models[0], color_degree=degree, white_degree=white_degree,
        coefficients=coefficients.reshape(-1, 2),
    )


def _fit_surfaces(
    main: np.ndarray,
    sub: np.ndarray,
    points: np.ndarray,
    main_chain: np.ndarray,
    config: tuple[int, int, float],
    rgb_weight: float = 1.0,
    tail_weight: float = 0.0,
    degree_penalty: float = 0.0,
    analytic_jacobian: bool = True,
) -> tuple[ConditionalColorSyncModel, dict[str, Any]]:
    degree, white_degree, l2 = config
    if not np.isfinite(rgb_weight) or rgb_weight < 0:
        raise ValueError("RGB weight must be finite and non-negative.")
    if not np.isfinite(tail_weight) or tail_weight < 0:
        raise ValueError("Tail weight must be finite and non-negative.")
    if not np.isfinite(degree_penalty) or degree_penalty < 0:
        raise ValueError("Degree penalty must be finite and non-negative.")
    chroma = sub[..., [0, 2]].reshape(-1, 2)
    color_scale = np.maximum(chroma.std(axis=0), 1e-8)
    white_scale = np.maximum(points.std(axis=0), 1e-8)
    model = ConditionalColorSyncModel(
        degree, white_degree, np.empty((0, 2)), chroma.mean(axis=0), color_scale,
        points.mean(axis=0), white_scale, points.min(axis=0), points.max(axis=0),
    )
    features = model.features(sub, points)
    terms = features.shape[-1]
    color_orders = np.concatenate([np.full(order + 1, order) for order in range(degree + 1)])
    white_orders = np.concatenate([np.full(order + 1, order) for order in range(white_degree + 1)])
    orders = (color_orders[:, None] + white_orders[None, :]).ravel()
    penalty = np.diag(np.maximum(orders, 1.0) ** degree_penalty)
    penalty[0, 0] = 0.0
    initial = np.linalg.lstsq(
        np.vstack([features.reshape(-1, terms), np.sqrt(l2) * penalty]),
        np.vstack([main[..., [0, 2]].reshape(-1, 2), np.zeros((terms, 2))]),
        rcond=None,
    )[0]
    target = main @ main_chain
    target_scale = float(np.sqrt(np.mean(np.sum(target**2, axis=-1))))
    if not np.isfinite(target_scale) or target_scale <= 1e-12:
        raise ValueError("Training target energy must be finite and positive.")
    rgb_angular_error(target, target)
    patch_scale = np.sqrt(main.shape[1])
    residual_calls = 0

    def residual(flat: np.ndarray) -> np.ndarray:
        nonlocal residual_calls
        residual_calls += 1
        coef = flat.reshape(terms, 2)
        predicted = features @ coef
        predicted = np.stack(
            [predicted[..., 0], np.ones(predicted.shape[:-1]), predicted[..., 1]], axis=-1
        ) @ main_chain
        angular = _angular_residual(predicted, target)
        pieces = [
            (angular / patch_scale).ravel(),
            (np.sqrt(rgb_weight) * (predicted - target) / target_scale / patch_scale).ravel(),
            (np.sqrt(l2) * penalty @ coef).ravel(),
        ]
        if tail_weight:
            # Smooth fourth-power angular term emphasizes high-error samples.
            # The 5-degree scale is fixed independently of validation residuals.
            angles = np.linalg.norm(angular, axis=-1)
            pieces.append(
                (np.sqrt(tail_weight) * angles**2 / np.radians(5.0) / patch_scale).ravel()
            )
        return np.concatenate(pieces)

    color_chain = main_chain[:, [0, 2], :].transpose(0, 2, 1)
    penalty_jacobian = np.sqrt(l2) * np.kron(penalty, np.eye(2))
    rgb_jacobian = (
        np.sqrt(rgb_weight) / target_scale / patch_scale
        * np.einsum("ljk,lpt->lpjtk", color_chain, features)
    ).reshape(-1, 2 * terms) if analytic_jacobian else None

    def jacobian(flat: np.ndarray) -> np.ndarray:
        coef = flat.reshape(terms, 2)
        chroma = features @ coef
        predicted = np.stack(
            [chroma[..., 0], np.ones(chroma.shape[:-1]), chroma[..., 1]], axis=-1
        ) @ main_chain
        derivative = _angular_jacobian(predicted, target)
        angular_jacobian = np.einsum(
            "lpaj,ljk,lpt->lpatk", derivative, color_chain, features
        ).reshape(-1, 2 * terms) / patch_scale
        pieces = [angular_jacobian, rgb_jacobian, penalty_jacobian]
        if tail_weight:
            angular = _angular_residual(predicted, target)
            # d(theta^2) = 2 * angular_residual.T @ d(angular_residual).
            pieces.append(
                (2 * np.sqrt(tail_weight) / np.radians(5.0)
                 * np.einsum(
                     "lpa,lpak->lpk", angular,
                     angular_jacobian.reshape(*angular.shape, -1),
                 )).reshape(-1, 2 * terms)
            )
        return np.vstack(pieces)

    initial_residual = residual(initial.ravel())
    from scipy.optimize import least_squares

    result = least_squares(
        residual, initial.ravel(), x_scale="jac", ftol=1e-9, xtol=1e-9,
        gtol=1e-9, max_nfev=250,
        jac=jacobian if analytic_jacobian else "2-point",
    )
    if not result.success:
        raise RuntimeError(f"Color surface refinement did not converge: {result.message}")
    initial_loss = float(initial_residual @ initial_residual)
    final_loss = float(result.fun @ result.fun)
    if not np.all(np.isfinite(result.x)) or not np.isfinite(final_loss):
        raise RuntimeError("Color surface refinement produced non-finite parameters.")
    if final_loss > initial_loss + 1e-8 * max(1.0, initial_loss):
        raise RuntimeError("Color surface refinement increased the training loss.")
    return replace(model, coefficients=result.x.reshape(terms, 2)), {
        "initial_loss": initial_loss, "final_loss": final_loss,
        "nfev": int(result.nfev), "optimizer_message": result.message,
        "tail_weight": tail_weight, "degree_penalty": degree_penalty,
        "jacobian": "analytic" if analytic_jacobian else "finite_difference",
        "njev": int(result.njev),
        "residual_calls": residual_calls,
    }


def _angle_statistics(angles: np.ndarray) -> dict[str, float]:
    flat = np.asarray(angles, dtype=float).ravel()
    tail_count = max(1, int(np.ceil(len(flat) * 0.1)))
    return {
        "mean_angle_deg": float(flat.mean()),
        "p95_angle_deg": float(np.percentile(flat, 95)),
        "tail_mean_angle_deg": float(np.sort(flat)[-tail_count:].mean()),
        "worst_illuminant_mean_deg": float(np.asarray(angles).mean(axis=1).max()),
    }


def _risk_score(statistics: dict[str, float]) -> float:
    return (
        statistics["mean_angle_deg"]
        + 0.15 * statistics["tail_mean_angle_deg"]
        + 0.03 * statistics["worst_illuminant_mean_deg"]
    )


def _select_awb_degree(
    points: np.ndarray,
    sub_points: np.ndarray,
    folds: list[np.ndarray],
    l2: float,
    degrees: tuple[int, ...] = (2,),
) -> tuple[int, list[dict[str, Any]]]:
    scores = []
    for degree in degrees:
        errors = np.empty(len(points))
        failure = None
        for held_out in folds:
            fitted = np.setdiff1d(np.arange(len(points)), held_out)
            try:
                awb = AWBSyncModel.fit(points[fitted], sub_points[fitted], degree=degree, l2=l2)
                errors[held_out] = white_point_angular_error(
                    awb.predict(points[held_out], clip=True), sub_points[held_out]
                )
            except (ValueError, np.linalg.LinAlgError) as exc:
                failure = str(exc)
                break
        mean = float(errors.mean()) if failure is None else None
        p95 = float(np.percentile(errors, 95)) if failure is None else None
        scores.append({
            "degree": degree, "mean_angle_deg": mean, "p95_angle_deg": p95,
            "score": mean + 0.1 * p95 if failure is None else None, "failure": failure,
        })
    valid = [score for score in scores if score["failure"] is None]
    if not valid:
        raise RuntimeError("All AWB degree candidates failed internal validation.")
    return min(valid, key=lambda score: score["score"])["degree"], scores


def _blend_weights(
    predictions: list[np.ndarray], target: np.ndarray, chain: np.ndarray
) -> np.ndarray:
    """Fit a convex output average using only out-of-fold training predictions."""
    from scipy.optimize import minimize

    stacked = np.asarray(predictions)
    count = len(predictions)
    initial = np.full(count, 1.0 / count)

    def score(weights: np.ndarray) -> float:
        mapped = np.einsum("m,mlpc->lpc", weights, stacked)
        statistics = _angle_statistics(rgb_angular_error(mapped @ chain, target))
        # A small shrinkage term discourages unnecessarily extreme blends.
        return _risk_score(statistics) + 0.01 * float(np.sum((weights - initial) ** 2))

    result = minimize(
        score, initial, method="SLSQP", bounds=[(0, 1)] * count,
        constraints=[{"type": "eq", "fun": lambda weights: weights.sum() - 1}],
        options={"maxiter": 100, "ftol": 1e-9},
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        return initial
    weights = np.maximum(result.x, 0.0)
    weights /= weights.sum()
    return weights if score(weights) <= score(initial) else initial


def train_color_surfaces(
    main_white_points: np.ndarray,
    sub_white_points: np.ndarray,
    main_rgb: np.ndarray,
    sub_rgb: np.ndarray,
    main_ccm: np.ndarray,
    *,
    main_awb: np.ndarray | None = None,
    candidates: tuple[tuple[int, int, float], ...] = DEFAULT_CANDIDATES,
    n_splits: int = 3,
    selection_seed: int = 2026,
    awb_l2: float = 1e-6,
    rgb_weights: tuple[float, ...] = (0.0, 0.1, 1.0),
    selection_policy: str = "mean",
    awb_degrees: tuple[int, ...] = (2,),
    analytic_jacobian: bool = True,
) -> ColorSurfaceTrainingResult:
    """Select configuration on training illuminant folds and refit all training data.

    This API does not accept validation/test RGBs. It fits the AWB and feature
    normalization independently inside each fold. Scores pool all inner held-out
    colors equally. Balanced selection also scores the worst 10% of patches
    and the worst illuminant; "mean" reproduces the original selection.
    """
    points, _ = _as_white_points(main_white_points)
    sub_points, _ = _as_white_points(sub_white_points)
    main, sub = np.asarray(main_rgb, dtype=float), np.asarray(sub_rgb, dtype=float)
    if (
        points.shape != sub_points.shape or main.shape != sub.shape
        or main.ndim != 3 or main.shape[0] != len(points) or main.shape[1] == 0
        or main.shape[2] != 3
    ):
        raise ValueError("Training white points and paired RGBs must align by illuminant.")
    if (
        not isinstance(n_splits, (int, np.integer)) or isinstance(n_splits, bool)
        or n_splits < 2 or n_splits > len(points)
        or len(points) - int(np.ceil(len(points) / n_splits)) < 6
    ):
        raise ValueError("Each fold needs at least six AWB training illuminants.")
    if not candidates or any(
        not isinstance(degree, (int, np.integer)) or not isinstance(white_degree, (int, np.integer))
        or degree < 0 or white_degree < 0 or not np.isfinite(l2) or l2 < 0
        for degree, white_degree, l2 in candidates
    ):
        raise ValueError("Candidates need non-negative degrees and finite non-negative L2.")
    if not np.isfinite(awb_l2) or awb_l2 < 0:
        raise ValueError("AWB L2 must be finite and non-negative.")
    if not rgb_weights or any(not np.isfinite(weight) or weight < 0 for weight in rgb_weights):
        raise ValueError("RGB weights must be finite and non-negative.")
    if selection_policy not in ("mean", "balanced"):
        raise ValueError("selection_policy must be 'mean' or 'balanced'.")
    if not awb_degrees or any(
        not isinstance(degree, (int, np.integer)) or isinstance(degree, bool)
        or degree < 0 for degree in awb_degrees
    ):
        raise ValueError("AWB degrees must be non-negative integers.")
    main = normalize_rgb(main.reshape(-1, 3)).reshape(main.shape)
    sub = normalize_rgb(sub.reshape(-1, 3)).reshape(sub.shape)
    awb1 = _matrix_batch(
        "main_awb", awb_matrix_from_white_point(points) if main_awb is None else main_awb,
        len(points),
    )
    ccm1 = _matrix_batch("main_ccm", main_ccm, len(points))
    chain = awb1 @ ccm1
    folds = np.array_split(np.random.default_rng(selection_seed).permutation(len(points)), n_splits)
    awb_degree, awb_scores = (
        _select_awb_degree(points, sub_points, folds, awb_l2, awb_degrees)
        if len(awb_degrees) > 1 or selection_policy == "balanced"
        else (awb_degrees[0], [])
    )
    fold_inputs = []
    for held_out in folds:
        fitted = np.setdiff1d(np.arange(len(points)), held_out)
        fold_awb = AWBSyncModel.fit(points[fitted], sub_points[fitted], degree=awb_degree, l2=awb_l2)
        fold_points = fold_awb.predict(points, clip=True)
        fold_inputs.append((fitted, held_out, fold_points))
    scores, predictions = [], {}
    configurations = [
        (*config, weight, 0.0, 1.0 if selection_policy == "balanced" else 0.0)
        for config in candidates for weight in rgb_weights
    ]

    def evaluate(configuration: tuple[Any, ...]) -> None:
        config = configuration[:3]
        rgb_weight, tail_weight, degree_penalty = configuration[3:]
        error = None
        oof = np.empty_like(main)
        for fitted, held_out, fold_points in fold_inputs:
            try:
                model, _ = _fit_surfaces(
                    main[fitted], sub[fitted], fold_points[fitted], chain[fitted],
                    config, rgb_weight, tail_weight, degree_penalty,
                    analytic_jacobian=analytic_jacobian,
                )
                oof[held_out] = model.predict(sub[held_out], fold_points[held_out])
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                error = str(exc)
                break
        statistics = _angle_statistics(rgb_angular_error(oof @ chain, main @ chain)) if error is None else {
            key: None for key in (
                "mean_angle_deg", "p95_angle_deg", "tail_mean_angle_deg", "worst_illuminant_mean_deg"
            )
        }
        scores.append({
            "color_degree": config[0], "white_degree": config[1], "l2": config[2],
            "rgb_weight": rgb_weight, "tail_weight": tail_weight, "degree_penalty": degree_penalty,
            **statistics,
            "score": _risk_score(statistics) if error is None else None,
            "failure": error,
        })
        if error is None:
            predictions[configuration] = oof

    for configuration in configurations:
        evaluate(configuration)

    def rank(row: dict[str, Any]) -> tuple[float, float]:
        return (
            row["score"] if selection_policy == "balanced" else row["mean_angle_deg"],
            row["p95_angle_deg"],
        )

    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(row[name] for name in (
            "color_degree", "white_degree", "l2", "rgb_weight", "tail_weight", "degree_penalty"
        ))

    valid = [row for row in scores if row["failure"] is None]
    if not valid:
        raise RuntimeError("Every color surface configuration failed internal cross-validation.")
    if selection_policy == "balanced":
        # Refine only the leading configuration of each of three families.
        # Coarse screening and all subsequent choices use the training folds.
        finalists = {}
        for row in sorted(valid, key=rank):
            finalists.setdefault((row["color_degree"], row["white_degree"]), row)
        for row in list(finalists.values())[:3]:
            for tail_weight, degree_penalty in ((0.0, 0.0), (0.0, 2.0), (0.1, 1.0)):
                candidate = (*key(row)[:4], tail_weight, degree_penalty)
                if candidate not in predictions:
                    evaluate(candidate)
        valid = [row for row in scores if row["failure"] is None]
    families = {}
    for row in sorted(valid, key=rank):
        families.setdefault((row["color_degree"], row["white_degree"]), row)
    members = list(families.values())[:(4 if selection_policy == "balanced" else 3)]
    if len(members) >= 3:
        configs = [key(row) for row in members]
        weights = (
            _blend_weights([predictions[config] for config in configs], main @ chain, chain)
            if selection_policy == "balanced" else np.full(len(members), 1.0 / len(members))
        )
        averaged = np.einsum("m,mlpc->lpc", weights, np.asarray([predictions[config] for config in configs]))
        angles = rgb_angular_error(averaged @ chain, main @ chain)
        statistics = _angle_statistics(angles)
        ensemble = {
            "color_degree": max(row["color_degree"] for row in members),
            "white_degree": max(row["white_degree"] for row in members),
            "l2": None,
            "rgb_weight": None,
            "members": members,
            "weights": weights.tolist(),
            **statistics, "score": _risk_score(statistics),
            "failure": None,
        }
        scores.append(ensemble)
        valid.append(ensemble)
    best = min(valid, key=rank)
    awb = AWBSyncModel.fit(points, sub_points, degree=awb_degree, l2=awb_l2)
    models, optimizations = [], []
    for row in best.get("members", [best]):
        model, optimization = _fit_surfaces(
            main, sub, awb.predict(points, clip=True), chain,
            (row["color_degree"], row["white_degree"], row["l2"]),
            row["rgb_weight"],
            row["tail_weight"], row["degree_penalty"],
            analytic_jacobian=analytic_jacobian,
        )
        models.append(model)
        optimizations.append(optimization)
    model = _average_surfaces(models, np.asarray(best["weights"]) if "weights" in best else None)
    report = {
        "selection": (
            "Training-only risk = mean + 0.15 * worst-10%-mean + 0.03 * worst-illuminant-mean."
            if selection_policy == "balanced"
            else "Training-only illuminant cross-validation; min mean angle, then P95."
        ),
        "selection_policy": selection_policy,
        "selection_seed": selection_seed,
        "folds": [fold.tolist() for fold in folds],
        "candidates": scores,
        "selected": best,
        "optimization": optimizations,
        "awb_l2": awb_l2,
        "awb_degree": awb_degree, "awb_candidates": awb_scores,
        "training_illuminants": len(points),
        "training_patches": main.shape[1],
        "angular_weight": 1.0,
        "tail_scale_deg": 5.0,
        "regularization": "L2 on coefficients multiplied by (color order + white order)^degree_penalty; constant unpenalized.",
        "jacobian": "analytic" if analytic_jacobian else "finite_difference",
        "rgb_weights": list(rgb_weights),
        "feature_order": "Color basis outer product with white point basis, color-major.",
        "runtime": "Per-pixel color surface mapping before current main AWB/CCM.",
    }
    return ColorSurfaceTrainingResult(awb, model, report)


def sync_color_runtime(
    main_white_point: np.ndarray,
    main_awb: np.ndarray,
    main_ccm: np.ndarray,
    sub_rgb: np.ndarray,
    awb_model: AWBSyncModel,
    color_model: ConditionalColorSyncModel,
    *,
    chunk_size: int = 65536,
) -> np.ndarray:
    """Evaluate nonlinear color sync on G-normalized inputs, then main AWB/CCM."""
    point, single = _as_white_points(main_white_point)
    if not single:
        raise ValueError("Runtime requires one current main-camera white point.")
    awb = _as_matrix3("main_awb", main_awb)
    ccm = _as_matrix3("main_ccm", main_ccm)
    sub_point = awb_model.predict(point[0], clip=True)
    return color_model.predict(sub_rgb, sub_point, chunk_size=chunk_size) @ awb @ ccm
