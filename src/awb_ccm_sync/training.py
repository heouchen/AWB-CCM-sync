from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from .metrics import _angular_residual, rgb_angular_error
from .models import (
    AWBSyncModel,
    CCMSyncModel,
    _CCM_KEYS,
    _as_white_points,
    awb_matrix_from_white_point,
    normalize_rgb,
)
from .polynomial import polynomial_terms

CCM_LOSSES = ("coefficient", "rgb", "angular", "hybrid")


def _loss_weights(loss: str) -> tuple[float, float]:
    if loss not in CCM_LOSSES:
        raise ValueError(f"ccm_loss must be one of {CCM_LOSSES}.")
    return (float(loss in ("angular", "hybrid")), float(loss in ("rgb", "hybrid")))


@dataclass(frozen=True)
class CCMRefinementReport:
    angular_weight: float
    rgb_weight: float
    l2: float
    active_illuminants: int
    active_patches: int
    initial_loss: float
    final_loss: float
    initial_angular_mean_deg: float
    final_angular_mean_deg: float
    initial_relative_rgb_rmse: float
    final_relative_rgb_rmse: float
    max_condition_number: float
    nfev: int
    optimizer_message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CCMRefinementResult:
    model: CCMSyncModel
    report: CCMRefinementReport


def _matrix_batch(name: str, value: np.ndarray, count: int) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape == (3, 3):
        matrix = np.broadcast_to(matrix, (count, 3, 3))
    if matrix.shape != (count, 3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be finite with shape (3, 3) or (n_illuminants, 3, 3).")
    return matrix


def _training_weights(
    count: int,
    patches: int,
    sample_weight: np.ndarray | None,
    patch_weight: np.ndarray | None,
) -> np.ndarray:
    light = np.ones(count) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if light.shape != (count,) or np.any(light < 0) or not np.all(np.isfinite(light)):
        raise ValueError("sample_weight must be finite, non-negative, and have shape (n_illuminants,).")
    patch = np.ones((count, patches)) if patch_weight is None else np.asarray(patch_weight, dtype=float)
    if patch.shape == (patches,):
        patch = np.broadcast_to(patch, (count, patches))
    if patch.shape != (count, patches) or np.any(patch < 0) or not np.all(np.isfinite(patch)):
        raise ValueError(
            "patch_weight must be finite, non-negative, and have shape "
            "(n_patches,) or (n_illuminants, n_patches)."
        )
    totals = patch.sum(axis=1, keepdims=True)
    normalized = np.divide(patch, totals, out=np.zeros_like(patch), where=totals > 0)
    weight = light[:, None] * normalized
    if not np.any(weight > 0) or not np.all(np.isfinite(weight)):
        raise ValueError("Training weights must have positive finite total weight.")
    return weight


def refine_ccm_model(
    initial_model: CCMSyncModel,
    main_white_points: np.ndarray,
    main_rgb: np.ndarray,
    sub_rgb: np.ndarray,
    awb_model: AWBSyncModel,
    main_ccm: np.ndarray,
    *,
    main_awb: np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    patch_weight: np.ndarray | None = None,
    angular_weight: float = 1.0,
    rgb_weight: float = 1.0,
    l2: float = 1e-6,
    clip: bool = True,
    cond_max: float = 1e4,
    max_nfev: int = 250,
) -> CCMRefinementResult:
    """Jointly refine six CCM surfaces on paired training color patches.

    RGB arrays have shape (n_illuminants, n_patches, 3) and are G-normalized
    internally. White points select M through the supplied AWB model, matching
    sync_runtime. main_awb/main_ccm may be shared or per-illuminant matrices.

    Each illuminant contributes its weighted mean patch angular error squared
    plus a global, weighted relative RGB squared error. Angles use radians.
    L2 excludes each surface's constant term. Zero weights exclude samples.
    Singular/ill-conditioned trial matrices are rejected; unsuccessful fitting
    raises rather than exporting an invalid model. Runtime/export stay unchanged.
    """
    for name, value in (
        ("angular_weight", angular_weight), ("rgb_weight", rgb_weight), ("l2", l2)
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    if angular_weight == 0 and rgb_weight == 0:
        raise ValueError("At least one of angular_weight and rgb_weight must be positive.")
    if not np.isfinite(cond_max) or cond_max <= 0:
        raise ValueError("cond_max must be finite and positive.")
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, (int, np.integer)) or max_nfev <= 0:
        raise ValueError("max_nfev must be a positive integer.")

    points, _ = _as_white_points(main_white_points)
    main = np.asarray(main_rgb, dtype=float)
    sub = np.asarray(sub_rgb, dtype=float)
    if (
        main.shape != sub.shape
        or main.ndim != 3
        or main.shape[0] != len(points)
        or main.shape[1] == 0
        or main.shape[2] != 3
    ):
        raise ValueError("main_rgb and sub_rgb must have matching (n_illuminants, n_patches, 3) shapes.")
    main = normalize_rgb(main.reshape(-1, 3)).reshape(main.shape)
    sub = normalize_rgb(sub.reshape(-1, 3)).reshape(sub.shape)
    weight = _training_weights(len(points), main.shape[1], sample_weight, patch_weight)
    active = np.any(weight > 0, axis=1)
    awb1 = _matrix_batch(
        "main_awb",
        awb_matrix_from_white_point(points) if main_awb is None else main_awb,
        len(points),
    )[active]
    ccm1 = _matrix_batch("main_ccm", main_ccm, len(points))[active]
    main, sub, points, weight = main[active], sub[active], points[active], weight[active]
    selected = weight > 0
    scale = np.sqrt(weight[selected])[:, None]
    weight_sum = float(weight.sum())

    if set(initial_model.coefficients) != set(_CCM_KEYS):
        raise ValueError("initial_model must contain all six CCM coefficient surfaces.")
    template = initial_model.coefficients["m11"]
    if (
        template.input_min.shape != (2,)
        or template.input_max.shape != (2,)
        or not np.all(np.isfinite(template.input_min))
        or not np.all(np.isfinite(template.input_max))
        or np.any(template.input_min > template.input_max)
    ):
        raise ValueError("CCM input bounds must be finite, ordered, and have shape (2,).")
    predicted_sub_points = awb_model.predict(points, clip=clip)
    condition_points = (
        np.clip(predicted_sub_points, template.input_min, template.input_max)
        if clip else predicted_sub_points
    )
    features = polynomial_terms(condition_points, template.degree)
    for surface in initial_model.coefficients.values():
        if (
            surface.degree != template.degree
            or not np.array_equal(surface.input_min, template.input_min)
            or not np.array_equal(surface.input_max, template.input_max)
            or surface.coefficients.shape != (features.shape[1],)
            or not np.all(np.isfinite(surface.coefficients))
        ):
            raise ValueError("CCM surfaces must share a degree and input bounds and have finite coefficients.")
    initial = np.column_stack([initial_model.coefficients[key].coefficients for key in _CCM_KEYS])

    # AWB2 uses the AWB prediction, while only M's condition coordinate is clipped.
    awb2 = awb_matrix_from_white_point(predicted_sub_points)
    right = awb1 @ ccm1
    targets = (main @ right)[selected]
    target_scale = float(
        np.sqrt(np.sum(weight[selected] * np.sum(targets**2, axis=1)) / weight_sum)
    )
    if not np.isfinite(target_scale) or target_scale <= 1e-12:
        raise ValueError("Training target RGB energy is too small or non-finite.")
    # Reject undefined directions before invoking the optimizer.
    rgb_angular_error(targets, targets)

    def outputs(coef: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        values = features @ coef
        mapping = np.zeros((len(points), 3, 3))
        mapping[:, 0, 0], mapping[:, 0, 2] = values[:, 0], values[:, 1]
        mapping[:, 1, 0], mapping[:, 1, 2] = values[:, 2], values[:, 3]
        mapping[:, 2, 0], mapping[:, 2, 2] = values[:, 4], values[:, 5]
        mapping[:, 1, 1] = 1.0
        left = mapping @ awb2
        conditions = np.linalg.cond(left)
        if not np.all(np.isfinite(conditions)) or np.any(conditions > cond_max):
            raise ValueError("Training M * AWB2 exceeds cond_max.")
        ccm2 = np.linalg.solve(left, right)
        return (sub @ awb2 @ ccm2)[selected], conditions

    def valid_residual(coef: np.ndarray) -> np.ndarray:
        predicted, _ = outputs(coef)
        pieces = []
        if angular_weight > 0:
            pieces.append(
                (np.sqrt(angular_weight) * scale * _angular_residual(predicted, targets)).ravel()
            )
        if rgb_weight > 0:
            pieces.append((np.sqrt(rgb_weight) * scale * (predicted - targets) / target_scale).ravel())
        if l2 > 0:
            pieces.append((np.sqrt(l2) * coef[1:]).ravel())
        residual = np.concatenate(pieces)
        if not np.all(np.isfinite(residual)):
            raise ValueError("Training residuals must be finite.")
        return residual

    try:
        initial_residual = valid_residual(initial)
        initial_outputs, _ = outputs(initial)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"Initial CCM model cannot be refined: {exc}") from exc

    penalty = np.full_like(
        initial_residual, 1e3 * max(1.0, float(np.linalg.norm(initial_residual)))
    )

    def residual(flat: np.ndarray) -> np.ndarray:
        try:
            return valid_residual(flat.reshape(initial.shape))
        except (ValueError, np.linalg.LinAlgError):
            return penalty

    # SciPy is needed only by offline training, not runtime model evaluation.
    from scipy.optimize import least_squares

    result = least_squares(
        residual,
        initial.ravel(),
        x_scale="jac",
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=max_nfev,
    )
    if not result.success:
        raise RuntimeError(f"CCM refinement did not converge: {result.message}")
    coef = result.x.reshape(initial.shape)
    try:
        final_residual = valid_residual(coef)
        final_outputs, conditions = outputs(coef)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise RuntimeError(f"CCM refinement produced an invalid model: {exc}") from exc
    initial_loss = float(initial_residual @ initial_residual)
    final_loss = float(final_residual @ final_residual)
    if final_loss > initial_loss + 1e-8 * max(1.0, initial_loss):
        raise RuntimeError("CCM refinement increased the training loss.")
    model = CCMSyncModel(
        {
            key: replace(initial_model.coefficients[key], coefficients=coef[:, index].copy())
            for index, key in enumerate(_CCM_KEYS)
        }
    )

    def relative_rmse(predicted: np.ndarray) -> float:
        squared_error = np.sum((predicted - targets) ** 2, axis=1)
        return float(
            np.sqrt(np.sum(weight[selected] * squared_error) / weight_sum) / target_scale
        )

    def angular_mean(predicted: np.ndarray) -> float:
        return float(np.sum(weight[selected] * rgb_angular_error(predicted, targets)) / weight_sum)

    return CCMRefinementResult(
        model=model,
        report=CCMRefinementReport(
            angular_weight=float(angular_weight),
            rgb_weight=float(rgb_weight),
            l2=float(l2),
            active_illuminants=int(active.sum()),
            active_patches=int(selected.sum()),
            initial_loss=initial_loss,
            final_loss=final_loss,
            initial_angular_mean_deg=angular_mean(initial_outputs),
            final_angular_mean_deg=angular_mean(final_outputs),
            initial_relative_rgb_rmse=relative_rmse(initial_outputs),
            final_relative_rgb_rmse=relative_rmse(final_outputs),
            max_condition_number=float(conditions.max()),
            nfev=int(result.nfev),
            optimizer_message=str(result.message),
        ),
    )
