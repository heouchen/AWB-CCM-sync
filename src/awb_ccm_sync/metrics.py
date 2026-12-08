from __future__ import annotations

import numpy as np

from .models import normalize_rgb


def _angular_residual(predicted_rgb: np.ndarray, target_rgb: np.ndarray) -> np.ndarray:
    """Return residual vectors whose norms equal RGB angles in radians."""
    pred = np.asarray(predicted_rgb, dtype=float)
    tgt = np.asarray(target_rgb, dtype=float)
    if pred.shape != tgt.shape or pred.ndim < 1 or pred.shape[-1] != 3:
        raise ValueError("predicted_rgb and target_rgb must have matching (..., 3) shapes.")
    if not np.all(np.isfinite(pred)) or not np.all(np.isfinite(tgt)):
        raise ValueError("RGB vectors must be finite.")
    # Scale first so finite, nonzero vectors retain their direction even at
    # very small/large exposure levels, without norm underflow or overflow.
    pred_scale = np.max(np.abs(pred), axis=-1, keepdims=True)
    tgt_scale = np.max(np.abs(tgt), axis=-1, keepdims=True)
    if np.any(pred_scale == 0) or np.any(tgt_scale == 0):
        raise ValueError("RGB vectors must have non-zero energy for angular error.")
    pred_scaled, tgt_scaled = pred / pred_scale, tgt / tgt_scale
    pred_unit = pred_scaled / np.linalg.norm(pred_scaled, axis=-1, keepdims=True)
    tgt_unit = tgt_scaled / np.linalg.norm(tgt_scaled, axis=-1, keepdims=True)
    delta = pred_unit - tgt_unit
    chord = np.linalg.norm(delta, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(
        chord, np.linalg.norm(pred_unit + tgt_unit, axis=-1, keepdims=True)
    )
    # This ratio approaches 1 at an exact match, avoiding arccos' singular derivative.
    scale = np.divide(angle, chord, out=np.ones_like(angle), where=chord > 1e-12)
    return delta * scale


def rgb_angular_error(
    predicted_rgb: np.ndarray,
    target_rgb: np.ndarray,
    *,
    degrees: bool = True,
) -> np.ndarray:
    """Measure (..., 3) RGB direction errors, allowing signed linear RGB.

    Zero vectors have no direction and are rejected. Positive exposure scaling
    does not change the angle. Degrees are used for reports; training uses radians.
    """
    angle = np.linalg.norm(_angular_residual(predicted_rgb, target_rgb), axis=-1)
    return np.degrees(angle) if degrees else angle


def _angular_jacobian(predicted_rgb: np.ndarray, target_rgb: np.ndarray) -> np.ndarray:
    """Derivative of the angular residual with respect to predicted RGB.

    At exactly opposite directions the angle has a cusp; use its symmetric
    subgradient. Near a match, use the limiting unit-vector derivative.
    """
    # Reuse the residual's validation and scaling convention.
    _angular_residual(predicted_rgb, target_rgb)
    predicted = np.asarray(predicted_rgb, dtype=float)
    target = np.asarray(target_rgb, dtype=float)
    pred_scale = np.max(np.abs(predicted), axis=-1, keepdims=True)
    tgt_scale = np.max(np.abs(target), axis=-1, keepdims=True)
    pred_scaled, tgt_scaled = predicted / pred_scale, target / tgt_scale
    norm_scaled = np.linalg.norm(pred_scaled, axis=-1, keepdims=True)
    unit = pred_scaled / norm_scaled
    target_unit = tgt_scaled / np.linalg.norm(tgt_scaled, axis=-1, keepdims=True)
    delta, total = unit - target_unit, unit + target_unit
    chord = np.linalg.norm(delta, axis=-1, keepdims=True)
    diameter = np.linalg.norm(total, axis=-1, keepdims=True)
    angle = 2 * np.arctan2(chord, diameter)
    regular = chord > 1e-5
    chord_safe = np.where(regular, chord, 1.0)
    total_direction = np.divide(
        total, diameter, out=np.zeros_like(total), where=diameter > 1e-15
    )
    angle_gradient = 2 * (
        diameter * delta / chord_safe - chord * total_direction
    ) / (chord**2 + diameter**2)
    scale_gradient = (
        chord * angle_gradient - angle * delta / chord_safe
    ) / chord_safe**2
    scale = np.where(regular, angle / chord_safe, 1.0)
    scale_gradient = np.where(regular, scale_gradient, 0.0)
    identity = np.eye(3)
    derivative_unit = scale[..., None] * identity + delta[..., :, None] * scale_gradient[..., None, :]
    derivative_rgb = (
        identity - unit[..., :, None] * unit[..., None, :]
    ) * ((1.0 / norm_scaled) / pred_scale)[..., None]
    return derivative_unit @ derivative_rgb


def white_point_angular_error(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(predicted, dtype=float)
    tgt = np.asarray(target, dtype=float)
    if pred.shape != tgt.shape or pred.ndim < 1 or pred.shape[-1] != 2:
        raise ValueError("predicted and target must have matching (..., 2) shapes.")
    pred_rgb = np.stack([pred[..., 0], np.ones(pred.shape[:-1]), pred[..., 1]], axis=-1)
    tgt_rgb = np.stack([tgt[..., 0], np.ones(tgt.shape[:-1]), tgt[..., 1]], axis=-1)
    return rgb_angular_error(pred_rgb, tgt_rgb)


def white_point_error(predicted: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = np.asarray(predicted, dtype=float)
    tgt = np.asarray(target, dtype=float)
    if pred.shape != tgt.shape or pred.shape[-1] != 2:
        raise ValueError("predicted and target must have matching (..., 2) shapes.")
    return np.linalg.norm(pred - tgt, axis=-1)


def normalized_rgb_rmse(predicted_rgb: np.ndarray, target_rgb: np.ndarray) -> float:
    pred = normalize_rgb(predicted_rgb)
    tgt = normalize_rgb(target_rgb)
    if pred.shape != tgt.shape:
        raise ValueError("predicted_rgb and target_rgb must have the same shape.")
    return float(np.sqrt(np.mean((pred - tgt) ** 2)))


def relative_rgb_rmse(predicted_rgb: np.ndarray, target_rgb: np.ndarray, *, eps: float = 1e-12) -> float:
    pred = np.asarray(predicted_rgb, dtype=float)
    tgt = np.asarray(target_rgb, dtype=float)
    if pred.shape != tgt.shape or pred.shape[-1] != 3:
        raise ValueError("predicted_rgb and target_rgb must have matching (..., 3) shapes.")
    denom = float(np.sqrt(np.mean(tgt**2)))
    if denom <= eps:
        raise ValueError("target_rgb energy is too small for relative RMSE.")
    return float(np.sqrt(np.mean((pred - tgt) ** 2)) / denom)
