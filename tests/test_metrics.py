import numpy as np
import pytest

from awb_ccm_sync import rgb_angular_error, white_point_angular_error
from awb_ccm_sync.metrics import _angular_jacobian, _angular_residual


def test_rgb_angles_have_correct_units_and_ignore_exposure_scale() -> None:
    predicted = np.array([[3.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, 0.0, 0.0]])
    target = np.array([[0.0, 4.0, 0.0], [2.0, 4.0, 6.0], [1.0, 0.0, 0.0]])

    np.testing.assert_allclose(rgb_angular_error(predicted, target), [90.0, 0.0, 180.0], atol=1e-12)
    np.testing.assert_allclose(
        rgb_angular_error(predicted, target, degrees=False), [np.pi / 2, 0.0, np.pi], atol=1e-12
    )
    np.testing.assert_allclose(
        rgb_angular_error(predicted * 4, target * 7), rgb_angular_error(predicted, target), atol=1e-12
    )
    np.testing.assert_allclose(
        rgb_angular_error(predicted * 1e-250, target * 1e250),
        rgb_angular_error(predicted, target),
        atol=1e-12,
    )


def test_rgb_angles_support_batches_and_near_exact_matches() -> None:
    target = np.ones((2, 4, 3))
    predicted = target.copy()
    predicted[1, 2, 0] += 1e-8
    angles = rgb_angular_error(predicted, target)

    assert angles.shape == (2, 4)
    assert np.all(np.isfinite(angles))
    assert 0 < angles[1, 2] < 1e-5
    assert np.count_nonzero(angles) == 1


def test_white_point_angle_keeps_the_normalized_green_coordinate() -> None:
    # The two-dimensional vectors are parallel, but their RGB directions differ.
    angle = white_point_angular_error(np.array([1.0, 1.0]), np.array([2.0, 2.0]))
    assert angle > 10
    np.testing.assert_allclose(angle, rgb_angular_error([1.0, 1.0, 1.0], [2.0, 1.0, 2.0]))


@pytest.mark.parametrize(
    ("predicted", "target"),
    [
        ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
        ([np.nan, 1.0, 1.0], [1.0, 1.0, 1.0]),
        ([1.0, np.inf, 1.0], [1.0, 1.0, 1.0]),
        ([1.0, 2.0], [1.0, 2.0]),
        (1.0, 1.0),
        ([[1.0, 1.0, 1.0]], [1.0, 1.0, 1.0]),
    ],
)
def test_rgb_angles_reject_undefined_or_mismatched_vectors(predicted, target) -> None:
    with pytest.raises(ValueError):
        rgb_angular_error(predicted, target)
    with pytest.raises(ValueError):
        _angular_jacobian(predicted, target)


@pytest.mark.parametrize("exposure", [1.0, 1e-200, 1e200])
def test_angular_jacobian_matches_signed_rgb_finite_differences(exposure) -> None:
    rng = np.random.default_rng(23)
    predicted = rng.normal(size=(2, 7, 3))
    target = rng.normal(size=predicted.shape)
    step = 1e-6
    numeric = np.empty((*predicted.shape, 3))
    for channel in range(3):
        offset = np.eye(3)[channel] * step
        numeric[..., channel] = (
            _angular_residual((predicted + offset) * exposure, target)
            - _angular_residual((predicted - offset) * exposure, target)
        ) / (2 * step)
    np.testing.assert_allclose(
        _angular_jacobian(predicted * exposure, target) * exposure,
        numeric, atol=1e-8, rtol=1e-7,
    )


def test_angular_jacobian_at_matches_and_opposite_directions() -> None:
    predicted = np.array([[1.0, 0, 0], [1.0, 1e-8, 0], [-1.0, 1e-6, 0]])
    target = np.tile([1.0, 0, 0], (3, 1))
    step = 1e-9
    numeric = np.empty((3, 3, 3))
    for channel in range(3):
        offset = np.eye(3)[channel] * step
        numeric[..., channel] = (
            _angular_residual(predicted + offset, target)
            - _angular_residual(predicted - offset, target)
        ) / (2 * step)
    np.testing.assert_allclose(_angular_jacobian(predicted, target), numeric, atol=3e-7)
    # At the antipodal cusp, compare the documented symmetric subgradient.
    np.testing.assert_allclose(
        _angular_jacobian([-1.0, 0, 0], [1.0, 0, 0]),
        np.diag([0.0, np.pi / 2, np.pi / 2]), atol=1e-12,
    )
