import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from awb_ccm_sync import (
    ConditionalColorSyncModel,
    awb_matrix_from_white_point,
    sync_color_runtime,
    train_color_surfaces,
)
from awb_ccm_sync.color_surfaces import _average_surfaces, _fit_surfaces, _risk_score
from awb_ccm_sync.spectral_simulation import generate_spectral_dataset


@pytest.fixture
def nonlinear_data():
    rng = np.random.default_rng(17)
    points = rng.uniform(0.7, 1.3, (12, 2))
    sub = np.ones((12, 24, 3))
    sub[..., 0] = rng.uniform(0.4, 1.5, (12, 24))
    sub[..., 2] = rng.uniform(0.4, 1.5, (12, 24))
    u, v = sub[..., 0], sub[..., 2]
    main = np.stack([
        0.05 + 0.8 * u + 0.03 * u**2 + 0.03 * u * v * points[:, None, 0],
        np.ones_like(u),
        0.02 + 0.9 * v + 0.02 * v**2 + 0.03 * u * points[:, None, 1],
    ], axis=-1)
    return points, main, sub


def test_training_selects_and_recovers_known_conditional_nonlinearity(nonlinear_data) -> None:
    points, main, sub = nonlinear_data
    result = train_color_surfaces(
        points, points, main, sub, np.eye(3), awb_l2=0,
        candidates=((1, 0, 0.0), (2, 1, 0.0)),
    )
    assert result.report["selected"]["color_degree"] == 2
    assert result.report["selected"]["white_degree"] == 1
    # Inner AWB clips white points outside each fold's calibration range.
    # The final model can still recover the exact mapping on the full range.
    assert result.report["selected"]["mean_angle_deg"] < 0.1
    np.testing.assert_allclose(result.model.predict(sub, points), main, atol=1e-7)
    for optimization in result.report["optimization"]:
        assert optimization["final_loss"] <= optimization["initial_loss"] + 1e-8


def test_export_exposure_invariance_and_runtime_chain(nonlinear_data) -> None:
    points, main, sub = nonlinear_data
    result = train_color_surfaces(
        points, points, main, sub, np.eye(3), awb_l2=0, candidates=((2, 1, 0.0),)
    )
    restored = ConditionalColorSyncModel.from_dict(json.loads(json.dumps(result.model.to_dict())))
    for exposure in (0.1, 1, 10):
        np.testing.assert_allclose(restored.predict(sub * exposure, points), main, atol=1e-7)
    awb = awb_matrix_from_white_point(points[0])
    ccm = np.array([[1.1, -0.05, -0.05], [-0.03, 1.09, -0.06], [-0.05, -0.03, 1.08]])
    actual = sync_color_runtime(points[0], awb, ccm, sub[0], result.awb_model, restored)
    np.testing.assert_allclose(actual, main[0] @ awb @ ccm, atol=1e-7)
    np.testing.assert_allclose(
        restored.predict(sub[0], points[0]),
        restored.predict(sub[0], np.repeat(points[0][None], 24, axis=0)),
        atol=1e-12,
    )


def test_averaging_merges_polynomials_without_changing_predictions(nonlinear_data) -> None:
    points, main, sub = nonlinear_data
    chain = np.broadcast_to(np.eye(3), (12, 3, 3))
    first, _ = _fit_surfaces(main, sub, points, chain, (2, 1, 0.01))
    second, _ = _fit_surfaces(main, sub, points, chain, (3, 0, 0.01))
    averaged = _average_surfaces([first, second])
    np.testing.assert_allclose(
        averaged.predict(sub, points),
        (first.predict(sub, points) + second.predict(sub, points)) / 2,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="normalization"):
        _average_surfaces([first, replace(second, color_scale=second.color_scale * 2)])


@pytest.mark.parametrize("key", ["coefficients", "color_scale", "white_min", "version"])
def test_export_rejects_corrupted_models(nonlinear_data, key) -> None:
    points, main, sub = nonlinear_data
    chain = np.broadcast_to(np.eye(3), (12, 3, 3))
    model, _ = _fit_surfaces(main, sub, points, chain, (2, 1, 0.01))
    payload = model.to_dict()
    payload[key] = {
        "coefficients": [[1, 2]],
        "color_scale": [0, 1],
        "white_min": [10, 10],
        "version": 100,
    }[key]
    with pytest.raises(ValueError):
        ConditionalColorSyncModel.from_dict(payload)


def test_failed_optimizer_cannot_export_a_successful_model(nonlinear_data, monkeypatch) -> None:
    points, main, sub = nonlinear_data
    chain = np.broadcast_to(np.eye(3), (12, 3, 3))
    monkeypatch.setattr(
        "scipy.optimize.least_squares",
        lambda fun, initial, **kwargs: SimpleNamespace(success=False, message="test failure"),
    )
    with pytest.raises(RuntimeError, match="did not converge"):
        _fit_surfaces(main, sub, points, chain, (2, 1, 0.01))


def test_selection_reports_no_external_validation_data() -> None:
    dataset = generate_spectral_dataset(seed=13, noise_std=0.0005)
    result = train_color_surfaces(
        dataset.train_main_white_points, dataset.train_sub_white_points,
        dataset.train_main_rgb, dataset.train_sub_rgb, dataset.main_ccm,
        candidates=((3, 1, 0.01),),
    )
    assert result.report["training_illuminants"] == 51
    folds = result.report["folds"]
    assert sorted(index for fold in folds for index in fold) == list(range(51))
    assert all(set(fold).isdisjoint(set(other)) for i, fold in enumerate(folds) for other in folds[i + 1:])


def test_full_fit_jacobian_includes_chain_rgb_tail_and_degree_penalty(
    nonlinear_data, monkeypatch
) -> None:
    from scipy.optimize import least_squares

    points, main, sub = nonlinear_data
    chain = np.repeat(np.array([
        [1.1, -0.04, -0.02], [-0.01, 1.08, -0.03], [-0.02, -0.03, 1.12]
    ])[None], len(points), axis=0)
    chain[:, 0, 0] *= np.linspace(0.8, 1.2, len(points))

    def verify(fun, initial, *, jac, **options):
        probe = initial + np.random.default_rng(25).normal(0, 0.01, initial.shape)
        step = 1e-6
        numeric = np.column_stack([
            (fun(probe + offset * step) - fun(probe - offset * step)) / (2 * step)
            for offset in np.eye(len(probe))
        ])
        np.testing.assert_allclose(jac(probe), numeric, atol=1e-8, rtol=1e-6)
        return least_squares(fun, initial, jac=jac, **options)

    monkeypatch.setattr("scipy.optimize.least_squares", verify)
    _fit_surfaces(
        main, sub, points, chain, (2, 1, 0.01),
        rgb_weight=0.3, tail_weight=0.1, degree_penalty=1.0,
    )


def test_analytic_fit_preserves_objective_with_fewer_residual_calls(nonlinear_data) -> None:
    points, main, sub = nonlinear_data
    chain = np.broadcast_to(np.eye(3), (len(points), 3, 3))
    analytic, analytic_report = _fit_surfaces(main, sub, points, chain, (3, 1, 0.01))
    numeric, numeric_report = _fit_surfaces(
        main, sub, points, chain, (3, 1, 0.01), analytic_jacobian=False
    )
    np.testing.assert_allclose(
        analytic_report["final_loss"], numeric_report["final_loss"], atol=1e-10
    )
    np.testing.assert_allclose(analytic.predict(sub, points), numeric.predict(sub, points), atol=1e-6)
    assert analytic_report["residual_calls"] * 10 < numeric_report["residual_calls"]
    assert analytic_report["jacobian"] == "analytic"


@pytest.mark.parametrize("shape", [(3,), (17, 3), (4, 5, 3), (2, 3, 4, 3), (0, 3)])
def test_chunked_prediction_matches_full_features_and_bounds_basis(
    nonlinear_data, monkeypatch, shape
) -> None:
    from awb_ccm_sync.color_surfaces import polynomial_terms

    points, main, sub = nonlinear_data
    model, _ = _fit_surfaces(
        main, sub, points, np.broadcast_to(np.eye(3), (len(points), 3, 3)), (2, 1, 0.01)
    )
    rgb = np.random.default_rng(31).uniform(0.4, 1.5, shape)
    chroma = model.features(rgb, points[0]) @ model.coefficients
    expected = np.stack([chroma[..., 0], np.ones(chroma.shape[:-1]), chroma[..., 1]], axis=-1)
    basis_rows = []

    def record_basis(batch, degree):
        basis_rows.append(len(batch))
        return polynomial_terms(batch, degree)

    monkeypatch.setattr("awb_ccm_sync.color_surfaces.polynomial_terms", record_basis)
    np.testing.assert_allclose(model.predict(rgb, points[0], chunk_size=3), expected, atol=1e-12)
    assert max(basis_rows) <= 3


def test_chunked_runtime_handles_noncontiguous_images(nonlinear_data) -> None:
    points, main, sub = nonlinear_data
    trained = train_color_surfaces(
        points, points, main, sub, np.eye(3), candidates=((2, 1, 0.01),)
    )
    rgb = np.random.default_rng(31).uniform(0.4, 1.5, (8, 12, 3))[:, ::2]
    assert not rgb.flags.c_contiguous
    args = (points[0], np.eye(3), np.eye(3), rgb, trained.awb_model, trained.model)
    np.testing.assert_allclose(
        sync_color_runtime(*args, chunk_size=7), sync_color_runtime(*args), atol=1e-12
    )
    with pytest.raises(ValueError, match="finite"):
        trained.model.predict(np.full((8, 3), np.nan), points[0], chunk_size=3)


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True, None])
def test_prediction_rejects_invalid_chunk_sizes(nonlinear_data, chunk_size) -> None:
    points, main, sub = nonlinear_data
    model, _ = _fit_surfaces(
        main, sub, points, np.broadcast_to(np.eye(3), (len(points), 3, 3)), (2, 1, 0.01)
    )
    with pytest.raises(ValueError, match="positive integer"):
        model.predict(sub[0], points[0], chunk_size=chunk_size)


def test_convex_average_preserves_weighted_outputs_and_rejects_invalid_weights(nonlinear_data) -> None:
    points, main, sub = nonlinear_data
    chain = np.broadcast_to(np.eye(3), (len(points), 3, 3))
    first, _ = _fit_surfaces(main, sub, points, chain, (2, 1, 0.01))
    second, _ = _fit_surfaces(main, sub, points, chain, (3, 0, 0.01))
    averaged = _average_surfaces([first, second], np.array([0.2, 0.8]))
    np.testing.assert_allclose(
        averaged.predict(sub, points),
        0.2 * first.predict(sub, points) + 0.8 * second.predict(sub, points), atol=1e-12,
    )
    for weights in ([1], [-0.2, 1.2], [0.2, 0.2], [np.nan, 0.5]):
        with pytest.raises(ValueError, match="weights"):
            _average_surfaces([first, second], np.asarray(weights))
    with pytest.raises(ValueError, match="At least one"):
        _average_surfaces([])


def test_optional_awb_degree_is_respected_and_selection_policy_is_validated(nonlinear_data) -> None:
    points, main, sub = nonlinear_data
    args = (points, points, main, sub, np.eye(3))
    trained = train_color_surfaces(*args, candidates=((2, 1, 0.01),), awb_degrees=(1,))
    assert trained.report["awb_degree"] == 1
    with pytest.raises(ValueError, match="selection_policy"):
        train_color_surfaces(*args, selection_policy="invalid")
    with pytest.raises(ValueError, match="AWB degrees"):
        train_color_surfaces(*args, awb_degrees=(True,))


def test_balanced_selection_reports_training_risk_and_convex_weights(nonlinear_data) -> None:
    points, main, sub = nonlinear_data
    trained = train_color_surfaces(
        points, points, main, sub, np.eye(3),
        candidates=((1, 0, 0.01), (2, 1, 0.01), (3, 0, 0.01)),
        rgb_weights=(0.1,), selection_policy="balanced", awb_degrees=(1, 2),
    )
    report = trained.report
    assert report["selection_policy"] == "balanced"
    assert len(report["awb_candidates"]) == 2
    selected = report["selected"]
    valid = [row for row in report["candidates"] if row["failure"] is None]
    assert selected["score"] == min(row["score"] for row in valid)
    assert selected["score"] == _risk_score(selected)
    if "weights" in selected:
        assert np.all(np.asarray(selected["weights"]) >= 0)
        np.testing.assert_allclose(sum(selected["weights"]), 1.0)
