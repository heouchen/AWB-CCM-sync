from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from awb_ccm_sync import (
    AWBSyncModel,
    CCMSyncModel,
    awb_matrix_from_white_point,
    fit_local_ccm_matrix,
    refine_ccm_model,
    rgb_angular_error,
    sync_runtime,
)
from awb_ccm_sync.simulation import generate_synthetic_dataset


@pytest.fixture
def training_data():
    dataset = generate_synthetic_dataset(noise_std=0.0, seed=17)
    awb = AWBSyncModel.fit(dataset.train_main_white_points, dataset.train_sub_white_points)
    local = np.array([
        fit_local_ccm_matrix(main, sub)
        for main, sub in zip(dataset.train_main_rgb, dataset.train_sub_rgb)
    ])
    model = CCMSyncModel.fit(dataset.train_sub_white_points, local)
    surfaces = dict(model.coefficients)
    for key, offset in (("m11", 0.05), ("m33", -0.04)):
        coef = surfaces[key].coefficients.copy()
        coef[0] += offset
        surfaces[key] = replace(surfaces[key], coefficients=coef)
    return dataset, awb, CCMSyncModel(surfaces)


def _refine(data, **kwargs):
    dataset, awb, model = data
    return refine_ccm_model(
        model,
        dataset.train_main_white_points,
        dataset.train_main_rgb,
        dataset.train_sub_rgb,
        awb,
        dataset.main_ccm,
        l2=0.0,
        **kwargs,
    )


def test_refinement_recovers_mapping_with_actual_per_illuminant_awb_and_ccm(training_data) -> None:
    dataset, awb, initial = training_data
    initial_parameters = {key: value.coefficients.copy() for key, value in initial.coefficients.items()}
    count = len(dataset.train_main_white_points)
    awb1 = awb_matrix_from_white_point(dataset.train_main_white_points)
    awb1[:, 0, 0] *= np.linspace(0.8, 1.2, count)
    ccm1 = np.repeat(dataset.main_ccm[None], count, axis=0)
    ccm1[:, 0, 2] += np.linspace(-0.1, 0.1, count)
    result = refine_ccm_model(
        initial,
        dataset.train_main_white_points,
        dataset.train_main_rgb,
        dataset.train_sub_rgb,
        awb,
        ccm1,
        main_awb=awb1,
        l2=0.0,
    )

    assert result.report.final_loss < result.report.initial_loss * 1e-6
    assert result.report.final_relative_rgb_rmse < 1e-7
    assert result.report.final_angular_mean_deg < 1e-5
    assert result.report.max_condition_number < 10
    restored = CCMSyncModel.from_dict(result.model.to_dict())
    np.testing.assert_allclose(
        restored.predict(dataset.train_sub_white_points),
        result.model.predict(dataset.train_sub_white_points),
    )
    for key in initial_parameters:
        np.testing.assert_array_equal(initial.coefficients[key].coefficients, initial_parameters[key])
    np.testing.assert_array_equal(result.model.predict(dataset.train_sub_white_points)[:, :, 1], np.tile([0, 1, 0], (count, 1)))

    for i, point in enumerate(dataset.train_main_white_points):
        synced = sync_runtime(point, awb1[i], ccm1[i], awb, restored)
        predicted = dataset.train_sub_rgb[i] @ synced.sub_awb @ synced.sub_ccm
        target = dataset.train_main_rgb[i] @ awb1[i] @ ccm1[i]
        assert rgb_angular_error(predicted, target).max() < 1e-4

    # Check unseen white points as well as optimizer training residuals.
    for point, main, sub in zip(
        dataset.validation_main_white_points,
        dataset.validation_main_rgb,
        dataset.validation_sub_rgb,
    ):
        awb1_validation = awb_matrix_from_white_point(point)
        synced = sync_runtime(point, awb1_validation, dataset.main_ccm, awb, restored)
        np.testing.assert_allclose(
            sub @ synced.sub_awb @ synced.sub_ccm,
            main @ awb1_validation @ dataset.main_ccm,
            atol=1e-6,
        )


def test_zero_weights_exclude_poisoned_illuminants_and_color_patches(training_data) -> None:
    dataset, awb, initial = training_data
    count, patches = dataset.train_main_rgb.shape[:2]
    light_weight = np.ones(count)
    light_weight[-1] = 0
    patch_weight = np.ones((count, patches))
    patch_weight[:, 0] = 0
    clean = _refine(training_data, sample_weight=light_weight, patch_weight=patch_weight)
    poisoned = dataset.train_sub_rgb.copy()
    poisoned[-1, :, 0] += 100
    poisoned[:-1, 0, 2] += 100
    result = refine_ccm_model(
        initial, dataset.train_main_white_points, dataset.train_main_rgb, poisoned,
        awb, dataset.main_ccm, sample_weight=light_weight, patch_weight=patch_weight, l2=0,
    )

    assert result.report.active_illuminants == count - 1
    assert result.report.active_patches == (count - 1) * (patches - 1)
    for key in initial.coefficients:
        np.testing.assert_allclose(result.model.coefficients[key].coefficients, clean.model.coefficients[key].coefficients, atol=1e-9)


def test_shared_awb_and_patch_weights_match_broadcast_batches(training_data) -> None:
    dataset = training_data[0]
    count, patches = dataset.train_main_rgb.shape[:2]
    weight = np.linspace(0.5, 1.5, patches)
    shared = _refine(training_data, main_awb=np.eye(3), patch_weight=weight)
    batched = _refine(
        training_data,
        main_awb=np.repeat(np.eye(3)[None], count, axis=0),
        patch_weight=np.tile(weight, (count, 1)),
    )
    for key in shared.model.coefficients:
        np.testing.assert_allclose(shared.model.coefficients[key].coefficients, batched.model.coefficients[key].coefficients, atol=1e-9)


@pytest.mark.parametrize(
    "options",
    [
        {"angular_weight": np.nan},
        {"rgb_weight": -1},
        {"angular_weight": 0, "rgb_weight": 0},
        {"cond_max": np.inf},
        {"cond_max": 0},
        {"max_nfev": 0},
        {"max_nfev": True},
        {"sample_weight": np.zeros(36)},
        {"sample_weight": [-1] * 36},
        {"patch_weight": np.zeros(24)},
        {"patch_weight": [np.nan] * 24},
        {"main_awb": np.eye(2)},
    ],
)
def test_refinement_rejects_invalid_configuration(training_data, options) -> None:
    with pytest.raises(ValueError):
        _refine(training_data, **options)


def test_refinement_rejects_mismatched_patches(training_data) -> None:
    dataset, awb, model = training_data
    with pytest.raises(ValueError, match="matching"):
        refine_ccm_model(
            model, dataset.train_main_white_points, dataset.train_main_rgb,
            dataset.train_sub_rgb[:, :-1], awb, dataset.main_ccm,
        )


def test_singular_initial_model_is_rejected(training_data) -> None:
    dataset, awb, initial = training_data
    singular = CCMSyncModel({
        key: replace(surface, coefficients=np.zeros_like(surface.coefficients))
        for key, surface in initial.coefficients.items()
    })
    with pytest.raises(ValueError, match="Initial CCM model"):
        refine_ccm_model(
            singular, dataset.train_main_white_points, dataset.train_main_rgb,
            dataset.train_sub_rgb, awb, dataset.main_ccm,
        )
    with pytest.raises(ValueError, match="cond_max"):
        _refine(training_data, cond_max=1.01)


def test_singular_optimizer_trials_have_finite_penalties(training_data, monkeypatch) -> None:
    def optimizer(fun, initial, **kwargs):
        good = fun(initial)
        singular = fun(np.zeros_like(initial))
        assert good.shape == singular.shape
        assert np.all(np.isfinite(singular))
        assert np.linalg.norm(singular) > np.linalg.norm(good)
        return SimpleNamespace(success=True, x=initial, nfev=2, message="test")

    monkeypatch.setattr("scipy.optimize.least_squares", optimizer)
    result = _refine(training_data)
    assert result.report.initial_loss == result.report.final_loss


@pytest.mark.parametrize("success", [False, True])
def test_failed_or_invalid_optimizer_results_are_not_exported(training_data, monkeypatch, success) -> None:
    def optimizer(fun, initial, **kwargs):
        return SimpleNamespace(success=success, x=np.zeros_like(initial), nfev=1, message="test failure")

    monkeypatch.setattr("scipy.optimize.least_squares", optimizer)
    with pytest.raises(RuntimeError, match="did not converge|invalid model"):
        _refine(training_data)
