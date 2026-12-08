from dataclasses import replace

import numpy as np

from awb_ccm_sync import polynomial_terms, run_spectral_simulation
from awb_ccm_sync.benchmark import (
    _mapping_outputs,
    compare_dataset,
    fit_output_mapping,
    inverse_distance_weights,
)
from awb_ccm_sync.spectral_simulation import generate_spectral_dataset


def test_full_matrix_inverse_fit_and_runtime_solve_recover_known_color_mapping() -> None:
    rng = np.random.default_rng(3)
    sub = np.concatenate(
        [rng.uniform(0.4, 1.8, (3, 20, 1)), np.ones((3, 20, 1)), rng.uniform(0.4, 1.8, (3, 20, 1))],
        axis=-1,
    )
    expected_inverse = np.array([[1.1, -0.02, 0.05], [0.08, 1.04, 0.03], [0.03, -0.01, 0.92]])
    awb1 = np.array([np.diag([gain, 1.0, 0.9]) for gain in (0.8, 1.0, 1.2)])
    awb2 = np.array([np.diag([gain, 1.0, 1.1]) for gain in (0.9, 1.1, 1.3)])
    ccm = np.array([[1.12, -0.06, -0.06], [-0.04, 1.1, -0.06], [-0.05, -0.08, 1.13]])
    targets = sub @ expected_inverse @ awb1 @ ccm
    fit = fit_output_mapping(
        sub, targets, awb1 @ ccm, chroma=False, l2=0.0, constant_index=None
    )
    np.testing.assert_allclose(fit.coefficients, expected_inverse, atol=1e-9)
    actual = _mapping_outputs(
        np.broadcast_to(np.linalg.inv(fit.coefficients), (3, 3, 3)), sub, awb2, awb1, ccm
    )
    np.testing.assert_allclose(actual, targets, atol=1e-9)


def test_output_mapping_recovers_quadratic_inverse_under_nonidentity_color_chain() -> None:
    rng = np.random.default_rng(17)
    points = rng.uniform(0.3, 1.6, size=(3, 24, 2))
    features = polynomial_terms(points.reshape(-1, 2), degree=2).reshape(3, 24, 6)
    coefficients = np.array([
        [0.1, 0.08], [0.85, 0.02], [0.03, 0.91],
        [0.04, -0.01], [0.03, 0.04], [-0.02, 0.02],
    ])
    chroma = features @ coefficients
    main_rgb = np.stack([chroma[..., 0], np.ones((3, 24)), chroma[..., 1]], axis=-1)
    chain = np.repeat(np.array([
        [1.1, -0.04, -0.02], [-0.01, 1.08, -0.03], [-0.02, -0.03, 1.12]
    ])[None], 3, axis=0)
    chain[:, 0, 0] *= np.array([0.8, 1.0, 1.2])
    result = fit_output_mapping(
        features, main_rgb @ chain, chain, chroma=True, l2=0.0, constant_index=0
    )
    unseen = polynomial_terms(rng.uniform(0.4, 1.5, size=(10, 2)), degree=2)
    np.testing.assert_allclose(unseen @ result.coefficients, unseen @ coefficients, atol=1e-8)
    assert result.final_loss < 1e-14


def test_interpolation_preserves_anchors_clips_queries_and_uses_four_neighbors() -> None:
    points = np.array([[0.5, 0.5], [0.5, 1.0], [1.0, 0.5], [1.0, 1.0], [1.5, 1.5]])
    query = np.array([[0.5, 0.5], [-1.0, -1.0], [0.8, 0.9]])
    weights = inverse_distance_weights(points, query)
    np.testing.assert_array_equal(weights[0], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(weights[1], weights[0])
    assert np.count_nonzero(weights[2]) == 4
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert np.all(weights >= 0)


def test_validation_colors_cannot_change_any_trained_model() -> None:
    dataset = generate_spectral_dataset(seed=13, noise_std=0.0005)
    clean = compare_dataset(dataset)
    perturbed = replace(
        dataset,
        validation_main_rgb=dataset.validation_main_rgb * np.array([1.2, 1.0, 0.8]),
        validation_sub_rgb=dataset.validation_sub_rgb * np.array([0.7, 1.0, 1.3]),
    )
    changed = compare_dataset(perturbed)
    for first, second in zip(clean, changed):
        assert first["method"] == second["method"]
        assert first["training"] == second["training"]
    assert any(
        abs(first["angle_mean_deg"] - second["angle_mean_deg"]) > 1
        for first, second in zip(clean, changed)
    )


def test_benchmark_reproduces_existing_spectral_runtime_metrics() -> None:
    dataset = generate_spectral_dataset(seed=13, noise_std=0.0005)
    methods = {row["method"]: row for row in compare_dataset(dataset)}
    reference = run_spectral_simulation(seed=13)
    np.testing.assert_allclose(
        [
            methods["proposed_hybrid"]["angle_mean_deg"],
            methods["proposed_hybrid"]["angle_p95_deg"],
            methods["proposed_hybrid"]["relative_rgb_rmse"],
            methods["proposed_coefficient"]["angle_mean_deg"],
        ],
        [
            reference.color_angle_mean_deg_synced,
            reference.color_angle_p95_deg_synced,
            reference.color_rmse_synced,
            reference.color_angle_mean_deg_coefficient,
        ],
        atol=1e-10,
    )
    optimized = methods["proposed_color_surfaces"]
    assert optimized["angle_mean_deg"] < min(
        row["angle_mean_deg"] for key, row in methods.items()
        if key not in ("proposed_color_surfaces", "color_surfaces_mean_selection")
    )
    previous = methods["color_surfaces_mean_selection"]
    np.testing.assert_allclose(
        [optimized[key] for key in ("angle_mean_deg", "angle_p95_deg", "relative_rgb_rmse")],
        [previous[key] for key in ("angle_mean_deg", "angle_p95_deg", "relative_rgb_rmse")],
        atol=1e-4, rtol=0,
    )
    assert optimized["relative_rgb_rmse"] < methods["chroma_polynomial_3_hybrid"]["relative_rgb_rmse"]
    assert optimized["angle_p95_deg"] < methods["proposed_hybrid"]["angle_p95_deg"]
