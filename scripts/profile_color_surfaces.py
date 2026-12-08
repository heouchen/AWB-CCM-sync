#!/usr/bin/env python3
"""Reproduce training timing and shared-white-point inference allocation checks."""
from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awb_ccm_sync import (
    awb_matrix_from_white_point, normalize_rgb, rgb_angular_error, train_color_surfaces,
)
from awb_ccm_sync.metrics import relative_rgb_rmse
from awb_ccm_sync.spectral_simulation import generate_spectral_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--pixels", type=int, default=1280 * 720)
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(args.repeats, args.pixels, args.chunk_size) <= 0:
        parser.error("repeats, pixels and chunk-size must be positive.")

    data = generate_spectral_dataset(seed=13, noise_std=0.0005)
    inputs = (
        data.train_main_white_points, data.train_sub_white_points,
        data.train_main_rgb, data.train_sub_rgb, data.main_ccm,
    )
    durations = {False: [], True: []}
    trained = {}
    # Alternate order to reduce systematic timing bias.
    for repeat in range(args.repeats):
        for analytic in ((False, True) if repeat % 2 == 0 else (True, False)):
            gc.collect()
            start = time.perf_counter()
            trained[analytic] = train_color_surfaces(*inputs, analytic_jacobian=analytic)
            durations[analytic].append(time.perf_counter() - start)

    chain = awb_matrix_from_white_point(data.validation_main_white_points) @ data.main_ccm
    target = normalize_rgb(data.validation_main_rgb.reshape(-1, 3)).reshape(
        data.validation_main_rgb.shape
    ) @ chain
    metrics = {}
    for analytic, result in trained.items():
        points = result.awb_model.predict(data.validation_main_white_points, clip=True)
        output = result.model.predict(data.validation_sub_rgb, points) @ chain
        angles = rgb_angular_error(output, target)
        metrics[analytic] = {
            "mean_angle_deg": float(angles.mean()),
            "p95_angle_deg": float(np.percentile(angles, 95)),
            "relative_rgb_rmse": relative_rgb_rmse(output, target),
        }

    # Input allocation is excluded; tracked peaks include output and temporaries.
    rgb = np.resize(data.validation_sub_rgb[0], (args.pixels, 3))
    model = trained[True].model
    point = trained[True].awb_model.predict(data.validation_main_white_points[0], clip=True)
    inference = {}
    reference = None
    for label, chunk_size in (("single_batch", args.pixels), ("chunked", args.chunk_size)):
        times = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            output = model.predict(rgb, point, chunk_size=chunk_size)
            times.append(time.perf_counter() - start)
        if reference is None:
            reference = output
        else:
            np.testing.assert_allclose(output, reference, atol=1e-12, rtol=1e-12)
        del output
        gc.collect()
        tracemalloc.start()
        output = model.predict(rgb, point, chunk_size=chunk_size)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del output
        inference[label] = {
            "median_seconds": float(np.median(times)),
            "peak_tracked_bytes": peak,
            "chunk_size": chunk_size,
        }

    finite_time, analytic_time = (float(np.median(durations[value])) for value in (False, True))
    report = {
        "protocol": {
            "seed": 13, "repeats": args.repeats, "pixels": args.pixels,
            "inference_dtype": str(rgb.dtype), "inference_layout": "C contiguous",
            "inference_input": "Repeated patches from the first validation illuminant.",
            "platform": platform.platform(), "python_version": platform.python_version(),
            "numpy_version": np.__version__, "scipy_version": scipy.__version__,
            "timing": "Full training including cross-validation; alternating execution order; no warm-up.",
            "memory": "tracemalloc peak for inference output and temporaries; input excluded; not process RSS.",
            "scope": "Local measurements, dependent on hardware, libraries and load.",
        },
        "training": {
            "finite_difference_seconds": durations[False],
            "analytic_seconds": durations[True],
            "finite_difference_median_seconds": finite_time,
            "analytic_median_seconds": analytic_time,
            "time_reduction_fraction": 1 - analytic_time / finite_time,
            "final_refit_residual_calls": {
                ("analytic" if analytic else "finite_difference"): sum(
                    item["residual_calls"] for item in result.report["optimization"]
                ) for analytic, result in trained.items()
            },
        },
        "validation": {
            "finite_difference": metrics[False], "analytic": metrics[True],
            "absolute_difference": {
                key: abs(metrics[True][key] - metrics[False][key]) for key in metrics[True]
            },
        },
        "inference": {
            **inference,
            "max_absolute_difference": float(np.max(np.abs(
                model.predict(rgb, point, chunk_size=args.chunk_size) - reference
            ))),
            "peak_reduction_fraction": (
                1 - inference["chunked"]["peak_tracked_bytes"]
                / inference["single_batch"]["peak_tracked_bytes"]
            ),
        },
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
