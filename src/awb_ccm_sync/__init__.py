"""Reference implementation for cross-module AWB/CCM synchronization."""

from .models import (
    AWBSyncModel,
    CCMSyncModel,
    SyncResult,
    awb_matrix_from_white_point,
    fit_local_ccm_matrix,
    normalize_rgb,
    solve_ccm2,
    sync_runtime,
)
from .metrics import rgb_angular_error, white_point_angular_error
from .polynomial import Polynomial2D, polynomial_terms
from .simulation import SimulationReport, run_synthetic_simulation
from .spectral_simulation import SpectralSimulationReport, run_spectral_simulation
from .training import CCMRefinementReport, CCMRefinementResult, refine_ccm_model
from .color_surfaces import (
    ColorSurfaceTrainingResult,
    ConditionalColorSyncModel,
    sync_color_runtime,
    train_color_surfaces,
)

__all__ = [
    "AWBSyncModel",
    "CCMSyncModel",
    "CCMRefinementReport",
    "CCMRefinementResult",
    "ColorSurfaceTrainingResult",
    "ConditionalColorSyncModel",
    "Polynomial2D",
    "SyncResult",
    "awb_matrix_from_white_point",
    "fit_local_ccm_matrix",
    "normalize_rgb",
    "polynomial_terms",
    "refine_ccm_model",
    "rgb_angular_error",
    "run_spectral_simulation",
    "run_synthetic_simulation",
    "solve_ccm2",
    "SimulationReport",
    "SpectralSimulationReport",
    "sync_runtime",
    "sync_color_runtime",
    "train_color_surfaces",
    "white_point_angular_error",
]
