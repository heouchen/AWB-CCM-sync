#!/usr/bin/env python3
"""Run the method comparison, including train-selected nonlinear color sync."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awb_ccm_sync.benchmark import main


if __name__ == "__main__":
    raise SystemExit(main())
