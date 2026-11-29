"""CLI wrapper for controlled resource-monitoring calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apia.monitoring.calibration import run_controlled_calibration

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="runs/calibration")
    p.add_argument("--reps", type=int, default=2)
    args = p.parse_args()
    path = run_controlled_calibration(Path(args.out_dir), repetitions=args.reps)
    print(json.dumps({"calibration_csv": str(path)}, indent=2))
