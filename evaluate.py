"""Evaluate a completed benchmark run in an isolated CPU process; never used during fitting."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from mobs.cases import EVALUATORS
from mobs.core.runtime import ROOT


def main():
    """Dispatch independent CPU evaluation for a completed result directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed benchmark output directory")
    args = parser.parse_args()
    folder = args.folder.resolve()
    summary = json.loads((folder / "summary.json").read_text())
    problem = summary.get("problem")
    module = EVALUATORS.get(problem)
    if module is None:
        raise ValueError(f"No independent evaluator registered for problem '{problem}'")
    env = os.environ.copy()
    env.update(JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    raise SystemExit(
        subprocess.call(
            [sys.executable, "-m", module, "--folder", str(folder)],
            cwd=ROOT,
            env=env,
        )
    )


if __name__ == "__main__":
    main()
