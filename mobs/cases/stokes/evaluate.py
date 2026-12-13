"""Independent CPU velocity rL2 and divergence evaluator for both MOBS and FEM Stokes runs."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mobs  # noqa: F401
from mobs.core.runtime import ROOT, portable, write_json
from mobs.cases.stokes.fem import numerical_field
from mobs.cases.stokes.model import VELOCITY_SCALE, spectral_divergence, spectral_field


def evaluate_stokes(folder):
    """Evaluate a completed Stokes checkpoint (MOBS or P2/P1 FEM) against data/stokes/validation.npz."""
    out = Path(folder).resolve()
    if (out / "evaluation.json").exists():
        raise FileExistsError("Evaluation finalized")
    summary = json.loads((out / "summary.json").read_text())
    if summary["status"] != "completed":
        raise RuntimeError("Stokes evaluation requires a completed run")
    with np.load(out / "checkpoint.npz") as saved:
        ck = {k: saved[k].copy() for k in saved.files}
    val_path = ROOT / "data/stokes/validation.npz"
    with np.load(val_path) as saved:
        validation = {k: saved[k].copy() for k in saved.files}
    meta = json.loads((ROOT / "data/stokes/metadata.json").read_text())

    points = validation["full_points"]
    truth = validation["full_velocity"]
    weights = validation["full_weights"]
    common_points = validation["common_points"]
    common_truth = validation["common_velocity"]
    common_weights = validation["common_weights"]

    is_fem = "coordinates" in ck
    if is_fem:
        prediction, divergence = numerical_field(ck, points, with_divergence=True)
        common_pred = numerical_field(ck, common_points, with_divergence=False)
    else:
        prediction = spectral_field(ck, points)
        divergence = spectral_divergence(ck, points)
        common_pred = spectral_field(ck, common_points)

    norm = lambda field, w: float(np.sqrt(np.sum(w[:, None] * field * field)))
    error = prediction - truth
    relative = norm(error, weights) / norm(truth, weights)
    common_relative = norm(common_pred - common_truth, common_weights) / norm(
        common_truth, common_weights
    )
    mode = summary.get("mode", "forward")
    info = dict(
        problem="stokes",
        method=summary.get("method"),
        global_rl2=relative,
        velocity_rl2=relative,
        full_velocity_rl2=relative,
        common_velocity_rl2=common_relative,
        alpha=float(ck["alpha"]),
        alpha_true=meta["alpha_true"],
        alpha_relative_error=abs(float(ck["alpha"]) / meta["alpha_true"] - 1.0),
        process_seconds=summary["training_process_seconds"],
        field_scope="Full true-domain velocity validation"
        if mode == "inverse"
        else "Full true-domain prescribed-shape forward",
        evaluation_points=len(points),
        field_components=3,
        maximum_velocity_error=float(np.max(np.abs(error))),
        reference_used_in_fit=False,
        dimensionless_divergence_rms=float(
            np.sqrt(np.dot(weights, divergence**2) / weights.sum()) / VELOCITY_SCALE
        ),
    )
    np.savez_compressed(
        out / "comparison.npz",
        points=points,
        weights=weights,
        prediction=prediction,
        reference=truth,
    )
    write_json(out / "evaluation.json", info)
    write_json(
        out / "evaluation_inputs_sha256.json",
        {
            portable(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), out / "checkpoint.npz", val_path)
        },
    )
    return info


def main():
    """CLI entry point for independent Stokes post-run evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate_stokes(args.folder), indent=2), flush=True)


if __name__ == "__main__":
    main()
