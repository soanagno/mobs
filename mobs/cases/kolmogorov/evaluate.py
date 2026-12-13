"""Independent CPU spectral vorticity/velocity evaluation writing uniform evaluation.json."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mobs  # noqa: F401
from mobs.core.runtime import ROOT, write_json


def spectral_errors(predicted, reference):
    """Compute Parseval-exact vorticity and Biot-Savart velocity squared error and norm sums."""
    mp, mr = (predicted.shape[0] - 1) // 2, (reference.shape[0] - 1) // 2
    if mp > mr:
        raise ValueError("Prediction band exceeds the stored reference band")
    padded = np.zeros_like(reference)
    padded[mr - mp : mr + mp + 1, : mp + 1] = predicted
    kx = 2.0 * np.pi * np.arange(mr + 1)[None]
    ky = 2.0 * np.pi * np.arange(-mr, mr + 1)[:, None]
    k2 = kx * kx + ky * ky
    inverse = np.where(k2 > 0, 1.0 / np.where(k2 > 0, k2, 1.0), 0.0)
    weight = np.r_[1.0, np.full(mr, 2.0)][None]
    error = weight * abs(padded - reference) ** 2
    norm = weight * abs(reference) ** 2
    return np.array([error.sum(), norm.sum(), (error * inverse).sum(), (norm * inverse).sum()])


def evaluate_kolmogorov(folder, reference=None):
    """Evaluate a completed Kolmogorov checkpoint on CPU and write uniform evaluation.json."""
    out = Path(folder).resolve()
    if (out / "evaluation.json").exists():
        raise FileExistsError("Evaluation finalized")
    ref_path = Path(reference or (ROOT / "data/kolmogorov/reference.npz")).resolve()
    status = json.loads((out / "run_status.json").read_text())
    if status["status"] != "completed":
        raise ValueError("A complete exported Kolmogorov trajectory is required")
    with np.load(out / "checkpoint.npz") as f:
        predicted = f["snapshot_spectra"].copy()
        times = f["snapshot_times"].copy()
        theta = f["inferred_coefficients"].copy()
        offset = float(f["offset"])
        if bool(f["snapshot_resets"]):
            raise ValueError("Full-horizon benchmark prohibits snapshot resets")
    with np.load(ref_path) as f:
        rt = f["times"].copy()
        indices = []
        for t in times:
            pick = np.flatnonzero(np.isclose(rt, t, atol=1e-14, rtol=0))
            if len(pick) != 1:
                raise ValueError("Checkpoint times do not match stored reference times")
            indices.append(int(pick[0]))
        exact = f["spectra"][indices].copy()
        beyond = f["beyond_sq"][indices].copy()
        truth = np.array([float(f["nu"]), float(f["force_amplitude"]), 0.0])
        if float(f["offset"]) != offset:
            raise ValueError("Reference sampling offset differs")
    sums = np.stack([spectral_errors(p, r) for p, r in zip(predicted, exact)])
    sums[:, :2] += beyond[:, None]
    ve, vn, ue, un = sums.T
    global_vorticity = float(np.sqrt(ve.sum() / vn.sum()))
    global_velocity = float(np.sqrt(ue.sum() / un.sum()))
    full = (
        len(times) == len(rt)
        and bool(np.all(np.diff(times) > 0))
        and bool(np.isclose(times[0], 0.0, atol=1e-14, rtol=0))
        and bool(np.isclose(times[-1], rt[-1], atol=1e-14, rtol=0))
    )
    metrics = dict(
        problem="kolmogorov",
        global_rl2=global_vorticity,
        space_time_rl2=global_vorticity,
        velocity_space_time_rl2=global_velocity,
        final_time_rl2=float(np.sqrt(ve[-1] / vn[-1])),
        trapezoid_vorticity_rl2=float(np.sqrt(np.trapezoid(ve, times) / np.trapezoid(vn, times))),
        time_bounds=times[[0, -1]].tolist(),
        snapshots=len(times),
        complete_reference_horizon=bool(full),
        vorticity_per_time=np.sqrt(ve / vn).tolist(),
        velocity_per_time=np.sqrt(ue / un).tolist(),
        snapshot_times=times.tolist(),
        coefficients=theta.tolist(),
        evaluation_truth=truth.tolist(),
        viscosity_relative_error=float(abs(theta[0] / truth[0] - 1.0)),
        forcing_vector_relative_error=float(
            np.linalg.norm(theta[1:] - truth[1:]) / np.linalg.norm(truth[1:])
        ),
        reaches_global_vorticity_target=bool(full and global_vorticity <= 1e-4),
        reference_used_in_fit=False,
        snapshot_resets=False,
        reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        checkpoint_sha256=hashlib.sha256((out / "checkpoint.npz").read_bytes()).hexdigest(),
    )
    write_json(out / "evaluation.json", metrics)
    return metrics


def main():
    """CLI entry point for independent Kolmogorov post-run evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "data/kolmogorov/reference.npz")
    args = parser.parse_args()
    print(json.dumps(evaluate_kolmogorov(args.folder, args.reference), indent=2))


if __name__ == "__main__":
    main()
