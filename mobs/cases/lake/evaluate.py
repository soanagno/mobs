"""Independent CPU field evaluation for MOBS, modal Crank-Nicolson, and P2 FEM+CN lake runs."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mobs  # noqa: F401
from mobs.core.basis import cheb_2d
from mobs.core.runtime import ROOT, portable, write_json
from mobs.cases.lake.geometry import initial_parameters, lake_polygon
from mobs.cases.lake.solver import lake_field


def _reconstruct_fem_field(ck, xy, times):
    """Probe saved P2 FEM nodal trajectories at reference points xy and linearly interpolate in time."""
    from skfem import Basis, ElementTriP2, MeshTri

    mesh = MeshTri(np.ascontiguousarray(ck["mesh_points"]), np.ascontiguousarray(ck["mesh_triangles"]))
    basis = Basis(mesh, ElementTriP2())
    probes = basis.probes(xy.T).tocsr()
    t_saved = np.asarray(ck["times"], dtype=np.float64)
    nodal = np.asarray(ck["nodal_states"], dtype=np.float64)
    sampled = nodal @ probes.T
    return np.column_stack(
        [np.interp(times, t_saved, sampled[:, j]) for j in range(sampled.shape[1])]
    )


def evaluate_lake(folder):
    """Evaluate a completed lake checkpoint (MOBS, modal CN, or P2 FEM+CN) against data/lake/reference.npz."""
    out = Path(folder).resolve()
    if (out / "evaluation.json").exists():
        raise FileExistsError("Evaluation finalized")
    cfg = json.loads((out / "protocol.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    if summary["status"] != "completed":
        raise ValueError("Lake evaluation requires a completed run")
    ref_path = ROOT / "data/lake/reference.npz"
    with np.load(ref_path) as ref, np.load(out / "checkpoint.npz") as ck_archive:
        xy, times, reference = ref["xy"].copy(), ref["times"].copy(), ref["reference"].copy()
        ck = {k: ck_archive[k].copy() for k in ck_archive.files}

    is_fem = "nodal_states" in ck
    exact_diff_rms = None
    if is_fem:
        prediction = _reconstruct_fem_field(ck, xy, times)
    else:
        features = cheb_2d(xy, int(ck["spatial_degree"]))[0] @ ck["space_map"]
        lift = cheb_2d(xy, int(ck["lift_degree"]))[0] @ ck["lift_raw"]
        if "coefficients" in ck:
            prediction = lake_field(ck, xy, times, features=features, lift=lift)
        elif "states" in ck:
            states = ck["states"]
            if cfg.get("mode") == "source":
                states = np.column_stack([np.interp(times, ck["times"], col) for col in states.T])
            else:
                np.testing.assert_allclose(ck["times"], times, atol=1e-13)
            prediction = lift[None] + states @ features.T
        else:
            raise ValueError("Unrecognized lake checkpoint representation")
        exact = []
        for t in times:
            state = (
                np.exp(-summary["parameter"] * (t - times[0]) * ck["eigenvalues"]) * ck["initial"]
                if cfg.get("mode") == "source"
                else np.expm1(-summary["parameter"] * (t - times[0]) * ck["eigenvalues"])
                * ck["forcing"]
                / ck["eigenvalues"]
            )
            exact.append(lift + features @ state)
        exact_diff_rms = float(np.sqrt(np.mean((prediction - np.asarray(exact)) ** 2)))

    weights = np.r_[np.diff(times)[0] / 2.0, (times[2:] - times[:-2]) / 2.0, np.diff(times)[-1] / 2.0]
    norm = lambda field: np.sqrt(np.sum(weights[:, None] * field * field))
    error = prediction - reference
    info = dict(
        problem="lake",
        method=summary["method"],
        global_rl2=float(norm(error) / norm(reference)),
        global_contrast_rl2=float(norm(error) / norm(reference - 1.0)),
        initial_rl2=float(np.linalg.norm(error[0]) / np.linalg.norm(reference[0])),
        final_rl2=float(np.linalg.norm(error[-1]) / np.linalg.norm(reference[-1])),
        parameter=float(summary["parameter"]),
        true_parameter=0.1,
        coefficient_relative_error=abs(float(summary["parameter"]) / 0.1 - 1.0),
        process_seconds=summary["training_process_seconds"],
        success=summary.get("success", True),
        stop_reason=summary.get("stop_reason", "fixed_coefficient_forward"),
        outer_iterations=summary.get("iterations", 0),
        gradient_inf=summary.get("gradient_inf"),
        observation_rmse=float(np.sqrt(2.0 * summary.get("data_loss", 0.0))),
        field_scope="Full 0..1 release monitoring trajectory"
        if cfg.get("mode") == "source"
        else "Full 0..1 forward trajectory",
        reference_used_in_fit=False,
        evaluation_reference_sha256=hashlib.sha256(ref_path.read_bytes()).hexdigest(),
    )
    if exact_diff_rms is not None:
        info["time_representation_difference_rms"] = exact_diff_rms
    if is_fem:
        for key in ("triangles", "dofs", "dt"):
            if key in summary:
                info[key] = summary[key]
    if cfg.get("mode") == "source":
        true = initial_parameters(lake_polygon())
        truth_parameters = np.array([0.1, *true["centre"], true["amplitude"], true["sigma"]])
        inferred = np.asarray(ck["release_parameters"], dtype=np.float64)
        info.update(
            parameter_names=["kappa", "x0", "y0", "amplitude", "sigma"],
            inferred_parameters=inferred.tolist(),
            truth_parameters=truth_parameters.tolist(),
            parameter_errors=(inferred - truth_parameters).tolist(),
        )
        if "parameter_standard_errors" in summary:
            se = np.asarray(summary["parameter_standard_errors"], dtype=np.float64)
            info.update(
                parameter_standard_errors=se.tolist(),
                error_over_standard_error=((inferred - truth_parameters)[: len(se)] / se).tolist(),
                estimated_noise_standard_deviation=summary["estimated_noise_standard_deviation"],
            )
    np.savez_compressed(
        out / "comparison.npz",
        xy=xy,
        times=times,
        prediction=prediction,
        reference=reference,
        rl2=np.linalg.norm(error, axis=1) / np.linalg.norm(reference, axis=1),
    )
    write_json(out / "evaluation.json", info)
    write_json(
        out / "evaluation_inputs_sha256.json",
        {
            portable(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), ref_path, out / "checkpoint.npz")
        },
    )
    return info


def main():
    """CLI entry point for independent lake post-run evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate_lake(args.folder), indent=2))


if __name__ == "__main__":
    main()
