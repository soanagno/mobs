"""Independent CPU field and initial-condition evaluation for completed KS runs."""

import argparse
import json
from pathlib import Path
import numpy as np
import mobs  # noqa: F401
from mobs.core.runtime import ROOT, write_json
from mobs.cases.ks.model import initial_state, reconstruct_field, time_window


def evaluate_ks(folder):
    """Evaluate a completed KS checkpoint on CPU against data/ks/reference.npz."""
    out = Path(folder).resolve()
    if (out / "evaluation.json").exists():
        raise FileExistsError("Evaluation already exists")
    summary = json.loads((out / "summary.json").read_text())
    if summary["status"] != "completed":
        raise ValueError("KS evaluation requires a completed run")
    with (
        np.load(ROOT / "data/ks/reference.npz") as ref,
        np.load(out / "checkpoint.npz") as ck,
    ):
        bounds = time_window(ck)
        keep = (ref["plot_x1"] >= bounds[0] - 1e-13) & (ref["plot_x1"] <= bounds[1] + 1e-13)
        times = ref["plot_x1"][keep]
        if not times.size:
            raise ValueError("No reference times in the solved KS window")
        truth = ref["plot_u"][:, keep]
        prediction = reconstruct_field(ck, ref["plot_x0"], times)
        errors = np.linalg.norm(prediction - truth, axis=0) / np.linalg.norm(truth, axis=0)
        result = dict(
            status="completed",
            problem="ks",
            global_rl2=float(np.linalg.norm(prediction - truth) / np.linalg.norm(truth)),
            final_time_rl2=float(errors[-1]),
            time_window=list(bounds),
            reference_used_in_fit=False,
        )
        if "inferred_initial_amplitudes" in ck:
            modes = int(ck["modes"])
            select = np.asarray(ck["initial_mode_index"], dtype=int)
            truth_ic = initial_state(modes)[select]
            inferred_ic = np.asarray(ck["inferred_initial_amplitudes"], dtype=np.float64)
            ic_err = inferred_ic - truth_ic
            result.update(
                initial_amplitude_max_error=float(np.max(np.abs(ic_err))),
                initial_amplitude_rl2=float(np.linalg.norm(ic_err) / np.linalg.norm(truth_ic)),
            )
    np.savez_compressed(
        out / "comparison.npz",
        times=times,
        prediction=prediction,
        reference=truth,
        rl2=errors,
    )
    write_json(out / "evaluation.json", result)
    return result


def main():
    """CLI entry point for independent KS post-run evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate_ks(args.folder), indent=2))


if __name__ == "__main__":
    main()
