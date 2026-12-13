"""Reproduce and independently evaluate all paper benchmarks, ablations, and Kolmogorov profiling."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from mobs.cases import REGISTRY, normalize_method
from mobs.core.runtime import ROOT

PAPER_JOBS = [
    # Kuramoto-Sivashinsky (10 runs)
    dict(path="ks/forward/mobs", case="ks_forward", method="mobs"),
    dict(path="ks/forward/numerical", case="ks_forward", method="numerical"),
    dict(path="ks/clean500/mobs", case="ks_clean500", method="mobs"),
    dict(path="ks/clean500/numerical", case="ks_clean500", method="numerical"),
    dict(path="ks/noisy500/mobs", case="ks_noisy500", method="mobs"),
    dict(path="ks/noisy500/numerical", case="ks_noisy500", method="numerical"),
    dict(path="ks/initial_clean/mobs", case="ks_initial_clean", method="mobs"),
    dict(path="ks/initial_clean/numerical", case="ks_initial_clean", method="numerical"),
    dict(path="ks/initial_noisy/mobs", case="ks_initial_noisy", method="mobs"),
    dict(path="ks/initial_noisy/numerical", case="ks_initial_noisy", method="numerical"),
    # Taal Lake diffusion (10 runs: MOBS, modal CN, and boundary-fitted P2 FEM+CN)
    dict(path="lake/forward/mobs", case="lake_forward", method="mobs"),
    dict(path="lake/forward/numerical", case="lake_forward", method="numerical"),
    dict(path="lake/source_forward/mobs", case="lake_source_forward", method="mobs"),
    dict(path="lake/source_forward/numerical", case="lake_source_forward", method="numerical"),
    dict(path="lake/source_clean/mobs", case="lake_source_clean", method="mobs"),
    dict(path="lake/source_clean/numerical", case="lake_source_clean", method="numerical"),
    dict(path="lake/source_clean/fem", case="lake_source_clean", method="fem"),
    dict(path="lake/source_noisy/mobs", case="lake_source_noisy", method="mobs"),
    dict(path="lake/source_noisy/numerical", case="lake_source_noisy", method="numerical"),
    dict(path="lake/source_noisy/fem", case="lake_source_noisy", method="fem"),
    # 3D stenosed-pipe Stokes (6 runs; default nz=16 -> 3072-tet FEM comparator)
    dict(path="stokes/forward/mobs", case="stokes_forward", method="mobs"),
    dict(path="stokes/forward/numerical", case="stokes_forward", method="numerical"),
    dict(path="stokes/inverse/mobs", case="stokes_inverse", method="mobs"),
    dict(path="stokes/inverse/numerical", case="stokes_inverse", method="numerical"),
    dict(path="stokes/noisy/mobs", case="stokes_noisy", method="mobs"),
    dict(path="stokes/noisy/numerical", case="stokes_noisy", method="numerical"),
    # 2D Kolmogorov flow (6 runs)
    dict(path="kolmogorov/forward/mobs", case="kolmogorov_forward", method="mobs"),
    dict(path="kolmogorov/forward/numerical", case="kolmogorov_forward", method="numerical"),
    dict(path="kolmogorov/inverse/mobs", case="kolmogorov_inverse", method="mobs"),
    dict(path="kolmogorov/inverse/numerical", case="kolmogorov_inverse", method="numerical"),
    dict(path="kolmogorov/noisy/mobs", case="kolmogorov_noisy", method="mobs"),
    dict(path="kolmogorov/noisy/numerical", case="kolmogorov_noisy", method="numerical"),
]

SUPPORT_JOBS = [
    dict(
        path="support/ks/step4000/numerical",
        case="ks_clean500",
        method="numerical",
        protocol="configs/support/ks_step4000.json",
    ),
    dict(
        path="support/lake/radau_clean/mobs",
        case="lake_source_clean",
        method="mobs",
        protocol="configs/support/lake_radau_clean.json",
    ),
    dict(
        path="support/lake/radau_noisy/mobs",
        case="lake_source_noisy",
        method="mobs",
        protocol="configs/support/lake_radau_noisy.json",
    ),
    dict(
        path="support/kolmogorov/state_only/mobs",
        case="kolmogorov_forward",
        method="mobs",
        protocol="configs/kolmogorov/inverse.json",
    ),
    dict(
        path="support/kolmogorov/degree7_collocation/mobs",
        case="kolmogorov_forward",
        method="mobs",
        protocol="configs/support/kolmogorov_degree7_collocation.json",
    ),
    dict(
        path="support/kolmogorov/degree7_oversampled16_f64/mobs",
        case="kolmogorov_forward",
        method="mobs",
        protocol="configs/support/kolmogorov_degree7_oversampled16_f64.json",
    ),
    dict(
        path="support/kolmogorov/degree7_tight/mobs",
        case="kolmogorov_forward",
        method="mobs",
        protocol="configs/support/kolmogorov_degree7_tight.json",
    ),
    dict(
        path="support/kolmogorov/degree3_200/mobs",
        case="kolmogorov_forward",
        method="mobs",
        protocol="configs/support/kolmogorov_degree3_200.json",
        failure="unresolved full-horizon inner fit",
    ),
    dict(
        path="support/kolmogorov/fine_forward/numerical",
        case="kolmogorov_forward",
        method="numerical",
        protocol="configs/support/kolmogorov_fine_forward.json",
    ),
]


def _expected_metadata(job):
    """Resolve expected method, backend, protocol path, and protocol digest for a benchmark job."""
    spec = REGISTRY[job["case"]]
    method = normalize_method(job["method"])
    protocol = (ROOT / job.get("protocol", spec.default_protocol)).resolve()
    return dict(
        case=job["case"],
        method=method,
        backend=spec.backends[method],
        protocol=protocol,
        protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
    )


def completed(folder, job):
    """Return whether a benchmark job directory holds valid completed outputs matching the job spec."""
    if "failure" in job:
        status_path = folder / "run_status.json"
        if not status_path.is_file():
            return False
        status = json.loads(status_path.read_text())
        return job["failure"] in status.get("error", "")
    required = ("launch.json", "run_status.json", "summary.json", "checkpoint.npz", "evaluation.json")
    if not all((folder / name).is_file() for name in required):
        return False
    expected = _expected_metadata(job)
    launch = json.loads((folder / "launch.json").read_text())
    status = json.loads((folder / "run_status.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    metric = json.loads((folder / "evaluation.json").read_text())
    if (
        launch.get("returncode") != 0
        or launch.get("case") != expected["case"]
        or launch.get("method") != expected["method"]
        or launch.get("backend") != expected["backend"]
    ):
        return False
    if "protocol_sha256" in launch:
        if launch["protocol_sha256"] != expected["protocol_sha256"]:
            return False
    elif Path(launch.get("protocol", "")).resolve() != expected["protocol"]:
        return False
    return (
        status.get("status") == "completed"
        and summary.get("status") == "completed"
        and summary.get("complete_horizon", True) is True
        and status.get("complete_horizon", True) is True
        and summary.get("complete_domain", True) is True
        and metric.get("complete_reference_horizon", True) is True
    )


def run_job(job, root, *, resume=False):
    """Launch one benchmark job via run.py and evaluate it independently via evaluate.py."""
    folder = root / job["path"]
    if folder.exists() and any(folder.iterdir()):
        hint = (
            "remove the incomplete directory before resuming"
            if resume
            else "pass --resume or a fresh --output-root"
        )
        raise FileExistsError(f"Refusing to run into non-empty directory {folder}; {hint}")
    cmd = [
        sys.executable,
        "run.py",
        job["case"],
        "--method",
        job["method"],
        "--output",
        str(folder),
        *job.get("options", []),
    ]
    if "protocol" in job:
        cmd.extend(["--protocol", job["protocol"]])
    log = root.parent / "logs" / (job["path"].replace("/", "_") + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        if "failure" in job:
            status = json.loads((folder / "run_status.json").read_text())
            if not proc.returncode or job["failure"] not in status.get("error", ""):
                raise ValueError(f"Unexpected negative control outcome: {status}")
            return
        proc.check_returncode()
        subprocess.run(
            [sys.executable, "evaluate.py", str(folder)],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def run_developed_profile(root, resume=False):
    """Run Kolmogorov developed-flow profiling (measurements.json and optimizer_benchmark.json)."""
    folder = root / "support/developed_profile"
    if (
        resume
        and (folder / "measurements.json").is_file()
        and (folder / "optimizer_benchmark.json").is_file()
    ):
        return
    if folder.exists() and any(folder.iterdir()):
        hint = (
            "remove the incomplete directory before resuming"
            if resume
            else "pass --resume or a fresh --output-root"
        )
        raise FileExistsError(f"Refusing to run into non-empty directory {folder}; {hint}")
    control = root / "support/kolmogorov/fine_forward/numerical"
    log = root.parent / "logs/support_developed_profile.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        JAX_PLATFORMS="cuda",
        JAX_DEFAULT_MATMUL_PRECISION="highest",
        JAX_ENABLE_COMPILATION_CACHE="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    with log.open("w") as stream:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "mobs.studies.kolmogorov_benchmarks",
                "--control",
                str(control),
                "--output",
                str(folder),
            ],
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def collect_row(job, root):
    """Extract uniform accuracy, runtime, and stopping status from a completed job directory."""
    folder = root / job["path"]
    if "failure" in job:
        status = json.loads((folder / "run_status.json").read_text())
        return dict(
            path=job["path"],
            case=job["case"],
            method=job["method"],
            error=None,
            seconds=None,
            stop="expected_rejection",
            detail=status.get("error"),
        )
    if not completed(folder, job):
        raise RuntimeError(f"Refusing to collect incomplete or mismatched benchmark outputs in {folder}")
    launch = json.loads((folder / "launch.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    metric = json.loads((folder / "evaluation.json").read_text())
    seconds = summary.get("training_process_seconds", summary.get("process_seconds"))
    stop = (
        summary.get("outer_stop_reason")
        or summary.get("stop_reason")
        or summary.get("final_fit", {}).get("stop_reason", "completed")
    )
    metric_name = (
        "initial_amplitude_rl2"
        if "initial_amplitude_rl2" in metric
        else "global_rl2"
    )
    return dict(
        path=job["path"],
        case=job["case"],
        method=job["method"],
        error=metric[metric_name],
        error_metric=metric_name,
        global_rl2=metric["global_rl2"],
        seconds=seconds,
        subprocess_seconds=launch.get("elapsed_subprocess_seconds"),
        stop=stop,
    )


def verify_manifest():
    """Verify SHA-256 checksums of every dataset listed in data/manifest.json."""
    manifest = ROOT / "data/manifest.json"
    if manifest.exists():
        for name, digest in json.loads(manifest.read_text()).items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Input hash mismatch: {name}")


def main():
    """CLI entry point orchestrating paper benchmark reproduction sweeps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--group",
        choices=["all", "ks", "lake", "stokes", "kolmogorov", "others", "support"],
        default="all",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    verify_manifest()
    root = args.output_root.resolve()
    if args.group == "support":
        selected = list(SUPPORT_JOBS)
    else:
        selected = []
        for job in PAPER_JOBS:
            prefix = job["path"].split("/")[0]
            if args.group == "others" and prefix == "kolmogorov":
                continue
            if args.group not in ("all", "others") and prefix != args.group:
                continue
            selected.append(job)
        if args.group == "all":
            selected.extend(SUPPORT_JOBS)
    rows = []
    for job in selected:
        folder = root / job["path"]
        if not (args.resume and completed(folder, job)):
            print(f"Running {job['path']} ...", flush=True)
            run_job(job, root, resume=args.resume)
        row = collect_row(job, root)
        rows.append(row)
        if row["seconds"] is None:
            print(f"  DONE {row['path']:44s}  {row['stop']}", flush=True)
        else:
            print(
                f"  DONE {row['path']:44s}  rL2={row['error']:.4e}  time={row['seconds']:.2f}s  stop={row['stop']}",
                flush=True,
            )
    if args.group in ("all", "support"):
        print("Running support/developed_profile ...", flush=True)
        run_developed_profile(root, resume=args.resume)
        print("  DONE support/developed_profile", flush=True)
    out_summary = root.parent / f"results_{args.group}.json"
    out_summary.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"\nSaved summary to {out_summary}", flush=True)


if __name__ == "__main__":
    main()
