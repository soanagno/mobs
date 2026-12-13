"""Launch one registered MOBS benchmark case/method in a fresh cold subprocess."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
from mobs.cases import CANONICAL_METHODS, CASES, CPU, METHOD_ALIASES, REGISTRY, normalize_method
from mobs.core.runtime import ROOT, compilation_environment, write_json


def build_command(args):
    """Validate CLI options and construct the cold-subprocess argv and environment dictionary."""
    spec = REGISTRY[args.case]
    method = normalize_method(args.method)
    if method not in spec.methods:
        raise ValueError(
            f"Method '{method}' is not supported for '{spec.name}' (supported: {', '.join(spec.methods)})"
        )
    output = args.output.resolve()
    protocol = (args.protocol.resolve() if args.protocol is not None else (ROOT / spec.default_protocol))
    argv = [
        sys.executable,
        "-m",
        "mobs.cases.runner",
        "--case",
        spec.name,
        "--method",
        method,
        "--protocol",
        str(protocol),
        "--output",
        str(output),
    ]
    for option in ("nz", "nrefs"):
        value = getattr(args, option)
        if value is not None:
            if not (spec.problem == "stokes" and method == "numerical"):
                raise ValueError("Mesh overrides (--nz, --nrefs) apply only to Stokes FEM")
            argv.extend([f"--{option}", str(value)])
    for option, flag in (("fem_h", "--fem-h"), ("fem_dt", "--fem-dt")):
        value = getattr(args, option)
        if value is not None:
            if not (spec.problem == "lake" and method == "fem"):
                raise ValueError("Lake FEM overrides (--fem-h, --fem-dt) apply only to Lake --method fem")
            argv.extend([flag, str(value)])
    if args.slab_limit is not None:
        if not (spec.problem in ("ks", "lake") and spec.mode == "forward" and method == "mobs"):
            raise ValueError("--slab-limit applies only to MOBS forward controls for KS and Lake")
        argv.extend(["--slab-limit", str(args.slab_limit)])

    backend = spec.backends[method]
    env = compilation_environment(os.environ, args.compilation_cache)
    if args.cpu_control:
        if spec.problem != "stokes":
            raise ValueError("--cpu-control applies only to Stokes benchmarks")
        backend = CPU
        if method == "mobs":
            argv.append("--cpu-control")
        if args.cpu_control == "one_core":
            cores = os.sched_getaffinity(0)
            cpu = 4 if 4 in cores else min(cores)
            argv = ["taskset", "-c", str(cpu), *argv]
            env["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
        else:
            env.pop("XLA_FLAGS", None)
    env.update(
        JAX_PLATFORMS=backend,
        JAX_DEFAULT_MATMUL_PRECISION="highest",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    return argv, env, backend, method, protocol, output


def main():
    """Parse CLI arguments, print launch details, and execute the cold benchmark subprocess."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES, nargs="?")
    parser.add_argument(
        "--method",
        choices=[*CANONICAL_METHODS, *METHOD_ALIASES],
        default="mobs",
        help="Solver method: mobs (default; alias: quadrature), numerical, or fem (Lake P2 FEM+CN)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", type=Path, help="Override the case default JSON protocol")
    parser.add_argument("--compilation-cache", type=Path, help="Optional persistent JAX cache dir")
    parser.add_argument("--nz", type=int, help="Stokes FEM axial layer count (default 16 -> 3072 tets)")
    parser.add_argument("--nrefs", type=int, help="Stokes FEM disk refinement level (default 2)")
    parser.add_argument("--fem-h", type=float, help="Lake FEM target triangle size (default 0.16)")
    parser.add_argument("--fem-dt", type=float, help="Lake FEM Crank-Nicolson step size (default 0.005)")
    parser.add_argument("--slab-limit", type=int, help="Optional forward prefix slab limit")
    parser.add_argument("--cpu-control", choices=["one_core", "all_cores"])
    parser.add_argument("--list", action="store_true", help="List all registered cases and methods")
    parser.add_argument("--dry-run", action="store_true", help="Print subprocess command without running")
    args = parser.parse_args()

    if args.list:
        for name, spec in REGISTRY.items():
            methods = ", ".join(f"{m} ({spec.backends[m]})" for m in spec.methods)
            print(f"{name:22s}  [{methods}]  {spec.default_protocol}")
        return
    if not args.case or not args.output:
        parser.error("case and --output are required")
    try:
        argv, env, backend, method, protocol, output = build_command(args)
    except ValueError as error:
        parser.error(str(error))

    print(f"Backend: {backend}\nCommand: {' '.join(argv)}", flush=True)
    print(
        "Compilation cache: " + env.get("JAX_COMPILATION_CACHE_DIR", "disabled (cold run)"),
        flush=True,
    )
    if args.dry_run:
        return
    started = time.perf_counter()
    process = subprocess.run(argv, cwd=ROOT, env=env)
    if process.returncode == 0 and output.is_dir():
        write_json(
            output / "launch.json",
            dict(
                case=args.case,
                method=method,
                backend=backend,
                cpu_control=args.cpu_control,
                protocol=str(protocol),
                protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),
                compilation_cache_enabled=args.compilation_cache is not None,
                compilation_cache_directory=env.get("JAX_COMPILATION_CACHE_DIR"),
                elapsed_subprocess_seconds=time.perf_counter() - started,
                returncode=process.returncode,
            ),
        )
    if process.returncode:
        raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()
