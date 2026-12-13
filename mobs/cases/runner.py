"""Unified cold-subprocess benchmark entry point dispatching all four PDE systems."""

import time

START = time.perf_counter()

import argparse
import json
from pathlib import Path
from mobs.cases import CASES, CANONICAL_METHODS, METHOD_ALIASES, REGISTRY, normalize_method
from mobs.core.runtime import ROOT, configure_runtime, session


def dispatch(spec, method, out, protocol, args):
    """Route a validated benchmark specification to its case solver module."""
    if spec.problem == "ks":
        from mobs.cases.ks.solver import run_ks_forward, run_ks_inverse

        if spec.mode == "forward":
            return run_ks_forward(out, protocol, method, START, slab_limit=args.slab_limit)
        return run_ks_inverse(out, protocol, spec.name, method, START)

    if spec.problem == "lake":
        from mobs.cases.lake.solver import run_lake_forward, run_lake_source

        if spec.mode == "forward":
            return run_lake_forward(out, protocol, method, START, slab_limit=args.slab_limit)
        return run_lake_source(
            out,
            protocol,
            method,
            START,
            forward_control=spec.mode == "source_forward",
            fem_h=args.fem_h,
            fem_dt=args.fem_dt,
        )

    if spec.problem == "stokes":
        if method == "numerical":
            from mobs.cases.stokes.fem import run_stokes_fem

            return run_stokes_fem(out, protocol, spec.mode, START, nrefs=args.nrefs, nz=args.nz)
        from mobs.cases.stokes.model import run_stokes_mobs

        return run_stokes_mobs(out, protocol, spec.mode, START, cpu_control=args.cpu_control)

    if spec.problem == "kolmogorov":
        from mobs.cases.kolmogorov.solver import run_kolmogorov

        return run_kolmogorov(
            out, protocol, spec.mode, method, START, coefficients=args.coefficients
        )

    raise ValueError(f"Unsupported problem: {spec.problem}")


def main():
    """Parse CLI arguments, initialize runtime/session provenance, and run one benchmark."""
    configure_runtime()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--method", choices=[*CANONICAL_METHODS, *METHOD_ALIASES], default="mobs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--nz", type=int)
    parser.add_argument("--nrefs", type=int)
    parser.add_argument("--fem-h", type=float)
    parser.add_argument("--fem-dt", type=float)
    parser.add_argument("--slab-limit", type=int)
    parser.add_argument("--cpu-control", action="store_true")
    parser.add_argument("--coefficients", type=float, nargs=3)
    args = parser.parse_args()

    spec = REGISTRY[args.case]
    method = normalize_method(args.method)
    if method not in spec.methods:
        parser.error(
            f"Method '{method}' is not supported for '{spec.name}' (supported: {', '.join(spec.methods)})"
        )
    protocol_path = (args.protocol or (ROOT / spec.default_protocol)).resolve()
    protocol = json.loads(protocol_path.read_text())
    with session(args.output, protocol=protocol_path, case=spec.name, method=method) as out:
        summary = dispatch(spec, method, out, protocol, args)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
