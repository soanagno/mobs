"""Runtime configuration, deterministic flags, provenance capture, and I/O helpers."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZIP_DEFLATED, ZipFile

for _env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_var] = "1"

ROOT = Path(__file__).resolve().parents[2]


def configure_runtime():
    """Enable float64 precision, deterministic GPU ops, and dynamic device allocation before JAX import."""
    os.environ["JAX_ENABLE_X64"] = "1"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    flags = os.environ.get("XLA_FLAGS", "").split()
    if "--xla_gpu_deterministic_ops=true" not in flags:
        flags.append("--xla_gpu_deterministic_ops=true")
    os.environ["XLA_FLAGS"] = " ".join(flags)


def compilation_environment(environment, cache_directory=None):
    """Build subprocess environment variables for cold runs or a persistent JAX compilation cache."""
    result = dict(environment)
    if cache_directory is None:
        result["JAX_ENABLE_COMPILATION_CACHE"] = "false"
        result.pop("JAX_COMPILATION_CACHE_DIR", None)
    else:
        result.update(
            JAX_ENABLE_COMPILATION_CACHE="true",
            JAX_COMPILATION_CACHE_DIR=str(Path(cache_directory).resolve()),
            JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
            JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
        )
    return result


def portable(path):
    """Return a repository-relative path string when inside ROOT, or the resolved absolute path otherwise."""
    resolved = Path(path).resolve()
    return str(resolved.relative_to(ROOT)) if resolved.is_relative_to(ROOT) else str(resolved)


def verified_hash(path, expected):
    """Compute and verify the SHA-256 checksum of an input file."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Checksum mismatch for {Path(path).name}")
    return digest


def fresh_directory(path):
    """Create a new output directory and refuse to overwrite a non-empty existing directory."""
    directory = Path(path)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"Output directory must be new or empty: {directory}")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(path, payload):
    """Write a JSON payload with stable key ordering and trailing newline."""
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def jsonl(path, **labels):
    """Return an append-only JSONL line writer that merges fixed metadata labels into each record."""
    target = Path(path)

    def write(row):
        """Append one JSON-encoded record to the log file."""
        with target.open("a") as stream:
            stream.write(json.dumps(dict(row, **labels)) + "\n")

    return write


def load_npz(path, expected_sha256, keys=None):
    """Verify SHA-256 and load arrays from an .npz archive into an in-memory dictionary."""
    import numpy as np

    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = (ROOT / resolved).resolve()
    digest = verified_hash(resolved, expected_sha256)
    with np.load(resolved) as archive:
        selected = archive.files if keys is None else keys
        data = {key: archive[key].copy() for key in selected}
    return data, resolved, digest


def capture_provenance(out, protocol=None):
    """Bundle repository Python and JSON sources into source.zip alongside a SHA-256 manifest."""
    out_dir = Path(out)
    paths = [*ROOT.glob("*.py"), *ROOT.glob("*.toml")]
    for folder in ("mobs", "configs"):
        folder_path = ROOT / folder
        if folder_path.is_dir():
            paths.extend(p for p in folder_path.rglob("*") if p.suffix in (".py", ".json"))
    manifest = {}
    with ZipFile(out_dir / "source.zip", "w", compression=ZIP_DEFLATED) as bundle:
        for path in sorted(paths):
            relative = str(path.relative_to(ROOT))
            payload = path.read_bytes()
            bundle.writestr(relative, payload)
            manifest[relative] = hashlib.sha256(payload).hexdigest()
    (out_dir / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if protocol is not None and Path(protocol).is_file():
        shutil.copy2(protocol, out_dir / "input_protocol.json")


@contextmanager
def session(output, *, protocol=None, **labels):
    """Open a fresh run directory with provenance capture and record run_status.json on failure."""
    out = fresh_directory(Path(output).resolve())
    capture_provenance(out, protocol)
    try:
        yield out
    except BaseException as error:
        write_json(
            out / "run_status.json",
            dict(status="failed", error=f"{type(error).__name__}: {error}", **labels),
        )
        raise


def require_backend(platform="gpu"):
    """Verify that all visible JAX devices match the requested execution platform."""
    import jax

    if any(device.platform != platform for device in jax.devices()):
        raise RuntimeError(f"This run requires the {platform} backend")


def execution_record(**extra):
    """Collect hardware, JAX version, precision, and cache metadata for execution.json."""
    import jax

    return dict(
        devices=[str(device) for device in jax.devices()],
        device=jax.devices()[0].device_kind,
        jax=jax.__version__,
        precision="float64" if jax.config.jax_enable_x64 else "float32",
        interpreter=sys.executable,
        persistent_cache=bool(
            jax.config.jax_enable_compilation_cache and jax.config.jax_compilation_cache_dir
        ),
        compilation_cache_dir=jax.config.jax_compilation_cache_dir,
        **extra,
    )


def finish(out, summary, status=None):
    """Write summary.json and run_status.json at the end of a completed run."""
    write_json(out / "summary.json", summary)
    write_json(out / "run_status.json", summary if status is None else status)


@dataclass(frozen=True)
class InnerAccuracy:
    """Validated inner stationarity, physical defect, and sensitivity residual tolerances."""

    gradient: float = 1e-10
    defect: float = 1e-3
    sensitivity: float = 1e-7

    def __post_init__(self):
        """Ensure all three inner accuracy tolerances are positive and finite."""
        values = (self.gradient, self.defect, self.sensitivity)
        if any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Inner accuracy targets must be positive and finite")

    @classmethod
    def from_quadrature(cls, settings):
        """Construct an InnerAccuracy instance from a protocol quadrature dictionary."""
        return cls(
            gradient=float(settings["inner_gradient_tolerance"]),
            defect=float(settings["max_inner_defect"]),
            sensitivity=float(settings.get("sensitivity_tol", 1e-7)),
        )


def fit_status(fit, *, state_resolved=True):
    """Build a status dictionary separating execution completion, primal resolution, and outer convergence."""
    return dict(
        status="completed",
        state_resolved=bool(state_resolved),
        outer_converged=bool(fit["success"]),
        outer_stop_reason=fit["stop_reason"],
    )


def noisy_observations(source, output, fraction=0.05, seed=20260716, *, key="velocity"):
    """Add seeded zero-mean Gaussian noise scaled to the clean data standard deviation and write an .npz file."""
    import numpy as np

    src_path, out_path = Path(source), Path(output)
    if out_path.exists():
        raise FileExistsError(out_path)
    if not np.isfinite(fraction) or fraction < 0:
        raise ValueError("Noise fraction must be finite and nonnegative")
    with np.load(src_path) as archive:
        data = {k: archive[k].copy() for k in archive.files}
    clean = data[key]
    scale = fraction * float(clean.std())
    data.update(
        noise_scale=np.float64(scale),
        noise_fraction_of_clean_population_sd=np.float64(fraction),
        seed=np.int64(seed),
        clean_sha256=np.str_(hashlib.sha256(src_path.read_bytes()).hexdigest()),
    )
    data[key] = clean + scale * np.random.default_rng(seed).standard_normal(clean.shape)
    with out_path.open("xb") as stream:
        np.savez_compressed(stream, **data)
    return scale, hashlib.sha256(out_path.read_bytes()).hexdigest()
