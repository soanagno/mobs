"""Benchmark case registry, method aliases, backend defaults, and evaluator dispatch."""

from dataclasses import dataclass

GPU, CPU = "cuda", "cpu"
CANONICAL_METHODS = ("mobs", "numerical", "fem")
METHOD_ALIASES = {"quadrature": "mobs"}

EVALUATORS = {
    "ks": "mobs.cases.ks.evaluate",
    "lake": "mobs.cases.lake.evaluate",
    "stokes": "mobs.cases.stokes.evaluate",
    "kolmogorov": "mobs.cases.kolmogorov.evaluate",
}


@dataclass(frozen=True)
class CaseSpec:
    """Declarative specification for one registered PDE forward or inverse benchmark."""

    name: str
    problem: str
    mode: str
    default_protocol: str
    backends: dict[str, str]

    @property
    def methods(self):
        """Return the tuple of supported canonical methods for this case."""
        return tuple(self.backends)


def normalize_method(method):
    """Map CLI method aliases (such as 'quadrature') to their canonical method name."""
    return METHOD_ALIASES.get(method, method)


def _same_gpu(name, problem, mode, protocol):
    """Create a CaseSpec whose MOBS and numerical branches both target GPU."""
    return CaseSpec(name, problem, mode, protocol, {"mobs": GPU, "numerical": GPU})


def _gpu_vs_cpu(name, problem, mode, protocol, *, with_fem=False):
    """Create a CaseSpec whose MOBS branch targets GPU and comparators target CPU."""
    backends = {"mobs": GPU, "numerical": CPU}
    if with_fem:
        backends["fem"] = CPU
    return CaseSpec(name, problem, mode, protocol, backends)


REGISTRY = {
    spec.name: spec
    for spec in (
        # Kuramoto-Sivashinsky (1D chaotic, GPU MOBS vs GPU ETDRK4)
        _same_gpu("ks_forward", "ks", "forward", "configs/ks/forward.json"),
        _same_gpu("ks_clean500", "ks", "inverse", "configs/ks/clean500.json"),
        _same_gpu("ks_noisy500", "ks", "inverse", "configs/ks/noisy500.json"),
        _same_gpu("ks_initial_clean", "ks", "initial_state", "configs/ks/initial_clean.json"),
        _same_gpu("ks_initial_noisy", "ks", "initial_state", "configs/ks/initial_noisy.json"),
        # Taal Lake diffusion (2D irregular domain with island, GPU MOBS vs CPU CN & P2 FEM+CN)
        _gpu_vs_cpu("lake_forward", "lake", "forward", "configs/lake/forward.json"),
        _gpu_vs_cpu(
            "lake_source_forward", "lake", "source_forward", "configs/lake/source_clean.json", with_fem=True
        ),
        _gpu_vs_cpu(
            "lake_source_clean", "lake", "source", "configs/lake/source_clean.json", with_fem=True
        ),
        _gpu_vs_cpu(
            "lake_source_noisy", "lake", "source", "configs/lake/source_noisy.json", with_fem=True
        ),
        # 3D stenosed-pipe Stokes flow (GPU MOBS vs CPU curved P2/P1 FEM)
        _gpu_vs_cpu("stokes_forward", "stokes", "forward", "configs/stokes/forward.json"),
        _gpu_vs_cpu("stokes_inverse", "stokes", "inverse", "configs/stokes/inverse.json"),
        _gpu_vs_cpu("stokes_noisy", "stokes", "inverse", "configs/stokes/inverse_noisy.json"),
        # 2D Kolmogorov turbulent flow (GPU matrix-free MOBS vs GPU ETDRK4)
        _same_gpu("kolmogorov_forward", "kolmogorov", "forward", "configs/kolmogorov/forward.json"),
        _same_gpu("kolmogorov_inverse", "kolmogorov", "inverse", "configs/kolmogorov/inverse.json"),
        _same_gpu(
            "kolmogorov_noisy", "kolmogorov", "inverse", "configs/kolmogorov/inverse_noisy.json"
        ),
    )
}

CASES = list(REGISTRY)
