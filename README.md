# MOBS: Meshfree Optimization-Based Solvers

## Citation

@misc{2612.meshfree-optimization-based-solvers,
      title={Meshfree Optimization-Based Solvers: Spectral Performance for Forward and Inverse PDE Problems},
      author={Sokratis J. Anagnostopoulos and Nikolaos Stergiopulos},
      year={2026},
      publisher={alphaXiv},
      url={[https://www.alphaxiv.org/abs/2612.meshfree-optimization-based-solvers](https://www.alphaxiv.org/pdf/2612.meshfree-optimization-based-solvers)},
}

## Description

**MOBS (Meshfree Optimization-Based Solvers)** is a compact, self-contained JAX/Python benchmark suite for forward simulation and inverse PDE identification using lifted polynomial/Fourier bases, causal time slabs, exact or matrix-free second-order inner solvers, audited implicit sensitivities, and a shared outer trust-region Gauss-Newton optimizer.

All four manuscript benchmarks—1D chaotic **Kuramoto-Sivashinsky**, 2D irregular-domain **Taal Lake diffusion**, 3D deforming **stenosed-pipe Stokes**, and 2D turbulent **Kolmogorov flow**—are implemented alongside strong conventional comparators (**ETDRK4**, **Crank-Nicolson**, and **curved P2/P1 and P2 `scikit-fem` finite elements**) under strict reference isolation.

![Stokes pipe flow example. run.py predicts flow from a known pipe shape or fits the narrowing to velocity observations. evaluate.py compares the saved solution with the full reference and writes evaluation.json. reproduce.py automates both steps for multiple cases.](docs/architecture.png)

---

## Benchmark Summary

MOBS matches comparator field accuracy across all 12 main forward and inverse tasks and is faster in **5 of 12** tasks (**3 of 8** same-GPU comparisons on Kuramoto-Sivashinsky and **2 of 2** GPU-vs-1-thread-CPU comparisons on 3D stenosed-pipe Stokes), while running **800–1000× faster** than published PINNs on forward Kuramoto-Sivashinsky and Kolmogorov benchmarks.

| System & Task | MOBS (GPU) Error | MOBS Time (s) | Comparator | Comparator Error | Comparator Time (s) |
|---|---:|---:|---|---:|---:|
| **KS** — Forward | `2.77e-08` | 6.59 | ETDRK4 (GPU, 16k steps) | `3.41e-08` | 8.97 |
| **KS** — 3 PDE parameters (clean) | `7.87e-10` | 16.55 | ETDRK4 (GPU, 16k steps) | `4.99e-09` | 37.53 |
| **KS** — 3 PDE parameters (5% noise) | `5.57e-03` | 26.96 | ETDRK4 (GPU, 1k steps) | `5.57e-03` | 21.75 |
| **KS** — 17 initial amplitudes (clean) | `1.33e-09` | 17.56 | ETDRK4 (GPU, 16k steps) | `1.33e-09` | 42.79 |
| **KS** — 17 initial amplitudes (5% noise) | `7.06e-03` | 50.70 | ETDRK4 (GPU, 1k steps) | `7.02e-03` | 25.81 |
| **Lake** — 5 release params (clean) | `9.69e-04` | 3.00 | Modal CN (1-thread CPU) | `9.69e-04` | 2.49 |
| **Lake** — 5 release params (5% noise) | `9.90e-04` | 2.93 | Modal CN (1-thread CPU) | `9.90e-04` | 2.48 |
| **Stokes** — Stenosis depth (clean) | `5.14e-03` | 1.38 | P2/P1 FEM (1-thread CPU, 3072 tets) | `5.35e-03` | 5.94 |
| **Stokes** — Stenosis depth (5% noise) | `5.78e-03` | 1.37 | P2/P1 FEM (1-thread CPU, 3072 tets) | `5.48e-03` | 4.69 |
| **Kolmogorov** — Forward | `4.91e-05` | 39.52 | ETDRK4 (GPU, 4800 steps) | `2.51e-05` | 13.14 |
| **Kolmogorov** — $\nu, a, b$ (clean) | `4.23e-05` | 125.5 | ETDRK4 (GPU, 4800 steps) | `2.51e-05` | 52.95 |
| **Kolmogorov** — $\nu, a, b$ (5% noise) | `1.02e-02` | 622.3 | ETDRK4 (GPU, 4800 steps) | `1.02e-02` | 317.4 |

> **Error metric note:** All rows report space-time/field `global_rl2` (vorticity for Kolmogorov, velocity for Stokes) except the two KS 17-initial-amplitude rows, which report `initial_amplitude_rl2` to match manuscript Table 1 (their field `global_rl2` values are `1.00e-08` clean on $[0,0.2]$ and `1.33e-02` noisy on $[0,1]$).
>
> **Lake boundary-fitted P2 FEM + CN comparator:** Available directly via `--method fem` on `lake_source_clean`, `lake_source_noisy`, and `lake_source_forward` (`rL2 ≈ 3.07e-4` in `0.832 s` clean and `7.97e-4` in `0.737 s` noisy on 1-thread CPU, evaluated by the same isolated CPU evaluator).

---

## Repository Structure

```text
├── run.py                           # Cold-subprocess CLI launcher (--method mobs|numerical|fem)
├── evaluate.py                      # Independent 1-thread CPU post-run evaluator (writes evaluation.json)
├── reproduce.py                     # Full paper sweep, ablations, and Kolmogorov profiling
├── mobs/
│   ├── core/
│   │   ├── runtime.py               # x64/deterministic GPU setup, SHA-256 checks, provenance bundle, I/O
│   │   ├── basis.py                 # 1D/2D Chebyshev & Fourier bases, exact lifts, uniform/Gauss/Radau rules
│   │   ├── linear.py                # Newton/LU, guarded linear_root, causal_scan, audited root_tangents
│   │   ├── matrixfree.py            # Signed-VJP block-Cholesky D, float32-Krylov GN CG, 1st-order tangents
│   │   ├── etd.py                   # Real-phi & contour-quadrature ETDRK4 tables and steppers
│   │   └── outer.py                 # Trust-region Gauss-Newton (minimize), StateOracle, linearized SEs
│   ├── cases/
│   │   ├── __init__.py              # Single-source-of-truth case registry & backend mapping
│   │   ├── runner.py                # Unified subprocess entry point for all four systems
│   │   ├── ks/                      # 1D Kuramoto-Sivashinsky (MOBS Newton/LU vs ETDRK4)
│   │   ├── lake/                    # 2D Taal Lake diffusion (MOBS QR vs Modal CN & P2 FEM+CN)
│   │   ├── stokes/                  # 3D stenosed-pipe Stokes (MOBS mapped LU vs 3072-tet P2/P1 FEM)
│   │   └── kolmogorov/              # 2D Kolmogorov flow (MOBS matrix-free f32-CG GN vs ETDRK4)
│   └── studies/
│       └── kolmogorov_benchmarks.py # Error split, mixed-precision sensitivity speedup, & GPU optimizer benchmark
├── configs/                         # Schema-consistent JSON protocols (outer.json, 4 systems, support/)
├── data/                            # 16 immutable synthetic observations & references (pinned in manifest.json)
├── docs/                            # Flowchart generator (make_flowchart.py -> architecture.png)
└── tests/                           # CPU unit, parity, FD-sensitivity, and CLI contract tests
```

---

## Quickstart

### Installation

Requires Python 3.12+. Install JAX with CUDA support for GPU runs (see the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html)), then install the package in editable mode:

```bash
pip install -e ".[dev]"
```

### Run Unit & Parity Tests (CPU)

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 python -m pytest -q
```

### Launch a Single Benchmark & Independently Evaluate It

Every run launches in a fresh cold subprocess (no cross-run JIT cache unless `--compilation-cache` is supplied) and writes a `checkpoint.npz` from its final accepted iterate. Reference fields are **never** loaded during fitting; `evaluate.py` verifies the saved checkpoint in an isolated 1-thread CPU subprocess and writes uniform `evaluation.json` metrics (`global_rl2`, parameter errors, and divergence/IC audits).

```bash
# List all registered cases, methods, default backends, and protocols
python run.py --list

# Kuramoto-Sivashinsky clean 3-parameter inverse (MOBS on GPU)
python run.py ks_clean500 --method mobs --output results/ks_clean_mobs
python evaluate.py results/ks_clean_mobs

# Taal Lake 5-parameter release: MOBS (GPU), Modal CN (CPU), or boundary-fitted P2 FEM+CN (CPU)
python run.py lake_source_clean --method mobs      --output results/lake_mobs
python run.py lake_source_clean --method numerical --output results/lake_cn
python run.py lake_source_clean --method fem       --output results/lake_fem
python evaluate.py results/lake_fem

# 3D Stokes stenosis depth: MOBS (GPU) vs matched-accuracy curved P2/P1 FEM (CPU, 3072 tets)
python run.py stokes_inverse --method mobs      --output results/stokes_mobs
python run.py stokes_inverse --method numerical --output results/stokes_fem
python evaluate.py results/stokes_fem

# Supporting protocol override (e.g. L-stable Gauss-Radau collocation on Lake)
python run.py lake_source_clean --method mobs \
    --protocol configs/support/lake_radau_clean.json \
    --output results/lake_radau
python evaluate.py results/lake_radau
```

### Reproduce Full Paper Sweeps & Studies

```bash
# Reproduce all 4 systems, supporting ablations, and Kolmogorov developed-flow profiling
python reproduce.py --output-root results/repro/cases

# Run one system or group only: ks | lake | stokes | kolmogorov | others | support | all
python reproduce.py --group stokes --output-root results/repro/cases

# Resume an interrupted sweep without overwriting completed runs
python reproduce.py --resume --output-root results/repro/cases
```

---

## License

Released under the [MIT License](LICENSE). Copyright © 2026 Sokratis J. Anagnostopoulos.
