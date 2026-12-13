"""Parity, finite-difference sensitivity, and CLI contract tests across all four benchmark systems."""

import subprocess
import sys
import numpy as np
import mobs  # noqa: F401
from mobs.cases import REGISTRY
from mobs.core.runtime import ROOT, InnerAccuracy
import jax.numpy as jnp


def _fd_grad(fn, q, eps=1e-6):
    """Compute central finite-difference gradient of scalar function fn at vector q."""
    q = np.asarray(q, dtype=np.float64)
    grad = np.zeros_like(q)
    for i in range(len(q)):
        dq = np.zeros_like(q)
        dq[i] = eps
        grad[i] = (fn(q + dq) - fn(q - dq)) / (2.0 * eps)
    return grad


def test_ks_parity_oracles_and_checkpoint_reuse(tmp_path):
    """Verify KS ETDRK4 parity, MOBS/ETDRK4 FD sensitivities, spatial_points respect, and 2-JIT export."""
    from mobs.cases.ks.model import KSModel, SpectralETDRK4, initial_state
    from mobs.cases.ks.solver import (
        KSInitialOracle,
        KSOracle,
        NumericalKSInitialOracle,
        NumericalKSOracle,
    )

    proto = dict(
        modes=12,
        spatial_points=48,
        time_window=[0.0, 0.04],
        control=dict(coefficients=[6.25, 0.390625, 0.00152587890625]),
        initial_coefficients=[5.0, 0.5, 0.002],
        coefficients=[6.25, 0.390625, 0.00152587890625],
        initial_state=dict(modes=3),
        quadrature=dict(
            degree=3,
            time_nodes=4,
            slabs_per_unit_time=50,
            inner_maxiter=30,
            inner_gradient_tolerance=1e-10,
            max_inner_defect=1e-2,
            sensitivity_tol=1e-7,
            spatial_points=51,
        ),
        numerical=dict(step_rate=400),
    )
    assert len(KSModel(proto).x) == 51

    dt = 0.0025
    op_u = SpectralETDRK4(np.full(8, dt), modes=12, grid=48)
    op_g = SpectralETDRK4(np.array([dt] * 7 + [dt * 1.000001]), modes=12, grid=48)
    assert op_u.uniform and not op_g.uniform
    z0 = jnp.asarray(initial_state(12))
    logs = jnp.log(jnp.array(proto["coefficients"]))
    np.testing.assert_allclose(op_u.march(z0, logs)[:-1], op_g.march(z0, logs)[:-1], atol=1e-14)

    obs_t = np.array([0.01, 0.02, 0.03, 0.04])
    obs_x = np.linspace(0.2, 5.5, 4)
    obs = dict(observation_x=obs_x, observation_t=obs_t, observation_data=np.sin(obs_x) * np.exp(-obs_t))

    num_oracle = NumericalKSOracle(obs, 0.04, proto["initial_coefficients"], proto)
    assert not hasattr(num_oracle, "trajectory")
    for oracle in (
        KSOracle(obs, 0.04, proto["initial_coefficients"], proto),
        num_oracle,
    ):
        q = np.zeros(3)
        _, g, _ = oracle.linearize(q)
        oracle.accept(q)
        oracle.save(tmp_path / f"{type(oracle).__name__}.npz", q)
        np.testing.assert_allclose(g, _fd_grad(oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)

    prior_init = np.zeros(7)
    prior_init[1] = 0.8
    for oracle in (
        KSInitialOracle(obs, 0.04, prior_init, proto),
        NumericalKSInitialOracle(obs, 0.04, prior_init, proto),
    ):
        q = np.zeros(7)
        _, g, _ = oracle.linearize(q)
        np.testing.assert_allclose(g, _fd_grad(oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)


def test_lake_mobs_radau_cn_and_p2_fem_oracles():
    """Verify Lake MOBS (uniform & Radau), modal CN, and P2 FEM+CN gradients, work reset, and checkpoints."""
    from mobs.cases.lake.evaluate import _reconstruct_fem_field
    from mobs.cases.lake.geometry import Release, lake_mesh, release_model
    from mobs.cases.lake.solver import (
        CNReleaseOracle,
        FEMCNReleaseOracle,
        LakeReleaseOracle,
        graded_edges,
        graded_widths,
    )

    w = graded_widths()
    e = graded_edges()
    assert len(w) == 8 and len(np.unique(w)) == 5
    np.testing.assert_allclose(
        e, [0.0, 0.005, 0.025, 0.075, 0.2, 0.4, 0.6, 0.8, 1.0], atol=1e-15
    )

    proto = dict(
        release=dict(prior=[0.08, -0.35, -0.30, 0.45, 0.21]),
        quadrature=dict(
            spatial_degree=8,
            quadrature_order=30,
            time_degree=7,
            time_nodes=17,
            time_rule="uniform",
            inner_gradient_tolerance=1e-8,
            max_inner_defect=1e-1,
            sensitivity_tol=1e-7,
        ),
    )
    model, xy, weights, polygon = release_model(proto["quadrature"])
    assert np.all(model.forcing == 0.0)
    release = Release(model, xy, weights, proto["release"]["prior"], polygon=polygon)
    obs = dict(station_xy=xy[:4], times=np.array([0.05, 0.1, 0.2]), values=np.ones((3, 4)) * 1.05)

    opt_oracle = LakeReleaseOracle(model, release, obs, proto)
    assert opt_oracle.metric_count == 5
    radau_proto = dict(
        proto,
        quadrature=dict(
            proto["quadrature"],
            slab_edges=[0.0, 0.005, 0.025, 0.1, 0.4, 0.7, 1.0],
            time_degree=5,
            time_nodes=6,
            time_rule="radau",
        ),
    )
    radau_oracle = LakeReleaseOracle(model, release, obs, radau_proto)
    cn_oracle = CNReleaseOracle(model, release, obs, dt=0.005)
    mesh = lake_mesh(polygon, h_target=0.25)
    fem_oracle = FEMCNReleaseOracle(
        mesh, polygon, obs, proto["release"]["prior"], dt=0.01, report_times=np.array([0.0, 0.1, 0.2])
    )

    q = np.zeros(5)
    v_only = opt_oracle.value(q)
    v_lin, g_opt, _ = opt_oracle.linearize(q)
    np.testing.assert_allclose(v_only, v_lin, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(g_opt, _fd_grad(opt_oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)
    assert len(opt_oracle.work) >= 1
    opt_oracle.stage(0.2)
    assert opt_oracle.work == []

    _, g_radau, _ = radau_oracle.linearize(q)
    np.testing.assert_allclose(g_radau, _fd_grad(radau_oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)

    _, g_cn, _ = cn_oracle.linearize(q)
    np.testing.assert_allclose(g_cn, _fd_grad(cn_oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(g_opt, g_cn, rtol=1e-3, atol=1e-4)

    _, g_fem, _ = fem_oracle.linearize(q)
    fem_oracle.accept(q)
    np.testing.assert_allclose(g_fem, _fd_grad(fem_oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)
    ck_fem = fem_oracle.checkpoint_payload(q, np.array([0.0, 0.1, 0.2]))
    recon = _reconstruct_fem_field(ck_fem, xy[:3], np.array([0.0, 0.1, 0.2]))
    assert recon.shape == (3, 3) and np.all(np.isfinite(recon))


def test_stokes_symmetry_optimized_divergence_and_default_3072_mesh():
    """Verify Stokes symmetry, FD sensitivities, optimized spectral_divergence parity, and default nz=16 mesh."""
    from mobs.cases.stokes.fem import FEMStokes, FEMStokesOracle, cylinder_mesh
    from mobs.cases.stokes.model import (
        StokesOracle,
        StokesProblem,
        spectral_divergence,
        spectral_field,
    )

    # Verify default curved mesh has nz=16 -> 3072 tetrahedra matching the paper.
    default_mesh, _, _, _ = cylinder_mesh()
    assert default_mesh.t.shape[1] == 3072

    model = StokesProblem(xy_degree=2, z_degree=8, p_xy_degree=1, p_z_degree=6, nr=5, ntheta=12, nz=20)
    energy, _, _ = model.system(0.25)
    np.testing.assert_allclose(energy, energy.T, atol=1e-13)
    pts = np.array([[0.1, 0.2, 1.5], [-0.2, 0.1, 3.0], [0.0, -0.15, 4.5]])
    vel = np.array([[0.0, 0.0, 0.02], [0.0, 0.0, 0.03], [0.0, 0.0, 0.02]])
    model.set_observations(pts, vel)
    oracle = StokesOracle(model, InnerAccuracy(gradient=1e-8, defect=1e-7, sensitivity=1e-8))
    q = np.array([0.05])
    v0 = oracle.value(q)
    v1, g, _ = oracle.linearize(q)
    oracle.accept(q)
    np.testing.assert_allclose(v0, v1, rtol=1e-13)
    np.testing.assert_allclose(g, _fd_grad(oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)

    # Verify optimized spectral_divergence matches finite-difference divergence of spectral_field.
    ck = model.checkpoint(oracle.accepted["end"], 0.20)
    div_opt = spectral_divergence(ck, pts)
    eps = 1e-6
    div_fd = np.zeros(len(pts))
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = eps
        div_fd += (
            spectral_field(ck, pts + shift)[:, axis] - spectral_field(ck, pts - shift)[:, axis]
        ) / (2.0 * eps)
    np.testing.assert_allclose(div_opt, div_fd, atol=1e-8, rtol=1e-6)

    fem_model = FEMStokes(nrefs=1, nz=4)
    k_mat, _ = fem_model.assemble(0.25, derivative=False)
    dk_mat, _ = fem_model.assemble(0.25, derivative=True)
    assert np.max(np.abs((k_mat - k_mat.T).data)) < 1e-13
    assert np.max(np.abs((dk_mat - dk_mat.T).data)) < 1e-13
    fem_oracle = FEMStokesOracle(fem_model, pts, vel)
    _, gf, _ = fem_oracle.linearize(q)
    np.testing.assert_allclose(gf, _fd_grad(fem_oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)


def test_kolmogorov_oracles_cached_defect_and_vectorized_export(tmp_path):
    """Verify Kolmogorov MOBS/ETDRK4 sensitivities, cached defect, warm starts, and vectorized export."""
    from mobs.cases.kolmogorov.model import RECORD_COLUMNS, FullProblem, pad_compact_spectrum
    from mobs.cases.kolmogorov.solver import NumericalFullOracle, OptimizedFullOracle

    m_modes, grid = 6, 26
    rng = np.random.default_rng(11)
    init_spec = np.zeros((2 * 2 + 1, 3), dtype=np.complex128)
    init_spec[2 + 1, 1] = 0.05 + 0.02j
    init_spec[2 - 1, 1] = 0.05 - 0.02j
    padded = pad_compact_spectrum(init_spec, grid)
    assert padded.shape == (grid, grid // 2 + 1)

    data = dict(
        observation_times=np.array([0.02, 0.04]),
        time_bounds=np.array([0.0, 0.04]),
        observation_xy=rng.uniform(0.1, 0.9, (4, 2)),
        velocity=rng.standard_normal((2, 4, 2)) * 0.1,
        offset=0.0,
        mean_velocity=np.array([0.0, 0.0]),
        force_mode=2,
        initial_modes=2,
        initial_spectrum=init_spec,
    )
    proto = dict(
        modes=m_modes,
        spatial_points=grid,
        blocks_per_observation_interval=2,
        initial_coefficients=[0.01, 1.0, 0.2],
        numerical=dict(steps_per_block=4),
        quadrature=dict(
            degree=3,
            time_nodes=4,
            inner_maxiter=40,
            inner_gradient_tolerance=1e-9,
            max_inner_defect=1e-2,
            sensitivity_tol=1e-7,
            krylov_precision="float32",
            sensitivity_linear_margin=10.0,
            warm_sensitivities=True,
        ),
    )
    prob = FullProblem(data, proto)
    num_oracle = NumericalFullOracle(prob, proto)
    opt_oracle = OptimizedFullOracle(prob, proto)
    assert num_oracle.model.integrator.uniform

    q = np.zeros(3)
    v_num, g_num, _ = num_oracle.linearize(q)
    np.testing.assert_allclose(g_num, _fd_grad(num_oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)

    v_opt, g_opt, _ = opt_oracle.linearize(q)
    opt_oracle.accept(q)
    assert opt_oracle.accepted["records"].shape[1] == len(RECORD_COLUMNS)
    np.testing.assert_allclose(v_opt, v_num, rtol=1e-4)
    np.testing.assert_allclose(g_opt, _fd_grad(opt_oracle.value, q, eps=1e-6), rtol=1e-5, atol=1e-7)

    ck_path = tmp_path / "kf_ck.npz"
    opt_oracle.save(ck_path, q)
    with np.load(ck_path) as ck:
        assert ck["snapshot_spectra"].shape == (3, 2 * m_modes + 1, m_modes + 1)

    _, _, c_blk, rec_blk, valid_blk = opt_oracle.block.solve_block(
        jnp.zeros((opt_oracle.block.terms, prob.operator.dim)),
        prob.incoming,
        jnp.asarray(q),
        jnp.float64(opt_oracle.widths[0]),
    )
    assert bool(valid_blk)
    explicit_defect = float(
        opt_oracle.block.defect(c_blk, prob.incoming, jnp.asarray(q), jnp.float64(opt_oracle.widths[0]))
    )
    np.testing.assert_allclose(float(rec_blk[7]), explicit_defect, rtol=1e-13, atol=1e-15)

    q2 = np.array([1e-3, -1e-3, 1e-3])
    _, g_opt2, _ = opt_oracle.linearize(q2)
    np.testing.assert_allclose(g_opt2, _fd_grad(opt_oracle.value, q2, eps=1e-6), rtol=1e-5, atol=1e-7)


def test_cli_contracts_dry_run_and_no_duplicate_protocol(tmp_path):
    """Verify run.py --list, --dry-run across all cases/methods, alias handling, and single --protocol."""
    out = subprocess.run(
        [sys.executable, "run.py", "--list"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    for name in REGISTRY:
        assert name in out.stdout

    for name, spec in REGISTRY.items():
        for method in spec.methods:
            res = subprocess.run(
                [
                    sys.executable,
                    "run.py",
                    name,
                    "--method",
                    method,
                    "--output",
                    str(tmp_path / f"{name}_{method}"),
                    "--dry-run",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            assert res.stdout.count("--protocol") == 1

    # Verify --protocol override replaces rather than duplicates, and quadrature aliases to mobs.
    res_override = subprocess.run(
        [
            sys.executable,
            "run.py",
            "lake_source_clean",
            "--method",
            "quadrature",
            "--protocol",
            "configs/support/lake_radau_clean.json",
            "--output",
            str(tmp_path / "override"),
            "--dry-run",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res_override.stdout.count("--protocol") == 1
    assert "--method mobs" in res_override.stdout
    assert "lake_radau_clean.json" in res_override.stdout
