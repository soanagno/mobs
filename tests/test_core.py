"""Comprehensive CPU unit tests for all mobs.core modules and study optimizers."""

from zipfile import ZipFile
import numpy as np
from numpy.polynomial.chebyshev import chebder, chebval, chebvander
import pytest
import mobs  # noqa: F401
from mobs.core.basis import (
    cheb_2d,
    cheb_basis,
    gauss_time_basis,
    radau_time_basis,
    slab_owner,
    time_basis,
    time_quadrature,
)
from mobs.core.etd import contour_tables, real_etd_tables
from mobs.core.linear import (
    causal_scan,
    linear_root,
    newton_root,
    root_tangents,
    time_basis_jacobian,
)
from mobs.core.matrixfree import (
    STATUS_CONVERGED,
    STATUS_DEFECT_FAILED,
    MatrixFreeGaussNewton,
    MatrixFreeSettings,
    residual_columns,
)
from mobs.core.outer import (
    StateOracle,
    configure_outer,
    gradient_targets,
    minimize,
    standard_errors,
)
from mobs.core.runtime import InnerAccuracy, capture_provenance, noisy_observations
from mobs.studies.kolmogorov_benchmarks import make_scaled_adam, make_scaled_lbfgs
import jax
import jax.numpy as jnp


def test_bases_quadrature_and_slab_owner():
    """Verify 1D/2D Chebyshev bases, lifted time bases, Gauss/Radau rules, and slab_owner."""
    x = np.linspace(-1.0, 1.0, 23)
    for deg in (0, 1, 3, 7, 19):
        v, dv = cheb_basis(x, deg)
        ref_v = chebvander(x, deg)
        ref_dv = np.column_stack([chebval(x, chebder(row)) for row in np.eye(deg + 1)])
        np.testing.assert_allclose(v, ref_v, atol=1e-14, rtol=1e-14)
        np.testing.assert_allclose(dv, ref_dv, atol=1e-13, rtol=1e-13)

    xy = np.column_stack([np.linspace(-0.8, 0.8, 7), np.linspace(0.7, -0.7, 7)])
    f2, fx2, fy2 = cheb_2d(xy, 4)
    eps = 1e-7
    fx_fd = (cheb_2d(xy + [eps, 0.0], 4)[0] - cheb_2d(xy - [eps, 0.0], 4)[0]) / (2 * eps)
    fy_fd = (cheb_2d(xy + [0.0, eps], 4)[0] - cheb_2d(xy - [0.0, eps], 4)[0]) / (2 * eps)
    np.testing.assert_allclose(fx2, fx_fd, atol=1e-8, rtol=1e-8)
    np.testing.assert_allclose(fy2, fy_fd, atol=1e-8, rtol=1e-8)
    assert f2.shape == (7, 25)

    s = np.linspace(0.0, 1.0, 11)
    _, bd = time_basis(s, 5)
    fd = (time_basis(s[1:-1] + eps, 5)[0] - time_basis(s[1:-1] - eps, 5)[0]) / (2 * eps)
    np.testing.assert_allclose(bd[1:-1], fd, atol=1e-8, rtol=1e-8)

    bt_r, _, bw_r = radau_time_basis(5, 6)
    np.testing.assert_allclose(bw_r.sum(), 1.0, atol=1e-14)
    np.testing.assert_allclose(bt_r[-1, 0], 1.0, atol=1e-14)
    for rule in ("uniform", "gauss", "radau"):
        b, _, w = time_quadrature(3, 5, rule)
        assert b.shape == (5, 4) and np.isclose(w.sum(), 1.0)

    edges = np.array([0.0, 0.25, 0.5, 1.0])
    owners = slab_owner(edges, np.array([0.0, 0.1, 0.25, 0.5, 0.75, 1.0]))
    np.testing.assert_array_equal(owners, [0, 0, 0, 1, 2, 2])


def test_etd_real_matches_contour():
    """Verify real-arithmetic phi-function ETDRK4 tables match semicircular contour quadrature."""
    h = jnp.array([[0.01]])
    z = h * jnp.array([[-1e-8, -1e-4, -0.5, -10.0, -200.0]])
    for a, b in zip(real_etd_tables(h, z), contour_tables(h, z)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def test_linear_solvers_zero_load_guard_and_causal_scan():
    """Verify linear_root zero-load guard, mass-diagonal Jacobian parity, Newton tangents, and causal_scan."""
    mat = jnp.array([[3.0, 1.0], [1.0, 2.0]])
    sol0, _, grad0, def0 = linear_root(mat, jnp.zeros(2))
    assert np.all(np.isfinite(sol0)) and float(grad0) == 0.0 and float(def0) == 0.0

    deg, nodes, m = 4, 5, 6
    bt, bd, w = map(jnp.asarray, gauss_time_basis(deg, nodes))
    diag = jnp.linspace(0.5, 1.5, m)
    rng = np.random.default_rng(7)
    c = jnp.asarray(rng.standard_normal((deg + 1, m)))
    inlet = jnp.asarray(rng.standard_normal(m))
    a_mat = jnp.asarray(rng.standard_normal((m, m)))

    def point(z, zt):
        """Evaluate a nonlinear test ODE residual."""
        return diag * zt + a_mat @ z + 0.3 * z**2

    j_full = time_basis_jacobian(c, inlet, 0.2, bt, bd, w, point)
    j_fast = time_basis_jacobian(c, inlet, 0.2, bt, bd, w, point, mass_diagonal=diag)
    np.testing.assert_allclose(j_fast, j_full, atol=1e-13, rtol=1e-13)

    def res(x, p):
        """Evaluate a 2D nonlinear root-finding test residual."""
        return jnp.array(
            [x[0] ** 2 + p[0] * x[1] - 2.0, jnp.sin(x[0]) + x[1] ** 2 - p[1]], dtype=jnp.float64
        )

    jac = jax.jacfwd(res, argnums=0)
    p = jnp.array([0.7, 1.4])
    x0 = jnp.array([1.0, 1.0])
    sol, jmat, steps, norm, grad = newton_root(lambda x: res(x, p), lambda x: jac(x, p), x0, 20)
    assert float(norm) < 1e-12 and float(grad) < 1e-12 and int(steps) > 0
    tangents, err = root_tangents(res, sol, jmat, (p,), (jnp.eye(2),))
    assert float(err) < 1e-12
    eps = 1e-7
    for k in range(2):
        dp = jnp.zeros(2).at[k].set(eps)
        xp = newton_root(lambda x: res(x, p + dp), lambda x: jac(x, p + dp), sol, 20)[0]
        xm = newton_root(lambda x: res(x, p - dp), lambda x: jac(x, p - dp), sol, 20)[0]
        np.testing.assert_allclose(tangents[:, k], (xp - xm) / (2 * eps), rtol=1e-6, atol=1e-7)

    # Verify causal_scan halts immediately upon encountering an invalid slab.
    samples = jnp.array([1.0, 2.0, -1.0, 4.0])
    _, recs = causal_scan(
        lambda carry, s: ((carry[0] + s, s > 0), (carry[0] + s, s > 0)),
        (jnp.float64(0.0), jnp.bool_(True)),
        samples,
        valid=lambda carry: carry[1],
        skipped=lambda _carry, _s: (jnp.float64(-99.0), jnp.bool_(False)),
    )
    vals, oks = recs
    np.testing.assert_array_equal(np.asarray(oks), [True, True, False, False])
    assert float(vals[3]) == -99.0


def test_matrixfree_gn_sensitivities_and_study_optimizers():
    """Verify MatrixFreeGaussNewton quality gates, residual_columns, and pure-JAX scaled L-BFGS/Adam."""
    rng = np.random.default_rng(42)
    a_mat = jnp.asarray(rng.standard_normal((8, 8))) + 2.5 * jnp.eye(8)
    x_true = jnp.asarray(rng.standard_normal(8)) * 0.5
    b_true = a_mat @ x_true + 0.08 * (x_true**2)

    def residual(x, p):
        """Evaluate a nonlinear 8-unknown vector residual."""
        v = x.ravel()
        return (a_mat @ v + 0.08 * (v**2) - (b_true + 0.05 * p[0])).reshape(x.shape)

    def quality(x, p):
        """Return a synthetic off-node audit defect with a 1e-3 floor."""
        return jnp.linalg.norm(residual(x, p)) + 1e-3

    cfg = MatrixFreeSettings(max_steps=40, gradient_tolerance=1e-10, linear_tolerance=1e-8)
    opt = MatrixFreeGaussNewton(residual, cfg, quality=quality, quality_tolerance=1e2)
    p = jnp.array([0.2])
    x0 = jnp.zeros((2, 4))
    st0 = opt.start(x0, (p,))
    assert np.isinf(float(st0["quality"]))
    st = opt.advance(st0, jnp.int32(40), (p,))
    assert int(st["status"]) == STATUS_CONVERGED
    np.testing.assert_allclose(float(st["quality"]), float(quality(st["x"], p)), rtol=1e-13)

    opt_tight = MatrixFreeGaussNewton(residual, cfg, quality=quality, quality_tolerance=1e-6)
    st_fail = opt_tight.advance(opt_tight.start(x0, (p,)), jnp.int32(40), (p,))
    assert int(st_fail["status"]) == STATUS_DEFECT_FAILED
    assert int(st_fail["trials"]) == int(st["trials"]) < cfg.max_steps

    rhs = jnp.asarray(rng.standard_normal((2, 2, 4)))
    y_cold, err_cold, _ = residual_columns(residual, st["x"], (p,), rhs, st["mapping"])
    assert float(jnp.max(err_cold)) < 1e-7

    y_warm, err_warm, _ = residual_columns(
        residual, st["x"], (p,), rhs, st["mapping"], initial=y_cold * 0.99
    )
    assert float(jnp.max(err_warm)) < 1e-7
    np.testing.assert_allclose(y_warm, y_cold, rtol=1e-6, atol=1e-8)

    y_bad, err_bad, _ = residual_columns(
        residual, st["x"], (p,), rhs, st["mapping"], initial=jnp.full_like(rhs, 1e6)
    )
    assert float(jnp.max(err_bad)) < 1e-7
    np.testing.assert_allclose(y_bad, y_cold, rtol=1e-6, atol=1e-8)

    _, push = jax.linearize(lambda x: residual(x, p), st["x"])
    a32, b32 = a_mat.astype(jnp.float32), b_true.astype(jnp.float32)

    def residual32(x, pp):
        """Evaluate the float32 Krylov residual matching residual()."""
        v = x.ravel()
        return (a32 @ v + jnp.float32(0.08) * (v**2) - (b32 + jnp.float32(0.05) * pp[0])).reshape(
            x.shape
        )

    y_j, err_j, _ = residual_columns(
        residual, st["x"], (p,), rhs, st["mapping"], krylov_residual=residual32, jvp=push
    )
    assert float(jnp.max(err_j)) < 1e-7
    np.testing.assert_allclose(y_j, y_cold, rtol=1e-6, atol=1e-8)

    # Verify study pure-JAX scaled L-BFGS (f64 & f32) and scaled Adam converge on the same system.
    lbfgs64 = make_scaled_lbfgs(residual, history=10, grad_tol=1e-8, max_iters=100, dtype=jnp.float64)
    x_lb, _, g_lb, _, _, _ = lbfgs64(x0, st["mapping"], (p,))
    assert float(g_lb) <= 1e-8
    np.testing.assert_allclose(x_lb, st["x"], rtol=1e-6, atol=1e-7)

    lbfgs32 = make_scaled_lbfgs(residual32, history=10, grad_tol=1e-4, max_iters=100, dtype=jnp.float32)
    x_lb32, _, g_lb32, _, _, _ = lbfgs32(x0, st["mapping"], (p.astype(jnp.float32),))
    assert float(g_lb32) <= 1e-4
    np.testing.assert_allclose(x_lb32, st["x"], rtol=1e-3, atol=1e-3)

    adam = make_scaled_adam(residual, grad_tol=1e-4)
    x_ad, f_ad, g_ad, it_ad = adam(x0, st["mapping"], (p,), jnp.float64(0.01), jnp.int32(4000))
    assert int(it_ad) < 4000 and float(g_ad) <= 1e-4 and float(f_ad) < 1e-6
    np.testing.assert_allclose(x_ad, st["x"], rtol=1e-2, atol=1e-2)


def test_matrixfree_rectangular_least_squares():
    """Verify block-Cholesky scaling and CG solve a general overdetermined rectangular system."""
    rng = np.random.default_rng(31)
    a_mat = jnp.asarray(rng.normal(size=(11, 6)))
    b_vec = jnp.asarray(rng.normal(size=11))
    residual = lambda x: a_mat @ x.ravel() - b_vec
    settings = MatrixFreeSettings(max_steps=80, gradient_tolerance=1e-10, linear_tolerance=1e-07)
    solver = MatrixFreeGaussNewton(residual, settings)
    state = solver.advance(solver.start(jnp.zeros((2, 3)), ()), jnp.int32(80), ())
    assert int(state["status"]) == STATUS_CONVERGED
    np.testing.assert_allclose(
        state["x"].ravel(), np.linalg.lstsq(a_mat, b_vec, rcond=None)[0], atol=2e-09
    )
    np.testing.assert_allclose(
        state["g"],
        jax.grad(lambda x: 0.5 * jnp.vdot(residual(x), residual(x)))(state["x"]),
        atol=1e-12,
    )
    assert state["mapping"].shape == (3, 2, 2)


def test_outer_policy_runtime_and_provenance(tmp_path):
    """Verify outer trust-region minimization, policy validation, noise utility, and source.zip provenance."""
    cfg = configure_outer({"maxiter": 12}, noisy=True)
    assert cfg["maxiter"] == 12 and cfg["gradient_tolerance"] == 1e-6
    with pytest.raises(ValueError):
        configure_outer({"unknown_key": 1})
    assert gradient_targets({"stage_gradient_tolerances": [1e-4, 1e-6]}, 2) == [1e-4, 1e-6]
    acc = InnerAccuracy.from_quadrature(
        {"inner_gradient_tolerance": 1e-9, "max_inner_defect": 1e-3}
    )
    assert acc.gradient == 1e-9 and acc.sensitivity == 1e-7

    class QuadraticOracle(StateOracle):
        """Simple 2-parameter least-squares oracle for testing trust-region minimize()."""

        def solve(self, q, sensitivities):
            """Evaluate residual (q - [1, -2]) and identity Jacobian."""
            r = np.asarray(q) - np.array([1.0, -2.0])
            out = dict(value=0.5 * float(r @ r))
            if sensitivities:
                out.update(residual=r, jacobian=np.eye(2))
            return out

    fit = minimize(QuadraticOracle(), {"maxiter": 20}, 1e-12, initial_q=np.zeros(2))
    assert fit["success"] and fit["stop_reason"] == "gradient_tolerance"
    np.testing.assert_allclose(fit["offsets"], [1.0, -2.0], atol=1e-12)

    src = tmp_path / "clean.npz"
    dst = tmp_path / "noisy.npz"
    np.savez(src, velocity=np.linspace(0.0, 1.0, 40))
    scale, digest = noisy_observations(src, dst, fraction=0.05, seed=123)
    assert scale > 0 and len(digest) == 64
    se, sd = standard_errors(np.eye(2) * 10.0, 0.02, 22)
    assert se.shape == (2,) and sd > 0

    prov_dir = tmp_path / "prov"
    prov_dir.mkdir()
    capture_provenance(prov_dir)
    with ZipFile(prov_dir / "source.zip") as bundle:
        names = set(bundle.namelist())
    assert "mobs/studies/kolmogorov_benchmarks.py" in names
    assert "configs/outer.json" in names


def test_outer_fallback_and_reproduce_validation(tmp_path):
    """Verify wheel fallback outer defaults, KS IC metric selection, and stale/incomplete resume checks."""
    import hashlib
    import json
    from mobs.core.outer import _FALLBACK_SHARED
    from mobs.core.runtime import ROOT
    import reproduce

    assert _FALLBACK_SHARED == json.loads((ROOT / "configs/outer.json").read_text())

    ic_job = dict(path="ks/initial_clean/mobs", case="ks_initial_clean", method="mobs")
    folder = tmp_path / ic_job["path"]
    folder.mkdir(parents=True)
    proto = (ROOT / "configs/ks/initial_clean.json").resolve()
    proto_sha = hashlib.sha256(proto.read_bytes()).hexdigest()
    (folder / "checkpoint.npz").write_bytes(b"placeholder")
    (folder / "launch.json").write_text(
        json.dumps(
            dict(
                case="ks_initial_clean",
                method="mobs",
                backend="cuda",
                protocol=str(proto),
                protocol_sha256=proto_sha,
                elapsed_subprocess_seconds=18.2,
                returncode=0,
            )
        )
    )
    (folder / "run_status.json").write_text(json.dumps(dict(status="completed")))
    (folder / "summary.json").write_text(
        json.dumps(
            dict(
                status="completed",
                training_process_seconds=17.5,
                outer_stop_reason="gradient_tolerance",
            )
        )
    )
    (folder / "evaluation.json").write_text(
        json.dumps(dict(global_rl2=5e-9, initial_amplitude_rl2=1.33e-9))
    )

    assert reproduce.completed(folder, ic_job)
    row = reproduce.collect_row(ic_job, tmp_path)
    assert row["error"] == 1.33e-9
    assert row["error_metric"] == "initial_amplitude_rl2"
    assert row["global_rl2"] == 5e-9
    assert row["subprocess_seconds"] == 18.2

    # Stale protocol digest must be rejected by --resume and collect_row
    bad_launch = json.loads((folder / "launch.json").read_text())
    bad_launch["protocol_sha256"] = "0" * 64
    (folder / "launch.json").write_text(json.dumps(bad_launch))
    assert not reproduce.completed(folder, ic_job)
    with pytest.raises(RuntimeError):
        reproduce.collect_row(ic_job, tmp_path)

    # Shortened Kolmogorov horizon must be rejected
    kf_job = dict(path="kolmogorov/forward/mobs", case="kolmogorov_forward", method="mobs")
    kf_dir = tmp_path / kf_job["path"]
    kf_dir.mkdir(parents=True)
    kf_proto = (ROOT / "configs/kolmogorov/forward.json").resolve()
    (kf_dir / "checkpoint.npz").write_bytes(b"placeholder")
    (kf_dir / "launch.json").write_text(
        json.dumps(
            dict(
                case="kolmogorov_forward",
                method="mobs",
                backend="cuda",
                protocol=str(kf_proto),
                protocol_sha256=hashlib.sha256(kf_proto.read_bytes()).hexdigest(),
                elapsed_subprocess_seconds=2.0,
                returncode=0,
            )
        )
    )
    (kf_dir / "run_status.json").write_text(
        json.dumps(dict(status="completed", complete_horizon=False))
    )
    (kf_dir / "summary.json").write_text(
        json.dumps(dict(status="completed", complete_horizon=False, training_process_seconds=1.5))
    )
    (kf_dir / "evaluation.json").write_text(
        json.dumps(dict(global_rl2=1e-5, complete_reference_horizon=False))
    )
    assert not reproduce.completed(kf_dir, kf_job)
    with pytest.raises(RuntimeError):
        reproduce.collect_row(kf_job, tmp_path)


def test_pure_cpu_fem_avoids_jax_and_handles_outside_points():
    """Importing pure-CPU FEM modules must not import JAX, and out-of-mesh points raise UnresolvedTrial."""
    import subprocess
    import sys
    from mobs.cases.stokes.fem import FEMStokesOracle
    from mobs.core.outer import UnresolvedTrial
    from mobs.core.runtime import ROOT

    probe = (
        "import sys; "
        "import mobs.cases.stokes.fem, mobs.cases.lake.solver; "
        "assert 'jax' not in sys.modules, 'Unexpected JAX import during pure-CPU FEM load'"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    class _OutsideModel:
        def solve(self, alpha):
            return dict(state=np.zeros(3))

        def locate(self, pts):
            raise ValueError("1 evaluation points outside curved mesh")

    oracle = FEMStokesOracle(_OutsideModel(), np.zeros((1, 3)), np.zeros((1, 3)))
    with pytest.raises(UnresolvedTrial):
        oracle.solve(np.array([0.0]), sensitivities=False)
