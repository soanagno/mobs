"""Stenosed-pipe geometry, mapped Chebyshev weak Stokes MOBS solver, and spectral field evaluators."""

import time
import numpy as np
from numpy.polynomial.chebyshev import chebvander
import mobs  # noqa: F401
from mobs.core.basis import cheb_basis
from mobs.core.outer import (
    StateOracle,
    UnresolvedTrial,
    configure_outer,
    fit_stage,
    gradient_targets,
    standard_errors,
)
from mobs.core.runtime import (
    InnerAccuracy,
    execution_record,
    finish,
    fit_status,
    load_npz,
    require_backend,
    write_json,
)

jax = jnp = lu_solve = linear_root = None


def _load_jax():
    """Lazily import JAX and linear-solve helpers so pure-CPU FEM runs avoid JAX startup overhead."""
    global jax, jnp, lu_solve, linear_root
    if jax is None:
        import jax as _jax
        import jax.numpy as _jnp
        from jax.scipy.linalg import lu_solve as _lu_solve
        from mobs.core.linear import linear_root as _linear_root

        jax, jnp, lu_solve, linear_root = _jax, _jnp, _lu_solve, _linear_root

LENGTH = 6.0
WIDTH = 0.6
VISCOSITY = 1.0
PRESSURE_DROP = 1.0
LOWER = 0.05
UPPER = 0.5
INITIAL = 0.15
VELOCITY_SCALE = PRESSURE_DROP / (4.0 * VISCOSITY * LENGTH)


def radius(z, alpha):
    """Evaluate stenosed pipe radius R(z; alpha) and derivatives (R, dR/dz, dR/dalpha, d^2R/dz dalpha)."""
    z = np.asarray(z)
    e = np.exp(-(((z - LENGTH / 2.0) / WIDTH) ** 2))
    ez = -2.0 * (z - LENGTH / 2.0) / WIDTH**2 * e
    return 1.0 - alpha * e, -alpha * ez, -e, -ez


def pullback(points, alpha):
    """Map physical pipe coordinates (x, y, z) back to the unit reference cylinder."""
    result = np.array(points, copy=True, dtype=np.float64)
    r = radius(result[:, 2], alpha)[0]
    result[:, :2] /= r[:, None]
    return result


def _cheb_jax(x, degree):
    """Evaluate 1D Chebyshev polynomials T_k(x) in JAX via three-term recurrence for AD pullback."""
    _load_jax()
    parts = [jnp.ones_like(x)]
    if degree:
        parts.append(x)
    for _ in range(1, degree):
        parts.append(2.0 * x * parts[-1] - parts[-2])
    return jnp.stack(parts, axis=-1)


def assembled_system(model, alpha):
    """Assemble the full symmetric indefinite mixed Stokes saddle-point matrix and load vector."""
    _load_jax()
    energy, div, rhs = model.system(alpha)
    return jnp.block([[energy, -div.T], [-div, jnp.zeros((model.np, model.np))]]), rhs


class StokesProblem:
    """Mapped-cylinder mixed weak 3D Stokes operator with hard velocity boundary factors."""

    def __init__(
        self,
        xy_degree=3,
        z_degree=30,
        p_xy_degree=2,
        p_z_degree=24,
        nr=9,
        ntheta=24,
        nz=80,
    ):
        """Precompute disk and axial quadrature Gram matrices and JIT-compile mixed system assembly."""
        _load_jax()
        self.xy_degree = int(xy_degree)
        self.z_degree = int(z_degree)
        self.p_xy_degree = int(p_xy_degree)
        self.p_z_degree = int(p_z_degree)
        self.nv = (self.xy_degree + 1) ** 2 * (self.z_degree + 1)
        self.np = (self.p_xy_degree + 1) ** 2 * (self.p_z_degree + 1)
        self.size = 3 * self.nv + self.np
        self.quadrature = (int(nr), int(ntheta), int(nz))

        t, wt = np.polynomial.legendre.leggauss(nr)
        t, wt = (t + 1.0) / 2.0, wt / 2.0
        theta = 2.0 * np.pi * np.arange(ntheta) / ntheta
        rr, tt = np.meshgrid(np.sqrt(t), theta, indexing="ij")
        x = (rr * np.cos(tt)).ravel()
        y = (rr * np.sin(tt)).ravel()
        weights = np.repeat(wt, ntheta) * np.pi / ntheta

        vx, dx = cheb_basis(x, self.xy_degree)
        vy, dy = cheb_basis(y, self.xy_degree)
        prod = lambda a, b: np.einsum("ni,nj->nij", a, b).reshape(len(x), -1)
        b = prod(vx, vy)
        bx, by = prod(dx, vy), prod(vx, dy)
        wall = 1.0 - x * x - y * y
        v = wall[:, None] * b
        gx = wall[:, None] * bx - 2.0 * x[:, None] * b
        gy = wall[:, None] * by - 2.0 * y[:, None] * b
        fields = [v, gx, gy, x[:, None] * gx + y[:, None] * gy]
        px = prod(chebvander(x, self.p_xy_degree), chebvander(y, self.p_xy_degree))
        self.xygram = jnp.asarray(
            np.array([[a.T @ (weights[:, None] * c) for c in fields] for a in fields])
        )
        self.pxy = jnp.asarray(np.array([px.T @ (weights[:, None] * a) for a in fields]))
        self.loadxy = jnp.asarray(weights @ v)

        z, wz = np.polynomial.legendre.leggauss(nz)
        zphys = (z + 1.0) * LENGTH / 2.0
        zv, dz = cheb_basis(z, self.z_degree)
        dz = dz * (2.0 / LENGTH)
        transverse = (1.0 - z * z)[:, None] * zv
        dt = (1.0 - z * z)[:, None] * dz - 4.0 * z[:, None] * zv / LENGTH
        self.zv = jnp.asarray(np.array([transverse, transverse, zv]))
        self.zd = jnp.asarray(np.array([dt, dt, dz]))
        self.pz = jnp.asarray(chebvander(z, self.p_z_degree))
        self.z = jnp.asarray(zphys)
        self.wz = jnp.asarray(wz * LENGTH / 2.0)
        self.loadz = jnp.asarray(chebvander(np.array([-1.0]), self.z_degree)[0])
        self.system = jax.jit(self._system)
        self.zero = jnp.zeros(self.size)

    def _system(self, alpha):
        """Assemble viscous energy, divergence constraint, and pressure-drop load at stenosis depth alpha."""
        e = jnp.exp(-(((self.z - LENGTH / 2.0) / WIDTH) ** 2))
        r = 1.0 - alpha * e
        rz = alpha * 2.0 * (self.z - LENGTH / 2.0) / WIDTH**2 * e
        c = rz / r
        weight = self.wz * r * r

        def terms(component, derivative):
            """Return (xy_field_index, z_factor) pairs for physical derivative of one velocity component."""
            z = self.zv[component]
            if derivative == 0:
                return [(1, z / r[:, None])]
            if derivative == 1:
                return [(2, z / r[:, None])]
            return [(0, self.zd[component]), (3, -c[:, None] * z)]

        def gram(ca, cb, da, db):
            """Contract precomputed disk Gram matrices with axial quadrature integrals."""
            result = jnp.zeros((self.nv, self.nv))
            for ia, za in terms(ca, da):
                for ib, zb in terms(cb, db):
                    result += jnp.kron(self.xygram[ia, ib], za.T @ (weight[:, None] * zb))
            return result

        blocks = [[None] * 3 for _ in range(3)]
        for a in range(3):
            for b in range(a, 3):
                block = gram(a, b, b, a)
                if a == b:
                    for k in range(3):
                        block += gram(a, b, k, k)
                block = VISCOSITY * block
                blocks[a][b] = block
                if b > a:
                    blocks[b][a] = block.T
        energy = jnp.block(blocks)
        div = []
        for a in range(3):
            mat = jnp.zeros((self.np, self.nv))
            for i, z in terms(a, a):
                mat += jnp.kron(self.pxy[i], self.pz.T @ (weight[:, None] * z))
            div.append(mat)
        divergence = jnp.concatenate(div, axis=1)
        inlet_radius = 1.0 - alpha * jnp.exp(-((LENGTH / 2.0 / WIDTH) ** 2))
        load = PRESSURE_DROP * inlet_radius**2 * jnp.kron(self.loadxy, self.loadz)
        rhs = jnp.concatenate((jnp.zeros(2 * self.nv), load, jnp.zeros(self.np)))
        return energy, divergence, rhs

    def prediction_alpha(self, w, alpha, points):
        """Evaluate mapped 3D velocity components at physical sensor locations for AD pullback."""
        z = points[:, 2]
        r = 1.0 - alpha * jnp.exp(-(((z - LENGTH / 2.0) / WIDTH) ** 2))
        x, y = points[:, 0] / r, points[:, 1] / r
        zz = 2.0 * z / LENGTH - 1.0
        xy = (
            _cheb_jax(x, self.xy_degree)[:, :, None] * _cheb_jax(y, self.xy_degree)[:, None, :]
        ).reshape(len(x), -1)
        xy *= (1.0 - x * x - y * y)[:, None]
        vz = _cheb_jax(zz, self.z_degree)
        columns = []
        for a in range(3):
            zbase = vz * ((1.0 - zz * zz)[:, None] if a < 2 else 1.0)
            mat = (xy[:, :, None] * zbase[:, None, :]).reshape(len(x), self.nv)
            columns.append(mat @ w[a * self.nv : (a + 1) * self.nv])
        return jnp.stack(columns, axis=1)

    def set_observations(self, points, data):
        """Attach physical velocity sensor coordinates and values for inverse fitting."""
        self.points, self.data = map(jnp.asarray, (points, data))

    def rows(self, end, q):
        """Evaluate normalized velocity observation residuals at shape offset q."""
        prediction = self.prediction_alpha(end, INITIAL + q[0], self.points)
        return ((prediction - self.data) / (VELOCITY_SCALE * jnp.sqrt(self.data.size))).ravel()

    def data_loss(self, end, q):
        """Compute scalar least-squares observation loss 0.5 ||rows||^2."""
        rows = self.rows(end, q)
        return 0.5 * jnp.vdot(rows, rows)

    @staticmethod
    def valid(q):
        """Return whether offset vector q lies strictly inside the admissible stenosis interval."""
        q = np.asarray(q)
        return q.shape == (1,) and np.isfinite(q).all() and (LOWER < INITIAL + q[0] < UPPER)

    def checkpoint(self, state, alpha):
        """Build the spectral Stokes checkpoint dictionary for independent CPU evaluation."""
        return dict(
            representation="mapped_chebyshev_stokes",
            state=np.asarray(state),
            alpha=float(alpha),
            xy_degree=self.xy_degree,
            z_degree=self.z_degree,
            p_xy_degree=self.p_xy_degree,
            p_z_degree=self.p_z_degree,
        )


class StokesOracle(StateOracle):
    """Mapped-Chebyshev Stokes oracle using pivoted LU and reused-factor pullback AD sensitivities."""

    def __init__(self, model, accuracy, out=None):
        """Compile primal LU solve, implicit shape tangent, and observation loss functions."""
        _load_jax()
        super().__init__(out)
        self.model = model
        self.accuracy = accuracy
        self.forward_work = []
        self.forward = jax.jit(self._forward)
        self.tangent = jax.jit(self._tangent)
        self.loss_fn = jax.jit(model.data_loss)

    def _assemble(self, q):
        """Assemble the mixed weak Stokes system at alpha = INITIAL + q[0]."""
        return assembled_system(self.model, INITIAL + q[0])

    def _forward(self, q):
        """Solve the mixed weak Stokes system by pivoted LU and return factors and primal audit."""
        matrix, load = self._assemble(q)
        state, factors, gradient, defect = linear_root(matrix, load)
        return state, (matrix, factors), jnp.array([1.0, gradient, defect])

    def _tangent(self, c, q, prepared):
        """Solve the shape-derivative linear system reusing LU factors and push forward through pullback."""
        matrix, factors = prepared
        _, (matrix_derivative, load_derivative) = jax.jvp(
            self._assemble, (q,), (jnp.ones_like(q),)
        )
        rhs = load_derivative - matrix_derivative @ c
        dc = lu_solve(factors, rhs)
        rows, column = jax.jvp(self.model.rows, (c, q), (dc, jnp.ones_like(q)))
        rel_err = jnp.linalg.norm(matrix @ dc - rhs) / jnp.maximum(jnp.linalg.norm(rhs), 1e-20)
        return rows, column[:, None], rel_err

    def solve(self, q, sensitivities):
        """Validate shape admissibility, solve the weak system, and enforce primal/sensitivity gates."""
        if not self.model.valid(q):
            raise UnresolvedTrial("Shape parameter outside declared admissible interval")
        qj = jnp.asarray(q)
        c, prepared, audit = self.forward(qj)
        audit = np.asarray(audit)
        self.forward_work.append(dict(q=q.tolist(), audit=audit.tolist()))
        if (
            not np.isfinite(audit).all()
            or int(audit[0]) != 1
            or audit[1] > self.accuracy.gradient
            or audit[2] > self.accuracy.defect
        ):
            raise UnresolvedTrial(f"State failed primal gates: {audit}")
        state = dict(end=c, audit=audit)
        if not sensitivities:
            return dict(state, value=float(self.loss_fn(c, qj)))
        rows, jacobian, error = jax.device_get(self.tangent(c, qj, prepared))
        error = float(error)
        if not np.isfinite(error) or error > self.accuracy.sensitivity:
            raise UnresolvedTrial(f"Root sensitivity audit failed: {error}")
        return dict(
            state,
            value=0.5 * float(rows @ rows),
            residual=rows,
            jacobian=jacobian,
            sensitivity_relative=error,
        )

    def details(self, state):
        """Log stenosis depth alpha and inner audit metrics alongside each oracle call."""
        return dict(parameter=float(INITIAL + state["q"][0]), inner_audit=state["audit"].tolist())


def spectral_field(ck, points):
    """Independently evaluate the 3D mapped Chebyshev velocity field at physical points on CPU."""
    alpha = float(ck["alpha"])
    xyz = pullback(points, alpha)
    x, y = xyz[:, :2].T
    z = 2.0 * xyz[:, 2] / LENGTH - 1.0
    xydegree, zdegree = int(ck["xy_degree"]), int(ck["z_degree"])
    nv = (xydegree + 1) ** 2 * (zdegree + 1)
    xy = (chebvander(x, xydegree)[:, :, None] * chebvander(y, xydegree)[:, None, :]).reshape(
        len(x), -1
    )
    xy *= (1.0 - x * x - y * y)[:, None]
    zz = chebvander(z, zdegree)
    values = []
    for a in range(3):
        vz = zz * ((1.0 - z * z)[:, None] if a < 2 else 1.0)
        features = (xy[:, :, None] * vz[:, None, :]).reshape(len(x), nv)
        values.append(features @ ck["state"][a * nv : (a + 1) * nv])
    return np.column_stack(values)


def spectral_divergence(ck, points):
    """Evaluate physical velocity divergence computing only the 5 contributing partial derivatives."""
    alpha = float(ck["alpha"])
    xyz = pullback(points, alpha)
    x, y = xyz[:, :2].T
    z = 2.0 * xyz[:, 2] / LENGTH - 1.0
    dx, dz = int(ck["xy_degree"]), int(ck["z_degree"])
    nv = (dx + 1) ** 2 * (dz + 1)
    vx, gx = cheb_basis(x, dx)
    vy, gy = cheb_basis(y, dx)
    vz, gz = cheb_basis(z, dz)
    gz = gz * (2.0 / LENGTH)
    product = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(x), -1)
    base = product(vx, vy)
    phi = 1.0 - x * x - y * y
    xy = phi[:, None] * base
    xx = phi[:, None] * product(gx, vy) - 2.0 * x[:, None] * base
    yy = phi[:, None] * product(vx, gy) - 2.0 * y[:, None] * base
    r, rz, _, _ = radius(points[:, 2], alpha)
    state = ck["state"]
    z_trans = vz * (1.0 - z * z)[:, None]
    c0, c1, c2 = state[:nv], state[nv : 2 * nv], state[2 * nv : 3 * nv]
    dux_dx = (xx[:, :, None] * z_trans[:, None, :]).reshape(len(x), nv) @ c0
    duy_dy = (yy[:, :, None] * z_trans[:, None, :]).reshape(len(x), nv) @ c1
    duz_dx = (xx[:, :, None] * vz[:, None, :]).reshape(len(x), nv) @ c2
    duz_dy = (yy[:, :, None] * vz[:, None, :]).reshape(len(x), nv) @ c2
    duz_dz = (xy[:, :, None] * gz[:, None, :]).reshape(len(x), nv) @ c2
    return (dux_dx + duy_dy) / r + duz_dz - (rz / r) * (x * duz_dx + y * duz_dy)


def fit_stokes_shape(oracle, settings, target, out, started, parameter_label):
    """Run one outer trust-region Gauss-Newton stage for 1D stenosis depth identification."""
    return fit_stage(
        oracle,
        settings,
        target,
        np.zeros(1),
        [],
        out,
        out / "outer_trials.jsonl",
        lambda q, value, gradient, iteration: {
            "iteration": iteration,
            "elapsed_process_seconds": time.perf_counter() - started,
            parameter_label: float(INITIAL + q[0]),
            "loss": value,
            "gradient": float(gradient[0]),
        },
        accept=True,
        echo=True,
    )


def stokes_uncertainty(fit, count, noisy):
    """Compute linearized stenosis-depth standard error and physical velocity noise SD estimate."""
    if not noisy:
        return {}
    errors, deviation = standard_errors(fit["curvature"], fit["data_loss"], count)
    return dict(
        alpha_standard_error=float(errors[0]),
        estimated_noise_standard_deviation=float(deviation * VELOCITY_SCALE),
    )


def run_stokes_mobs(out, protocol, mode, started, *, cpu_control=False):
    """Execute forward or inverse 3D stenosed-pipe Stokes using mapped Chebyshev MOBS."""
    _load_jax()
    require_backend("cpu" if cpu_control else "gpu")
    write_json(out / "execution.json", execution_record())
    proto = dict(protocol)
    accuracy = InnerAccuracy.from_quadrature(proto["quadrature"])
    setup_started = time.perf_counter()
    model = StokesProblem()

    if mode == "forward":
        alpha = float(proto.get("alpha", 0.3))
        jax.block_until_ready(model.zero)
        setup_seconds = time.perf_counter() - setup_started
        began = time.perf_counter()
        solve = jax.jit(lambda a: linear_root(*assembled_system(model, a)))
        state, _, gradient, defect = solve(jnp.float64(alpha))
        solve_seconds = time.perf_counter() - began
        grad_f, def_f = float(gradient), float(defect)
        valid = bool((grad_f <= accuracy.gradient) and (def_f <= accuracy.defect))
        write_json(
            out / "protocol.json",
            dict(
                proto,
                method="mobs",
                mode="forward",
                amplitudes=model.size,
                quadrature_rule=model.quadrature,
                reference_used_in_fit=False,
            ),
        )
        np.savez_compressed(out / "checkpoint.npz", **model.checkpoint(state, alpha))
        summary = dict(
            status="completed" if valid else "unresolved",
            problem="stokes",
            mode="forward",
            method="mobs",
            parameter=alpha,
            setup_seconds=setup_seconds,
            solve_seconds_including_jit=solve_seconds,
            training_process_seconds=time.perf_counter() - started,
            max_scaled_gradient=grad_f,
            max_physical_defect=def_f,
            reference_used_in_fit=False,
        )
        finish(out, summary)
        return summary

    obs, _, digest = load_npz(proto["observations"], proto["observations_sha256"])
    model.set_observations(obs["points"], obs["velocity"])
    oracle = StokesOracle(model, accuracy, out)
    noisy = bool(proto.get("noisy", False))
    settings = configure_outer(proto.get("outer"), noisy=noisy)
    target = gradient_targets(proto, 1, noisy=noisy)[0]
    proto.update(
        method="mobs",
        device=jax.devices()[0].device_kind,
        observations_sha256=digest,
        observation_count=len(model.points),
        outer=settings,
        parameterization=f"alpha={INITIAL}+q, {LOWER}<alpha<{UPPER}",
        reference_used_in_fit=False,
        mesh_quadrature=model.quadrature,
    )
    write_json(out / "protocol.json", proto)
    setup_seconds = time.perf_counter() - setup_started
    began = time.perf_counter()
    fit, offsets = fit_stokes_shape(oracle, settings, target, out, started, "parameter")
    state = oracle.require_accepted(offsets, "Export requires the final accepted Stokes state")
    solve_seconds = time.perf_counter() - began
    parameter = float(INITIAL + offsets[0])
    np.savez_compressed(out / "checkpoint.npz", **model.checkpoint(state["end"], parameter))
    resolved = [row for row in oracle.events if row["success"]]
    status = fit_status(fit)
    summary = dict(
        fit,
        **status,
        **stokes_uncertainty(fit, model.data.size, noisy),
        noisy=noisy,
        problem="stokes",
        method="mobs",
        mode="inverse",
        parameter=parameter,
        inferred_parameter=parameter,
        setup_seconds=setup_seconds,
        solve_seconds_including_jit=solve_seconds,
        training_process_seconds=time.perf_counter() - started,
        forward_calls=oracle.forward_calls,
        sensitivity_calls=oracle.sensitivity_calls,
        reference_used_in_fit=False,
        maximum_physical_defect=max(r["inner_audit"][2] for r in resolved),
        maximum_scaled_gradient=max(r["inner_audit"][1] for r in resolved),
        maximum_sensitivity_relative_residual=max(
            r["sensitivity_relative"] for r in resolved if r["sensitivity_relative"] is not None
        ),
        state_factorizations=len(oracle.forward_work),
    )
    write_json(out / "forward_work.json", oracle.forward_work)
    finish(out, summary, status)
    return summary
