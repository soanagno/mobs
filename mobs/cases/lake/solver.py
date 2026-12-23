"""Lake diffusion solvers: MOBS batched thin QR, modal Crank-Nicolson, and P2 FEM + Crank-Nicolson."""

import sys
import time
import numpy as np
import scipy.sparse.linalg as spla
import mobs  # noqa: F401
from mobs.core.basis import cheb_2d, gauss_time_basis, slab_owner, slab_state, time_basis, time_quadrature
from mobs.core.outer import (
    StateOracle,
    UnresolvedTrial,
    configure_outer,
    fit_stage,
    gradient_targets,
    noisy_uncertainty,
)
from mobs.core.runtime import (
    ROOT,
    InnerAccuracy,
    execution_record,
    finish,
    fit_status,
    load_npz,
    require_backend,
    write_json,
)
from mobs.cases.lake.geometry import (
    Release,
    gaussian_model,
    initial_parameters,
    lake_mesh,
    lake_polygon,
    release_model,
    validate_release,
)

jax = jnp = causal_scan = scaled_gradient = None


def _load_jax():
    """Lazily import JAX and scan helpers so pure-CPU P2 FEM+CN runs avoid JAX startup overhead."""
    global jax, jnp, causal_scan, scaled_gradient
    if jax is None:
        import jax as _jax
        import jax.numpy as _jnp
        from mobs.core.linear import causal_scan as _causal_scan, scaled_gradient as _scaled_gradient

        jax, jnp, causal_scan, scaled_gradient = _jax, _jnp, _causal_scan, _scaled_gradient

TIME_TOLERANCE = 1e-13


def graded_widths():
    """Return the exact slab widths of the 8-slab graded partition (5 distinct widths summing to 1)."""
    return np.r_[0.005, 0.02, 0.05, 0.125, np.full(4, 0.2)]


def graded_edges():
    """Return the 9 slab edges of the default graded partition covering [0, 1]."""
    edges = np.r_[0.0, np.cumsum(graded_widths())]
    edges[-1] = 1.0
    return edges


def resolve_edges(quadrature):
    """Return explicit slab edges and widths from protocol quadrature settings (or default graded edges)."""
    custom = quadrature.get("slab_edges")
    if custom is None:
        widths = graded_widths()
        edges = graded_edges()
    else:
        edges = np.asarray(custom, dtype=np.float64)
        widths = np.diff(edges)
    if edges.ndim != 1 or len(widths) < 1 or not np.isfinite(edges).all() or np.any(widths <= 0):
        raise ValueError("Need strictly increasing finite slab_edges")
    return edges, widths


def defect_rule(time_degree):
    """Build the independent 2*time_degree+3 Gauss-Legendre rule for off-node defect auditing."""
    _load_jax()
    return tuple(map(jnp.asarray, gauss_time_basis(time_degree, 2 * time_degree + 3)))


def lake_residual(c, inlet, width, kappa, bt, bd, w, lam, force):
    """Evaluate quadrature-weighted modal lake diffusion residuals across all spatial modes."""
    _load_jax()
    z, zdot = slab_state(c, inlet, width, bt, bd)
    return jnp.sqrt(w)[:, None] * (zdot + kappa * (lam[None] * z + force[None]))


def modal_factors(width, kappa, fixed):
    """Compute batched thin QR factorizations for all diagonalized lake modes on one slab width."""
    _load_jax()
    basis, derivative, weights, rates, _ = fixed
    roots = jnp.sqrt(weights)[:, None]
    matrix = derivative * roots / width + kappa * rates[:, None, None] * basis * roots
    orthogonal, triangular = jnp.linalg.qr(matrix)
    return matrix, orthogonal, triangular


def modal_state(factors, inlet, kappa, fixed):
    """Solve batched modal temporal least-squares problems reusing precomputed thin QR factors."""
    _load_jax()
    matrix, orthogonal, triangular = factors
    _, _, weights, rates, forcing = fixed
    load = -kappa * (rates * inlet + forcing)[:, None, None] * jnp.sqrt(weights)[:, None]
    coefficients = jax.lax.linalg.triangular_solve(
        triangular, orthogonal.swapaxes(-1, -2) @ load, left_side=True, lower=False
    )
    residual = matrix @ coefficients - load
    gradient = scaled_gradient(matrix, residual[..., 0])
    return coefficients, load, residual, gradient


def observation_prefix(times, end):
    """Validate a stage horizon end time and return the clipped end plus active timestamp mask."""
    end = float(times[-1] if end is None else end)
    if not np.isfinite(end) or not 0 < end <= times[-1] + TIME_TOLERANCE:
        raise ValueError("Release prefix must lie within the observation horizon")
    end = min(end, float(times[-1]))
    keep = np.asarray(times) <= end + TIME_TOLERANCE
    if not np.any(keep):
        raise ValueError("Release prefix must include at least one observation")
    return end, keep


def validate_prefixes(prefixes, observation_times, report_times):
    """Verify strictly increasing stage prefixes covering the observation horizon and reporting times."""
    ends = np.asarray(prefixes, dtype=float)
    if ends.ndim != 1 or not ends.size or not np.isfinite(ends).all():
        raise ValueError("Release prefixes must be a nonempty finite sequence")
    if np.any(np.diff(ends) <= 0):
        raise ValueError("Release prefixes must be strictly increasing")
    for end in ends:
        observation_prefix(observation_times, end)
    horizon = float(observation_times[-1])
    if abs(ends[-1] - horizon) > TIME_TOLERANCE:
        raise ValueError("Final release prefix must cover the full observation horizon")
    times = np.asarray(report_times, dtype=float)
    if (
        times.ndim != 1
        or not times.size
        or not np.isfinite(times).all()
        or np.any(np.diff(times) < 0)
        or times[0] < 0
        or times[-1] > horizon + TIME_TOLERANCE
    ):
        raise ValueError("Reporting times must lie within the solved release horizon")
    return ends.tolist()


def cn_march(
    eigenvalues,
    forcing,
    kappa,
    dt,
    steps,
    initial,
    retained_steps,
    tangent=None,
    observation_steps=(),
):
    """Advance diagonal modal Crank-Nicolson states and optional parameter tangent columns."""
    scale = 0.5 * dt * kappa
    denominator = 1.0 + scale * eigenvalues
    gain = (1.0 - scale * eigenvalues) / denominator
    drive = -2.0 * scale * forcing / denominator
    if tangent is not None:
        gain_q = -2.0 * scale * eigenvalues / denominator**2
        drive_q = -2.0 * scale * forcing / denominator**2
    current = initial
    retained = set(int(s) for s in retained_steps)
    states = [current] if 0 in retained else []
    sampled = []
    for n in range(1, steps + 1):
        if tangent is not None:
            tangent = gain[:, None] * tangent
            tangent[:, 0] += gain_q * current + drive_q
            if n in observation_steps:
                sampled.append(tangent.copy())
        current = gain * current + drive
        if n in retained:
            states.append(current)
    states = np.asarray(states)
    if not np.isfinite(states).all():
        raise UnresolvedTrial("Nonfinite modal CN state")
    return states, tangent, sampled


class LakeReleaseOracle(StateOracle):
    """MOBS batched thin-QR oracle for 5-parameter lake pollutant release identification."""

    def __init__(self, model, release, obs, protocol, out=None):
        """Precompute temporal quadrature rules, station features, and unique slab-width mappings."""
        _load_jax()
        super().__init__(out)
        self.model = model
        self.release = release
        q_cfg = protocol["quadrature"]
        self.accuracy = InnerAccuracy.from_quadrature(q_cfg)
        self.time_degree = int(q_cfg["time_degree"])
        self.terms = self.time_degree + 1
        time_nodes = int(q_cfg["time_nodes"])
        if time_nodes < self.terms:
            raise ValueError("Modal least squares requires time_nodes >= time_degree + 1")
        time_rule = q_cfg.get("time_rule", "uniform")
        self.edges, self.widths = resolve_edges(q_cfg)
        self.active = len(self.widths)
        self.unique_times = np.asarray(obs["times"], dtype=np.float64)
        self.nstations = len(obs["station_xy"])
        self.station_feature = jnp.asarray(
            cheb_2d(obs["station_xy"], model.degree)[0] @ model.space_map
        )
        self.target = jnp.asarray(obs["values"], dtype=jnp.float64)
        self.mask = jnp.ones(self.target.size, dtype=jnp.float64)
        self.fixed = tuple(
            map(
                jnp.asarray,
                (
                    *time_quadrature(self.time_degree, time_nodes, time_rule),
                    model.eigenvalues,
                    model.forcing,
                ),
            )
        )
        self.defect_rule = defect_rule(self.time_degree)
        unique_w, indices = np.unique(self.widths, return_inverse=True)
        self.metric_count = len(unique_w)
        self.unique_widths = jnp.asarray(unique_w)
        self.width_ids = jnp.asarray(indices, dtype=jnp.int32)
        owners = slab_owner(self.edges, self.unique_times, count=len(self.widths))
        local = (self.unique_times - self.edges[owners]) / self.widths[owners]
        self.observation_owners = jnp.asarray(owners, dtype=jnp.int32)
        self.observation_basis = jnp.asarray(time_basis(local, self.time_degree)[0])
        self.trajectory = self.compile_modes(self._trajectory)
        self.work = []

    def stage(self, end=None, out=None):
        """Restrict active slabs and station mask to observations up to end, resetting work logs."""
        end, keep_t = observation_prefix(self.unique_times, end)
        super().stage(out)
        self.work = []
        edge_count = int(np.searchsorted(self.edges, end, side="left"))
        owners = np.asarray(self.observation_owners)
        self.active = max(edge_count, int(owners[keep_t].max()) + 1)
        self.mask = jnp.asarray(np.repeat(keep_t, self.nstations), dtype=jnp.float64)

    def _trajectory(self, q, active, mask, sensitivities):
        """Scan causal slabs using width-reused thin QR and two-solve implicit least-squares tangents."""
        kappa = self.release.parameters(q)[0]
        if sensitivities:
            (dm, dinitial), (mean, initial) = self.release._linearize_fn(q)
        else:
            mean, initial = self.release._project(q)
            dinitial = jnp.zeros((self.model.rank, q.size))
            dm = None
        basis, _, weights, rates, source = self.fixed
        sqrt_weights = jnp.sqrt(weights)
        matrix_derivative = kappa * rates[:, None, None] * basis * sqrt_weights[:, None]
        matrices, bases, factors = jax.vmap(
            lambda width: modal_factors(width, kappa, self.fixed)
        )(self.unique_widths)

        def slab(carry, sample):
            """Solve one lake slab across all spatial modes and guard carry updates with valid."""
            inlet, inlet_tangent, _ = carry
            wid, width = sample
            A, Q, R = matrices[wid], bases[wid], factors[wid]
            x, b, residual, gradient = modal_state((A, Q, R), inlet, kappa, self.fixed)
            c = x[:, :, 0].T
            defect = width * jnp.linalg.norm(
                lake_residual(c, inlet, width, kappa, *self.defect_rule, rates, source)
            )
            if sensitivities:
                At = A.swapaxes(-1, -2)
                db = (
                    -(kappa * rates)[:, None, None]
                    * sqrt_weights[None, :, None]
                    * inlet_tangent[:, None, :]
                )
                forcing = -(At @ db)
                operator_term = matrix_derivative.swapaxes(-1, -2) @ residual + At @ (
                    matrix_derivative @ x - b
                )
                forcing = forcing.at[:, :, 0].add(operator_term[:, :, 0])
                y = jax.lax.linalg.triangular_solve(
                    R, -forcing, left_side=True, lower=False, transpose_a=True
                )
                dx = jax.lax.linalg.triangular_solve(R, y, left_side=True, lower=False)
                err = jnp.linalg.norm(At @ (A @ dx) + forcing, axis=1) / jnp.maximum(
                    jnp.linalg.norm(forcing, axis=1), 1e-20
                )
                error = err.max()
            else:
                dx = jnp.zeros((len(rates), self.terms, q.size))
                error = jnp.float64(0.0)
            valid = (
                (error <= self.accuracy.sensitivity)
                & (defect <= self.accuracy.defect)
                & (gradient <= self.accuracy.gradient)
            )
            audit = dict(valid=valid, gradient=gradient, defect=defect, sensitivity_relative=error)
            next_inlet = jnp.where(valid, inlet + c.sum(axis=0), inlet)
            next_tangent = jnp.where(valid, inlet_tangent + dx.sum(axis=1), inlet_tangent)
            return (next_inlet, next_tangent, valid), (
                c,
                inlet,
                dx.transpose(1, 0, 2),
                inlet_tangent,
                audit,
            )

        _, (c, z, dc, dz, audits) = causal_scan(
            slab,
            (initial, dinitial, jnp.bool_(True)),
            (self.width_ids, jnp.asarray(self.widths)),
            valid=lambda carry: carry[2],
            active=active,
            skipped=lambda carry, _sample: (
                jnp.zeros((self.terms, len(rates))),
                carry[0],
                jnp.zeros((self.terms, len(rates), q.size)),
                carry[1],
                dict(
                    valid=jnp.bool_(False),
                    gradient=jnp.float64(jnp.inf),
                    defect=jnp.float64(jnp.inf),
                    sensitivity_relative=jnp.float64(jnp.inf),
                ),
            ),
        )
        owners, b = self.observation_owners, self.observation_basis
        states_at_t = z[owners] + jnp.einsum("tk,tkr->tr", b, c[owners])
        prediction = mean + states_at_t @ self.station_feature.T
        rows = (prediction - self.target).ravel()
        if sensitivities:
            dstates = dz[owners] + jnp.einsum("tk,tkrp->trp", b, dc[owners])
            jac = (dm[None, None, :] + jnp.einsum("sr,trp->tsp", self.station_feature, dstates)).reshape(
                -1, q.size
            )
        else:
            jac = jnp.zeros((rows.size, q.size))
        weight = jnp.sqrt(jnp.sum(mask))
        return c, rows * mask / weight, jac * mask[:, None] / weight, audits

    def solve(self, q, sensitivities):
        """Validate release parameters, run the compiled QR scan, and enforce inner gates."""
        kappa = float(self.release.validate(q)[0])
        coefficients, *host = self.trajectory[sensitivities](
            jnp.asarray(q), jnp.int32(self.active), self.mask
        )
        rows, jacobian, audits = jax.device_get(host)
        records = [
            dict(slab=i + 1, **{name: values[i].item() for name, values in audits.items()})
            for i in range(self.active)
        ]
        for row in records:
            if not row["valid"]:
                raise UnresolvedTrial(f"Unresolved lake state: {row}")
        maximum = max(row["sensitivity_relative"] for row in records)
        if not np.isfinite(maximum) or maximum > self.accuracy.sensitivity:
            raise UnresolvedTrial(f"Lake state sensitivity failed: {maximum}")
        self.work.append(dict(q=q.tolist(), sensitivities=sensitivities, records=records))
        state = dict(
            kappa=kappa,
            coefficients=coefficients,
            value=0.5 * float(rows @ rows),
            records=records,
        )
        if sensitivities:
            state.update(residual=rows, jacobian=jacobian, sensitivity_relative=maximum)
        return state

    def details(self, state):
        """Log diffusivity alongside each oracle call."""
        return dict(parameter=state["kappa"])

    def checkpoint_payload(self, q, report_times):
        """Build a full-horizon MOBS lake release checkpoint from the retained accepted iterate."""
        state = self.require_accepted(q, "Release checkpoint requires the final accepted iterate")
        validate_prefixes([self.edges[-1]], [self.edges[-1]], report_times)
        if self.active != len(self.widths) or len(state["records"]) != len(self.widths):
            raise ValueError("A release checkpoint requires a resolved full-horizon stage")
        mean, initial = self.release.project(jnp.asarray(q))
        parameters = np.asarray(self.release.parameters(q))
        return dict(
            representation="mobs_modal_slabs",
            initial=np.asarray(initial),
            coefficients=np.asarray(state["coefficients"]),
            edges=self.edges,
            space_map=self.model.space_map,
            lift_raw=np.asarray([float(mean)]),
            lift_degree=0,
            spatial_degree=self.model.degree,
            time_degree=self.time_degree,
            eigenvalues=self.model.eigenvalues,
            forcing=np.zeros(self.model.rank),
            inferred_diffusivity=parameters[0],
            release_parameters=parameters,
        )


class CNReleaseOracle(StateOracle):
    """Modal Crank-Nicolson oracle for 5-parameter lake release identification on CPU."""

    def __init__(self, model, release, obs, *, dt=0.00025, out=None, report_times=None):
        """Precompute station modal features and retained reporting steps."""
        _load_jax()
        super().__init__(out)
        self.model = model
        self.release = release
        self.eigenvalues = np.asarray(model.eigenvalues)
        self.forcing = np.zeros(model.rank, dtype=np.float64)
        self.feature = cheb_2d(obs["station_xy"], model.degree)[0] @ model.space_map
        self.times = np.asarray(obs["times"], dtype=np.float64)
        self.data = np.asarray(obs["values"], dtype=np.float64)
        duration = float(self.times[-1])
        self.steps = round(duration / dt)
        self.dt = duration / self.steps
        self.active_steps = self.steps
        self.owners = np.rint(self.times / self.dt).astype(int)
        np.testing.assert_allclose(self.owners * self.dt, self.times, atol=1e-13, rtol=0)
        if report_times is None:
            self.retained_steps = np.arange(self.steps + 1)
        else:
            positions = np.round(np.asarray(report_times) / self.dt, 12)
            self.retained_steps = np.unique(
                np.r_[0, self.owners, np.floor(positions), np.ceil(positions), self.steps]
            ).astype(int)
        self.observation_steps = set(int(s) for s in self.owners)
        self.mask = np.ones(len(self.times), dtype=bool)

    def stage(self, end=None, out=None):
        """Restrict the Crank-Nicolson march and observation mask to timestamps up to end."""
        end, keep = observation_prefix(self.times, end)
        super().stage(out)
        self.active_steps = max(round(end / self.dt), int(self.owners[keep].max()))
        self.mask = keep
        self.observation_steps = set(int(s) for s in self.owners[keep])

    def solve(self, q, sensitivities):
        """March diagonal modal CN states and exact discrete parameter tangents."""
        kappa = float(self.release.validate(q)[0])
        if sensitivities:
            (dm, tangent), (mean, initial) = self.release.linearize(jnp.asarray(q))
            tangent = np.asarray(tangent)
        else:
            mean, initial = self.release.project(jnp.asarray(q))
            tangent = None
        steps = np.union1d(
            self.retained_steps[self.retained_steps < self.active_steps], self.active_steps
        )
        states, _, sampled = cn_march(
            self.eigenvalues,
            self.forcing,
            kappa,
            self.dt,
            self.active_steps,
            np.asarray(initial),
            steps,
            tangent if sensitivities else None,
            self.observation_steps,
        )
        keep = self.mask
        prediction = (
            float(mean) + states[np.searchsorted(steps, self.owners[keep])] @ self.feature.T
        )
        weight = np.sqrt(np.sum(keep) * self.feature.shape[0])
        rows = np.zeros_like(self.data)
        rows[keep] = (prediction - self.data[keep]) / weight
        result = dict(
            diffusivity=kappa,
            states=states,
            state_steps=steps,
            prediction=prediction,
            mean=float(mean),
            value=0.5 * float(np.sum(rows * rows)),
        )
        if sensitivities:
            jac = np.zeros(self.data.shape + (q.size,))
            jac[keep] = (
                np.asarray(dm)[None, None, :]
                + np.einsum("sr,trp->tsp", self.feature, np.asarray(sampled))
            ) / weight
            result.update(residual=rows.ravel(), jacobian=jac.reshape(-1, q.size))
        return result

    def details(self, state):
        """Log diffusivity alongside each oracle call."""
        return dict(parameter=state["diffusivity"])

    def checkpoint_payload(self, q, report_times):
        """Build a full-horizon modal CN checkpoint from the retained accepted iterate."""
        state = self.require_accepted(q, "CN checkpoint requires the final accepted iterate")
        validate_prefixes([self.times[-1]], [self.times[-1]], report_times)
        if self.active_steps != self.steps or state["state_steps"][-1] != self.steps:
            raise ValueError("A release checkpoint requires a resolved full-horizon stage")
        mean, initial = self.release.project(jnp.asarray(q))
        parameters = np.asarray(self.release.parameters(q))
        positions = np.round(np.asarray(report_times) / self.dt, 12)
        owners = np.unique(np.r_[np.floor(positions), np.ceil(positions)]).astype(int)
        indices = np.searchsorted(state["state_steps"], owners)
        if np.any(indices >= len(state["state_steps"])) or not np.array_equal(
            state["state_steps"][indices], owners
        ):
            raise ValueError("Missing CN steps bracketing the requested reporting times")
        return dict(
            representation="chebyshev_cn",
            initial=np.asarray(initial),
            states=state["states"][indices],
            times=owners * self.dt,
            space_map=self.model.space_map,
            lift_raw=np.asarray([float(mean)]),
            lift_degree=0,
            spatial_degree=self.model.degree,
            eigenvalues=self.model.eigenvalues,
            forcing=np.zeros(self.model.rank),
            inferred_diffusivity=parameters[0],
            release_parameters=parameters,
        )


class FEMCNReleaseOracle(StateOracle):
    """Boundary-fitted P2 FEM + Crank-Nicolson release oracle with exact discrete forward tangents."""

    def __init__(self, mesh, polygon, obs, prior, *, dt=0.005, report_times=None, out=None):
        """Assemble P2 mass/stiffness matrices, station probe operator, and reporting step schedule."""
        from skfem import Basis, BilinearForm, ElementTriP2, asm
        from skfem.helpers import dot, grad

        super().__init__(out)
        self.mesh = mesh
        self.polygon = polygon
        self.prior = np.asarray(prior, dtype=np.float64)
        self.dt = float(dt)
        self.basis = Basis(mesh, ElementTriP2())
        self.M = asm(BilinearForm(lambda u, v, _: u * v), self.basis).tocsc()
        self.K = asm(BilinearForm(lambda u, v, _: dot(grad(u), grad(v))), self.basis).tocsc()
        self.doflocs = self.basis.doflocs.T.copy()
        self.P_obs = self.basis.probes(obs["station_xy"].T).tocsr()
        self.times = np.asarray(obs["times"], dtype=np.float64)
        self.data = np.asarray(obs["values"], dtype=np.float64)
        self.steps = int(round(float(self.times[-1]) / self.dt))
        self.active_steps = self.steps
        self.owners = np.rint(self.times / self.dt).astype(int)
        np.testing.assert_allclose(self.owners * self.dt, self.times, atol=1e-12, rtol=0)
        self.mask = np.ones(len(self.times), dtype=bool)
        self.obs_step_map = {int(st): idx for idx, st in enumerate(self.owners)}
        if report_times is not None:
            pos = np.round(np.asarray(report_times) / self.dt, 12)
            self.retained_steps = np.unique(
                np.r_[0, self.owners, np.floor(pos), np.ceil(pos), self.steps]
            ).astype(int)
        else:
            self.retained_steps = np.arange(self.steps + 1)

    def parameters(self, q):
        """Return validated physical release parameters [kappa, x0, y0, A, sigma] for offsets q."""
        return validate_release(self.prior, q, self.polygon)

    def stage(self, end=None, out=None):
        """Restrict the FEM Crank-Nicolson march and station mask to timestamps up to end."""
        end, keep = observation_prefix(self.times, end)
        super().stage(out)
        self.active_steps = max(int(round(end / self.dt)), int(self.owners[keep].max()))
        self.mask = keep
        self.obs_step_map = {int(st): idx for idx, st in enumerate(self.owners) if keep[idx]}

    def _initial(self, q, sensitivities):
        """Evaluate the Gaussian release and exact analytical parameter derivatives at P2 DOF locations."""
        p = self.parameters(q)
        kappa, x0, y0, amp, sig = p
        dx = self.doflocs[:, 0] - x0
        dy = self.doflocs[:, 1] - y0
        r2 = dx * dx + dy * dy
        inv_s2 = 1.0 / (sig * sig)
        g = amp * np.exp(-0.5 * r2 * inv_s2)
        u0 = 1.0 + g
        if not sensitivities:
            return kappa, u0, None
        U0 = np.zeros((len(u0), 5), dtype=np.float64)
        U0[:, 1] = g * dx * inv_s2
        U0[:, 2] = g * dy * inv_s2
        U0[:, 3] = g
        U0[:, 4] = g * r2 * inv_s2
        return kappa, u0, U0

    def solve(self, q, sensitivities):
        """Factor (M + 0.5*dt*kappa*K) once and march P2 nodal states and exact discrete tangents."""
        kappa, u, U = self._initial(q, sensitivities)
        half = 0.5 * self.dt * kappa
        A = (self.M + half * self.K).tocsc()
        B = (self.M - half * self.K).tocsc()
        lu = spla.splu(A)

        n_t, n_s = self.data.shape
        pred = np.zeros((n_t, n_s), dtype=np.float64)
        jac = np.zeros((n_t, n_s, 5), dtype=np.float64) if sensitivities else None
        keep_set = {int(s) for s in self.retained_steps if s <= self.active_steps}
        keep_set.add(self.active_steps)
        saved = {0: u.copy()} if 0 in keep_set else {}

        for step in range(1, self.active_steps + 1):
            u_next = lu.solve(B @ u)
            if sensitivities:
                rhs = B @ U
                rhs[:, 0] -= half * (self.K @ (u_next + u))
                U = lu.solve(rhs)
            u = u_next
            if step in self.obs_step_map:
                idx = self.obs_step_map[step]
                pred[idx] = self.P_obs @ u
                if sensitivities:
                    jac[idx] = self.P_obs @ U
            if step in keep_set:
                saved[step] = u.copy()

        keep = self.mask
        weight = np.sqrt(np.sum(keep) * n_s)
        rows = np.zeros_like(self.data)
        rows[keep] = (pred[keep] - self.data[keep]) / weight
        result = dict(
            diffusivity=float(kappa),
            saved=saved,
            prediction=pred,
            value=0.5 * float(np.sum(rows * rows)),
        )
        if sensitivities:
            jac_masked = np.zeros_like(jac)
            jac_masked[keep] = jac[keep] / weight
            result.update(residual=rows.ravel(), jacobian=jac_masked.reshape(-1, 5))
        return result

    def details(self, state):
        """Log diffusivity alongside each FEM oracle call."""
        return dict(parameter=state["diffusivity"])

    def checkpoint_payload(self, q, report_times):
        """Build a lightweight P2 FEM checkpoint from the retained accepted iterate without reference I/O."""
        state = self.require_accepted(q, "FEM checkpoint requires the final accepted iterate")
        validate_prefixes([self.times[-1]], [self.times[-1]], report_times)
        if self.active_steps != self.steps:
            raise ValueError("A FEM release checkpoint requires a resolved full-horizon stage")
        pos = np.round(np.asarray(report_times) / self.dt, 12)
        owners = np.unique(np.r_[np.floor(pos), np.ceil(pos)]).astype(int)
        if any(int(s) not in state["saved"] for s in owners):
            raise ValueError("Missing FEM CN steps bracketing the requested reporting times")
        parameters = self.parameters(q)
        return dict(
            representation="fem_p2_cn",
            mesh_points=self.mesh.p,
            mesh_triangles=self.mesh.t,
            times=owners * self.dt,
            nodal_states=np.vstack([state["saved"][int(s)] for s in owners]),
            prediction=state["prediction"],
            inferred_diffusivity=parameters[0],
            release_parameters=parameters,
        )


def lake_field(ck, xy, times, *, features=None, lift=None):
    """Independently reconstruct the MOBS modal slab field at spatial points xy and query times."""
    if features is None:
        features = cheb_2d(xy, int(ck["spatial_degree"]))[0] @ ck["space_map"]
    if lift is None:
        lift = cheb_2d(xy, int(ck["lift_degree"]))[0] @ ck["lift_raw"]
    coefficients, edges = ck["coefficients"], ck["edges"]
    inlets = np.r_[
        ck["initial"][None],
        ck["initial"][None] + np.cumsum(coefficients.sum(axis=1), axis=0),
    ]
    owners = slab_owner(edges, times, count=len(coefficients))
    values = []
    for t, i in zip(times, owners):
        s = np.clip((t - edges[i]) / (edges[i + 1] - edges[i]), 0.0, 1.0)
        bt = time_basis(np.array([s]), int(ck["time_degree"]))[0][0]
        values.append(lift + features @ (inlets[i] + bt @ coefficients[i]))
    return np.asarray(values)


def run_lake_forward(out, protocol, method, started, *, slab_limit=None):
    """Execute the fixed-diffusivity forward lake control using MOBS modal QR or modal CN."""
    q_cfg = protocol["quadrature"]
    kappa = float(protocol["diffusivity"])
    if method == "numerical":
        setup_started = time.perf_counter()
        model, sites, area = gaussian_model(protocol)
        setup_seconds = time.perf_counter() - setup_started
        times = np.load(ROOT / "data/lake/report_times.npy")
        dt_req = float(protocol["numerical"]["dt"])
        steps = round(float(times[-1]) / dt_req)
        dt = float(times[-1]) / steps
        owners = np.rint(times / dt).astype(int)
        np.testing.assert_allclose(owners * dt, times, atol=1e-13)
        solve_started = time.perf_counter()
        states, _, _ = cn_march(
            model.eigenvalues,
            model.forcing,
            kappa,
            dt,
            steps,
            np.zeros(model.rank),
            owners,
        )
        states = states[np.searchsorted(np.unique(owners), owners)]
        solve_seconds = time.perf_counter() - solve_started
        proto_out = dict(
            protocol,
            method="chebyshev_cn",
            interior_sites=sites,
            spatial_amplitudes=model.retained_rank,
            free_correction_amplitudes=model.rank,
            quadrature_area=area,
            steps=steps,
            dt=dt,
        )
        write_json(out / "protocol.json", proto_out)
        write_json(out / "execution.json", execution_record())
        np.savez_compressed(
            out / "checkpoint.npz",
            representation="chebyshev_cn",
            states=states,
            times=times,
            space_map=model.space_map,
            lift_raw=model.lift_raw,
            lift_degree=model.lift_degree,
            spatial_degree=model.degree,
            eigenvalues=model.eigenvalues,
            forcing=model.forcing,
            coefficient_mass_constraint=model.mass_constraint,
            inferred_diffusivity=kappa,
        )
        summary = dict(
            status="completed",
            problem="lake",
            mode="forward",
            method="chebyshev_cn",
            parameter=kappa,
            setup_seconds=setup_seconds,
            solve_seconds=solve_seconds,
            steps=steps,
            dt=dt,
            maximum_mass_drift=float(np.max(np.abs(states @ model.mass_constraint))),
            training_process_seconds=time.perf_counter() - started,
            reference_used_in_fit=False,
        )
        finish(out, summary, dict(status="completed"))
        return summary

    _load_jax()
    require_backend("gpu")
    write_json(out / "execution.json", execution_record())
    setup_started = time.perf_counter()
    model, sites, area = gaussian_model(protocol)
    edges, widths = resolve_edges(q_cfg)
    limit = len(widths) if slab_limit is None else int(slab_limit)
    if not 1 <= limit <= len(widths):
        raise ValueError("slab_limit must lie within the configured partition")
    degree, nodes = int(q_cfg["time_degree"]), int(q_cfg["time_nodes"])
    bt, bd, bw = time_quadrature(degree, nodes, q_cfg.get("time_rule", "uniform"))
    d_rule = defect_rule(degree)
    fixed = tuple(map(jnp.asarray, (bt, bd, bw, model.eigenvalues, model.forcing)))
    accuracy = InnerAccuracy.from_quadrature(q_cfg)
    unique_w, width_ids = np.unique(widths, return_inverse=True)
    unique_w_j = jnp.asarray(unique_w)
    width_ids_j = jnp.asarray(width_ids, dtype=jnp.int32)
    widths_j = jnp.asarray(widths)
    initial = jnp.zeros(model.rank)
    zero = jnp.zeros((degree + 1, model.rank))
    jax.block_until_ready(zero)
    setup_seconds = time.perf_counter() - setup_started

    @jax.jit
    def march(active):
        """Scan active forward lake slabs using width-reused batched thin QR."""
        matrices, bases, factors = jax.vmap(lambda w: modal_factors(w, kappa, fixed))(unique_w_j)

        def slab(carry, sample):
            """Solve one forward lake slab and guard continuity transfer with valid."""
            inlet, _ = carry
            wid, width = sample
            x, _, _, gradient = modal_state(
                (matrices[wid], bases[wid], factors[wid]), inlet, kappa, fixed
            )
            c = x[..., 0].T
            defect = width * jnp.linalg.norm(
                lake_residual(c, inlet, width, kappa, *d_rule, fixed[3], fixed[4])
            )
            ok = (gradient <= accuracy.gradient) & (defect <= accuracy.defect)
            return (jnp.where(ok, inlet + c.sum(axis=0), inlet), ok), (
                c,
                inlet,
                gradient,
                defect,
                ok,
            )

        _, outputs = causal_scan(
            slab,
            (initial, jnp.bool_(True)),
            (width_ids_j, widths_j),
            valid=lambda carry: carry[1],
            skipped=lambda carry, _: (
                zero,
                carry[0],
                jnp.float64(jnp.inf),
                jnp.float64(jnp.inf),
                jnp.bool_(False),
            ),
            active=active,
        )
        return outputs

    began = time.perf_counter()
    coeffs, _, gradients, defects, valids = jax.device_get(march(jnp.int32(limit)))
    solve_seconds = time.perf_counter() - began
    valids_lim = valids[:limit]
    stop = int(np.flatnonzero(~valids_lim)[0]) + 1 if not np.all(valids_lim) else limit
    records = [
        dict(
            slab=i + 1,
            scaled_gradient_inf=float(gradients[i]),
            physical_defect=float(defects[i]),
            valid=bool(valids[i]),
        )
        for i in range(stop)
    ]
    write_json(out / "protocol.json", dict(protocol, method="mobs", spatial_sites=sites, area=area))
    write_json(out / "records.json", records)
    prefix_ok = len(records) == limit and all(r["valid"] for r in records)
    full = prefix_ok and limit == len(widths)
    np.savez_compressed(
        out / "checkpoint.npz",
        representation="mobs_modal_slabs",
        initial=np.zeros(model.rank),
        coefficients=np.asarray(coeffs[:stop]),
        edges=edges,
        space_map=model.space_map,
        lift_raw=model.lift_raw,
        lift_degree=model.lift_degree,
        spatial_degree=model.degree,
        time_degree=degree,
        inferred_diffusivity=kappa,
        eigenvalues=model.eigenvalues,
        forcing=model.forcing,
        coefficient_mass_constraint=model.mass_constraint,
    )
    summary = dict(
        status="completed" if full else "prefix_completed" if prefix_ok else "unresolved",
        problem="lake",
        mode="forward",
        method="mobs",
        complete_domain=full,
        requested_slabs=len(widths),
        attempted_slabs=len(records),
        completed_slabs=sum(r["valid"] for r in records),
        parameter=kappa,
        setup_seconds=setup_seconds,
        solve_seconds_including_jit=solve_seconds,
        training_process_seconds=time.perf_counter() - started,
        max_scaled_gradient=max(r["scaled_gradient_inf"] for r in records),
        max_physical_defect=max(r["physical_defect"] for r in records),
        reference_used_in_fit=False,
    )
    finish(out, summary)
    return summary


def run_lake_source(
    out,
    protocol,
    method,
    started,
    *,
    forward_control=False,
    fem_h=None,
    fem_dt=None,
):
    """Execute 5-parameter lake release identification or forward control for MOBS, modal CN, or P2 FEM+CN."""
    if method == "mobs":
        require_backend("gpu")
    proto = dict(protocol)
    obs, _, _ = load_npz(proto["observations"], proto["observations_sha256"])
    report_times = np.load(ROOT / "data/lake/report_times.npy")
    prefixes = validate_prefixes(proto["prefix_ends"], obs["times"], report_times)
    if method == "fem":
        write_json(
            out / "execution.json",
            dict(device="cpu", backend="numpy/scipy/skfem", interpreter=sys.executable),
        )
    else:
        _load_jax()
        write_json(out / "execution.json", execution_record())
    prior = np.asarray(proto["release"]["prior"], dtype=np.float64)
    extra_meta = {}
    if method == "fem":
        polygon = lake_polygon()
        fem_cfg = proto.get("fem", {})
        h_val = float(fem_cfg.get("h", 0.16) if fem_h is None else fem_h)
        dt_val = float(fem_cfg.get("dt", 0.005) if fem_dt is None else fem_dt)
        mesh = lake_mesh(polygon, h_target=h_val)
        oracle = FEMCNReleaseOracle(
            mesh, polygon, obs, prior, dt=dt_val, report_times=report_times, out=out
        )
        param_fn = oracle.parameters
        method_label = "fem_p2_cn"
        extra_meta = dict(
            fem=dict(h=h_val, dt=dt_val, triangles=int(mesh.nelements), dofs=int(oracle.basis.N)),
            triangles=int(mesh.nelements),
            dofs=int(oracle.basis.N),
            dt=dt_val,
        )
    else:
        model, xy, weights, polygon = release_model(proto["quadrature"])
        release = Release(model, xy, weights, prior, polygon=polygon)
        if method == "numerical":
            oracle = CNReleaseOracle(
                model,
                release,
                obs,
                dt=float(proto["numerical"]["dt"]),
                out=out,
                report_times=report_times,
            )
            method_label = "chebyshev_cn"
        else:
            oracle = LakeReleaseOracle(model, release, obs, proto, out=out)
            method_label = "mobs"
        param_fn = lambda point: np.asarray(release.parameters(point))

    noisy = bool(proto.get("noisy"))
    settings = configure_outer(proto.get("outer"), noisy=noisy)
    targets = gradient_targets(proto, len(prefixes), noisy=noisy)
    q = np.zeros(5, dtype=np.float64)
    history, stages = [], []
    if forward_control:
        truth = initial_parameters(polygon)
        q = np.array(
            [
                np.log(0.1 / prior[0]),
                truth["centre"][0] - prior[1],
                truth["centre"][1] - prior[2],
                np.log(truth["amplitude"] / prior[3]),
                np.log(truth["sigma"] / prior[4]),
            ],
            dtype=np.float64,
        )
        oracle.stage(prefixes[-1], out=out)
        oracle.evaluate(q, False)
        oracle.accept(q)
        fit = dict(
            data_loss=oracle.accepted["value"],
            parameter_fitted=False,
            stop_reason="fixed_parameters",
        )
    else:
        for index, end in enumerate(prefixes):
            oracle.stage(end, out=out)

            def callback(point, loss, gradient, iteration, index=index, end=end):
                """Format one accepted outer iteration for history.json."""
                return dict(
                    stage=index,
                    end=end,
                    iteration=iteration,
                    parameters=param_fn(point).tolist(),
                    offsets=point.tolist(),
                    loss=loss,
                    gradient=np.asarray(gradient).tolist(),
                    elapsed_process_seconds=time.perf_counter() - started,
                )

            fit, q = fit_stage(
                oracle,
                settings,
                targets[index],
                q,
                history,
                out,
                out / "outer_trials.jsonl",
                callback,
                accept=True,
                stage=index,
            )
            stages.append(dict(fit, end=end))
            write_json(out / "stages.json", stages)

    state = oracle.require_accepted(q)
    parameters = param_fn(q)
    if method == "mobs":
        write_json(out / "forward_work.json", oracle.work)
    np.savez_compressed(out / "checkpoint.npz", **oracle.checkpoint_payload(q, report_times))
    factors = parameters.copy()
    factors[1:3] = 1.0
    uncertainty = noisy_uncertainty(
        fit, obs["values"].size, noisy and not forward_control, factors=factors
    )
    proto.update(
        mode="source",
        parameter_fitted=not forward_control,
        method=method_label,
        outer=settings,
        reference_used_in_fit=False,
    )
    if "fem" in extra_meta:
        proto["fem"] = extra_meta["fem"]
    write_json(out / "protocol.json", proto)
    status = (
        dict(status="completed", state_resolved=True, outer_converged=None, outer_stop_reason=None)
        if forward_control
        else fit_status(fit)
    )
    summary = dict(
        fit,
        **status,
        **uncertainty,
        problem="lake",
        mode="source",
        method=method_label,
        noisy=noisy,
        inferred_parameters=parameters.tolist(),
        parameter=float(parameters[0]),
        stages=stages,
        curvature_condition=None if forward_control else float(np.linalg.cond(fit["curvature"])),
        training_process_seconds=time.perf_counter() - started,
        reference_used_in_fit=False,
        maximum_sensitivity_relative_residual=state.get("sensitivity_relative"),
    )
    for key in ("triangles", "dofs", "dt"):
        if key in extra_meta:
            summary[key] = extra_meta[key]
    finish(out, summary, status)
    return summary
