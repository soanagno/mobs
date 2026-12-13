"""Kuramoto-Sivashinsky MOBS and ETDRK4 oracles and forward/inverse run drivers."""

import time
import numpy as np
import mobs  # noqa: F401
from mobs.core.basis import fourier_values, slab_owner, space_basis, time_basis
from mobs.core.linear import causal_scan, newton_root, root_tangents
from mobs.core.outer import (
    StateOracle,
    UnresolvedTrial,
    configure_outer,
    fit_stage,
    gradient_targets,
    noisy_uncertainty,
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
from mobs.cases.ks.model import KSModel, SpectralETDRK4, initial_state, time_tables
import jax
import jax.numpy as jnp


def _ks_residual(c, inlet, logs, width, features):
    """Evaluate KS slab collocation residual at log PDE parameters."""
    return KSModel.residual(c, inlet, width, jnp.exp(logs), *features[:7])


def _ks_jacobian(c, inlet, logs, width, features):
    """Evaluate dense KS slab collocation Jacobian at log PDE parameters."""
    return KSModel.jacobian(c, inlet, width, jnp.exp(logs), *features[:7])


def _ks_defect(c, inlet, logs, width, features):
    """Evaluate off-node KS physical defect on the 2*degree+3 audit quadrature."""
    bt, bd, f, fx, w, k2, k4 = features[:7]
    if len(features) > 7:
        bt, bd, w = features[7]
    return KSModel.defect(c, inlet, width, jnp.exp(logs), bt, bd, f, fx, w, k2, k4)


def _observe_slab(c, inlet, obs, nobs):
    """Compute normalized observation residuals for measurements owned by one slab."""
    ot, ox, data, mask = obs
    prediction = jnp.sum(ox * (inlet[None] + ot @ c), axis=1)
    return mask * (prediction - data) / jnp.sqrt(nobs)


def _observe_slab_tangent(tangent, inlet_tangent, obs, nobs):
    """Differentiate slab observation residuals with respect to trailing parameter axes."""
    ot, ox, _, mask = obs
    states = inlet_tangent[None] + jnp.einsum("nt,tsk->nsk", ot, tangent)
    return mask[:, None] * jnp.einsum("ns,nsk->nk", ox, states) / jnp.sqrt(nobs)


class KSOracle(StateOracle):
    """Causal MOBS KS oracle using backtracked Newton/LU and audited implicit root tangents."""

    def __init__(
        self,
        observations,
        end,
        prior,
        protocol,
        out=None,
        warm=None,
        *,
        start=0.0,
        edges=None,
        initial=None,
    ):
        """Construct spatial/temporal tables, bin scattered observations into slabs, and stage."""
        super().__init__()
        q_cfg = protocol["quadrature"]
        self.accuracy = InnerAccuracy.from_quadrature(q_cfg)
        self.max_steps = int(q_cfg["inner_maxiter"])
        if self.max_steps < 1:
            raise ValueError("inner_maxiter must be a positive integer")
        self.modes = int(protocol["modes"])
        self.degree = int(q_cfg["degree"])
        self.nx = int(protocol.get("spatial_points", 4 * self.modes))
        self.nslabs = (
            round((end - start) * q_cfg["slabs_per_unit_time"])
            if edges is None
            else len(edges) - 1
        )
        self.edges = (
            np.linspace(start, end, self.nslabs + 1) if edges is None else np.asarray(edges, float)
        )
        if (
            not self.nslabs
            or self.edges[0] != start
            or self.edges[-1] != end
            or np.any(np.diff(self.edges) <= 0)
        ):
            raise ValueError("Need increasing edges covering the declared interval")
        self.widths = np.diff(self.edges)
        (bt, bd, w), audit = time_tables(self.degree, q_cfg.get("time_nodes"))
        product_sites = int(q_cfg.get("spatial_points", 4 * self.modes + 1))
        if product_sites <= 3 * self.modes:
            raise ValueError("Quadrature spatial_points must be an alias-safe integer > 3 * modes")
        f, fx, *_ = space_basis(2.0 * np.pi * np.arange(product_sites) / product_sites, self.modes)
        wave = np.r_[0, np.arange(1, self.modes + 1), np.arange(1, self.modes + 1)]
        self.features = tuple(map(jnp.asarray, (bt, bd, f, fx, w, wave**2, wave**4))) + (
            tuple(map(jnp.asarray, audit)),
        )
        x, t, y = (
            np.asarray(observations[k], dtype=np.float64)
            for k in ("observation_x", "observation_t", "observation_data")
        )
        keep = (t >= start - 1e-14) & (t <= end + 1e-14)
        x, t, y = x[keep], np.clip(t[keep], start, end), y[keep]
        self.observation_times = t
        owners = slab_owner(self.edges, t, count=self.nslabs, tol=1e-12)
        capacity = max(
            int(q_cfg.get("observations_per_slab_capacity", 16)),
            int(np.bincount(owners, minlength=self.nslabs).max()),
        )
        size = 2 * self.modes + 1
        ot = np.zeros((self.nslabs, capacity, self.degree + 1))
        ox = np.zeros((self.nslabs, capacity, size))
        data = np.zeros((self.nslabs, capacity))
        mask = np.zeros((self.nslabs, capacity))
        for i in range(self.nslabs):
            pick = np.flatnonzero(owners == i)
            n = len(pick)
            local = np.clip((t[pick] - self.edges[i]) / self.widths[i], 0.0, 1.0)
            ot[i, :n] = time_basis(local, self.degree)[0]
            ox[i, :n] = space_basis(x[pick], self.modes)[0]
            data[i, :n] = y[pick]
            mask[i, :n] = 1.0
        assert mask.sum() == len(y)
        self.owned = np.bincount(owners, minlength=self.nslabs)
        self.obs = tuple(map(jnp.asarray, (ot, ox, data, mask)))
        self.initial = jnp.asarray(initial_state(self.modes) if initial is None else initial)
        self.anchor = jnp.zeros((self.nslabs, self.degree + 1, size))
        if warm is not None:
            self.anchor = self.anchor.at[: min(len(warm), self.nslabs)].set(
                jnp.asarray(warm[: self.nslabs])
            )
        self.trajectory = self.compile_modes(self._trajectory)
        self.stage(end, prior, out)

    def stage(self, end, prior, out=None):
        """Restrict the active causal prefix to [start, end] and update the parameter prior."""
        super().stage(out)
        active = int(np.searchsorted(self.edges, end - 1e-12))
        if not 0 < active <= self.nslabs or abs(self.edges[active] - end) > 1e-12:
            raise ValueError("A stage must end on a slab edge of the full horizon")
        self.active = active
        self.nobs = int(self.owned[:active].sum())
        if self.nobs != int(np.sum(self.observation_times <= end + 1e-14)) or not self.nobs:
            raise ValueError("Stage observations are not exactly those of its active slabs")
        self.set_prior(prior)
        self.work = []

    def set_prior(self, prior):
        """Store log PDE coefficients for the current outer stage."""
        self.initial_logs = np.log(np.asarray(prior, dtype=np.float64))

    def unknowns(self, q):
        """Map optimization offsets q to log PDE coefficients, initial state, and initial tangent."""
        return (
            jnp.asarray(self.initial_logs + q),
            self.initial,
            jnp.zeros((self.initial.size, len(q))),
        )

    def log_directions(self, logs, parameters):
        """Return parameter tangent directions with respect to log PDE coefficients."""
        return jnp.eye(parameters, dtype=logs.dtype)

    def _trajectory(self, logs, start, start_tangent, anchor, active, nobs, sensitivities):
        """Scan active causal KS slabs solving nonlinear collocation roots and implicit tangents."""
        count, parameters = self.obs[2].shape[1], start_tangent.shape[1]

        def slab(carry, sample):
            """Solve one KS slab and optionally propagate implicit root tangents."""
            inlet, _, inlet_tangent = carry
            width, zero, obs = sample
            args = (inlet, logs, width, self.features)
            c, matrix, steps, norm, gradient = newton_root(
                lambda x: _ks_residual(x, *args),
                lambda x: _ks_jacobian(x, *args),
                zero,
                self.max_steps,
            )
            defect = _ks_defect(c, *args)
            valid = (
                (norm <= 1e-11)
                & (gradient <= self.accuracy.gradient)
                & (defect <= self.accuracy.defect)
            )
            audit = jnp.array([valid, gradient, defect, steps, steps + int(sensitivities)])
            rows = _observe_slab(c, inlet, obs, nobs)
            if sensitivities:
                directions = (inlet_tangent, self.log_directions(logs, parameters))
                tangent, error = root_tangents(
                    lambda x, z, p: _ks_residual(x, z, p, width, self.features),
                    c,
                    matrix,
                    (inlet, logs),
                    directions,
                )
                jacobian_rows = _observe_slab_tangent(tangent, inlet_tangent, obs, nobs)
                next_tangent = jnp.where(valid, inlet_tangent + tangent.sum(axis=0), inlet_tangent)
            else:
                error = jnp.float64(0.0)
                jacobian_rows = jnp.zeros((count, parameters))
                next_tangent = inlet_tangent
            end = jnp.where(valid, inlet + c.sum(axis=0), inlet)
            return (end, valid, next_tangent), (c, inlet, audit, valid, rows, jacobian_rows, error)

        _, outputs = causal_scan(
            slab,
            (start, jnp.bool_(True), start_tangent),
            (jnp.asarray(self.widths), anchor, self.obs),
            active=active,
            valid=lambda carry: carry[1],
            skipped=lambda carry, sample: (
                sample[1],
                carry[0],
                jnp.full((5,), jnp.inf),
                jnp.bool_(False),
                jnp.zeros(count),
                jnp.zeros((count, parameters)),
                jnp.float64(jnp.inf),
            ),
        )
        return outputs

    def solve(self, q, sensitivities):
        """Evaluate the KS MOBS trajectory at offsets q and enforce inner accuracy gates."""
        logs, start, start_tangent = self.unknowns(q)
        coefficients, inlets, *host = self.trajectory[sensitivities](
            logs, start, start_tangent, self.anchor, jnp.int32(self.active), jnp.float64(self.nobs)
        )
        audits, valid, rows, jacobian_rows, errors = jax.device_get(host)
        n = self.active
        audits, valid, errors = audits[:n], valid[:n], errors[:n]
        rows, jacobian_rows = rows[:n], jacobian_rows[:n]
        if not np.all(valid):
            index = int(np.flatnonzero(~valid)[0])
            raise UnresolvedTrial(
                f"KS state unresolved: slab={index + 1}, audit={audits[index].tolist()}"
            )
        maximum = float(np.max(errors))
        if not np.isfinite(maximum) or maximum > self.accuracy.sensitivity:
            raise UnresolvedTrial(f"KS state sensitivity unresolved: {maximum}")
        records = [
            dict(
                slab=i + 1,
                status=int(a[0]),
                scaled_gradient=float(a[1]),
                defect=float(a[2]),
                accepted=int(a[3]),
                factorizations=int(a[4]),
            )
            for i, a in enumerate(audits)
        ]
        self.work.append(dict(q=q.tolist(), sensitivities=sensitivities, records=records))
        state = dict(
            logs=logs,
            coefficients=coefficients,
            inlets=inlets,
            records=records,
            value=0.5 * float(np.sum(rows * rows)),
        )
        if sensitivities:
            state.update(
                residual=rows.ravel(),
                jacobian=jacobian_rows.reshape(rows.size, q.size),
                sensitivity_relative=maximum,
            )
        return state

    def details(self, state):
        """Log physical KS PDE coefficients alongside each oracle call."""
        return dict(coefficients=np.exp(state["logs"]).tolist())

    def coefficients(self, q):
        """Return physical KS PDE coefficients corresponding to log offsets q."""
        return np.exp(self.initial_logs + np.asarray(q))

    def accept(self, q):
        """Promote the resolved state to accepted and warm-start slab coefficients from it."""
        super().accept(q)
        self.anchor = self.accepted["coefficients"]

    def _checkpoint_payload(self, q):
        """Build the final checkpoint dictionary from the retained accepted iterate."""
        accepted = self.require_accepted(q, "Final checkpoint requires the retained outer iterate")
        return dict(
            representation="continuous_spectral_slabs",
            inferred_coefficients=self.coefficients(q),
            trial_coefficients=np.asarray(accepted["coefficients"])[: self.active],
            incoming=np.asarray(accepted["inlets"])[: self.active],
            edges=self.edges[: self.active + 1],
            modes=self.modes,
            degree=self.degree,
            precision="float64",
            nx=self.nx,
            initial_time=self.edges[0],
            final_time=self.edges[self.active],
        )

    def save(self, path, q):
        """Write the accepted MOBS KS trajectory checkpoint to a compressed .npz archive."""
        np.savez_compressed(path, **self._checkpoint_payload(q))


class KSInitialOracle(KSOracle):
    """MOBS KS oracle inferring unknown low-mode initial amplitudes at fixed PDE coefficients."""

    def __init__(self, observations, end, prior, protocol, out=None, **options):
        """Configure the unknown initial-mode index set and fixed PDE coefficients."""
        modes, count = int(protocol["modes"]), int(protocol["initial_state"]["modes"])
        if not 0 < count <= modes:
            raise ValueError("initial_state.modes must lie between 1 and the retained modes")
        self.select = np.r_[0, 1 : count + 1, modes + 1 : modes + count + 1]
        self.fixed_logs = np.log(np.asarray(protocol["coefficients"], dtype=np.float64))
        super().__init__(
            observations,
            end,
            prior,
            protocol,
            out,
            initial=np.zeros(2 * modes + 1),
            **options,
        )

    def set_prior(self, prior):
        """Store the stage prior vector of unknown initial Fourier amplitudes."""
        self.prior = np.asarray(prior, dtype=np.float64)
        if self.prior.shape != self.select.shape:
            raise ValueError("One prior amplitude per unknown initial mode is required")

    def initial_state(self, q):
        """Embed the 17 unknown amplitudes into the full real Fourier initial-state vector."""
        return jnp.zeros(self.initial.size).at[self.select].set(jnp.asarray(self.prior + q))

    def unknowns(self, q):
        """Return fixed log PDE coefficients, candidate initial state, and unit initial tangents."""
        tangent = jnp.zeros((self.initial.size, len(q))).at[self.select, jnp.arange(len(q))].set(1.0)
        return jnp.asarray(self.fixed_logs), self.initial_state(q), tangent

    def log_directions(self, logs, parameters):
        """Return zero PDE-coefficient tangent directions since PDE coefficients are fixed."""
        return jnp.zeros((logs.size, parameters), dtype=logs.dtype)

    def details(self, state):
        """Log candidate initial amplitudes alongside each oracle call."""
        return dict(initial_amplitudes=(self.prior + state["q"]).tolist())

    def coefficients(self, q):
        """Return the fixed physical KS PDE coefficients."""
        return np.exp(self.fixed_logs)

    def _checkpoint_payload(self, q):
        """Extend the checkpoint payload with inferred initial amplitudes and mode indices."""
        payload = super()._checkpoint_payload(q)
        payload.update(
            inferred_initial_amplitudes=self.prior + np.asarray(q),
            initial_mode_index=self.select,
            unknown="initial_state",
        )
        return payload


class NumericalKSOracle(StateOracle):
    """ETDRK4 KS oracle using forward-mode discrete tangents and two compiled executables only."""

    def __init__(self, observations, end, prior, protocol, out=None):
        """Build the ETDRK4 stepper, validate observation node alignment, and compile forward/tangent JITs."""
        super().__init__()
        self._build_model(observations, end, protocol)
        self._compile()
        self.stage(end, prior, out)

    def _build_model(self, observations, end, protocol):
        """Validate scattered observations and construct the aligned uniform-step ETDRK4 operator."""
        x, t, y = (
            np.asarray(observations[k], dtype=np.float64).reshape(-1)
            for k in ("observation_x", "observation_t", "observation_data")
        )
        if x.shape != t.shape or x.shape != y.shape or not len(x):
            raise ValueError("Observation arrays must have equal nonzero lengths")
        if not all(np.isfinite(v).all() for v in (x, t, y)) or np.any(t < 0):
            raise ValueError("Observations must be finite with nonnegative times")
        if not np.isfinite(end) or not 0 < end <= 1:
            raise ValueError("Need a horizon end time in (0, 1]")
        time_nodes = round(end * protocol["numerical"]["step_rate"]) + 1
        if time_nodes < 2:
            raise ValueError("Need at least two numerical time nodes")
        keep = (t >= -1e-14) & (t <= end + 1e-14)
        if keep.sum() < 3:
            raise ValueError("Need at least three supplied observations")
        self.observation_x = x[keep]
        self.observation_t = np.clip(t[keep], 0.0, end)
        self.data = jnp.asarray(y[keep])
        dt = float(end) / (time_nodes - 1)
        self.node_times = np.linspace(0.0, float(end), time_nodes)
        modes = int(protocol["modes"])
        grid = int(protocol["spatial_points"])
        self.operator = SpectralETDRK4(np.full(time_nodes - 1, dt, dtype=np.float64), modes, grid)
        self.base_initial = jnp.asarray(initial_state(modes))
        right = np.searchsorted(self.node_times, self.observation_t).clip(0, time_nodes - 1)
        left = np.maximum(right - 1, 0)
        picks = np.where(
            self.observation_t - self.node_times[left]
            <= self.node_times[right] - self.observation_t,
            left,
            right,
        )
        if not np.allclose(self.observation_t, self.node_times[picks], rtol=0, atol=1e-14):
            raise ValueError("Observation times must coincide with numerical nodes")
        self.observation_nodes = jnp.asarray(picks)
        self.space = jnp.asarray(fourier_values(self.observation_x, modes))

    def _compile(self):
        """Compile only the primal-with-trajectory and forward-mode Jacobian executables."""
        nodes, space = self.observation_nodes, self.space

        def residual(unknowns, active, mask):
            """Run ETDRK4 and return normalized observation residuals alongside the full state trajectory."""
            states = self.operator._march(*self.start(unknowns), active)
            rows = mask * (jnp.sum(states[nodes] * space, axis=1) - self.data)
            rows = rows / jnp.sqrt(jnp.sum(mask))
            return rows, (rows, states)

        self.forward_fn = jax.jit(lambda *args: residual(*args)[1])
        self.linearization = jax.jit(jax.jacfwd(residual, has_aux=True))

    def start(self, unknowns):
        """Return initial Fourier state and log PDE coefficients for the ETDRK4 march."""
        return self.base_initial, unknowns

    def set_prior(self, prior):
        """Validate and store log PDE coefficients for the current outer stage."""
        values = np.asarray(prior, dtype=np.float64)
        if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Initial KS coefficients must be finite and positive")
        self.initial_logs = np.log(values)

    def variables(self, q):
        """Map optimization offsets q to log PDE coefficients."""
        return self.initial_logs + q

    def coefficients(self, q):
        """Return physical KS PDE coefficients corresponding to offsets q."""
        return np.exp(self.initial_logs + np.asarray(q))

    def stage(self, end, prior, out=None):
        """Restrict the ETDRK4 integration prefix to end and update the stage prior."""
        super().stage(out)
        active = int(np.searchsorted(self.node_times, end - 1e-12))
        if not 0 < active < len(self.node_times) or abs(self.node_times[active] - end) > 1e-12:
            raise ValueError("A stage must end on a time node of the full horizon")
        self.active = active
        self.mask = jnp.asarray(self.observation_t <= end + 1e-14, dtype=jnp.float64)
        self.set_prior(prior)

    def arguments(self, q):
        """Assemble device arguments for the compiled ETDRK4 primal and tangent functions."""
        return jnp.asarray(self.variables(q)), jnp.int32(self.active), self.mask

    def solve(self, q, sensitivities):
        """Evaluate the ETDRK4 trajectory and optional discrete Jacobian, retaining states for export."""
        if not sensitivities:
            rows, states = self.forward_fn(*self.arguments(q))
            rows_np = np.asarray(jax.device_get(rows))
            return dict(value=0.5 * float(rows_np @ rows_np), states=states)
        jacobian, (rows, states) = self.linearization(*self.arguments(q))
        jacobian_np, rows_np = jax.device_get((jacobian, rows))
        return dict(
            value=0.5 * float(rows_np @ rows_np),
            residual=rows_np,
            jacobian=jacobian_np,
            states=states,
        )

    def _checkpoint_payload(self, q):
        """Build the final ETDRK4 checkpoint directly from the retained accepted trajectory."""
        accepted = self.require_accepted(q, "Final checkpoint requires the retained outer iterate")
        node_states = np.asarray(accepted["states"])[: self.active + 1]
        return dict(
            representation="time_nodes",
            node_times=self.node_times[: self.active + 1],
            node_coefficients=node_states,
            steps=self.operator.steps[: self.active],
            modes=self.operator.modes,
            nx=self.operator.nx,
            initial_time=self.node_times[0],
            final_time=self.node_times[self.active],
            x_min=0.0,
            period=2.0 * np.pi,
            inferred_coefficients=np.asarray(self.coefficients(q)),
            time_integrator="etdrk4",
        )

    def save(self, path, q):
        """Write the accepted ETDRK4 KS trajectory checkpoint to a compressed .npz archive."""
        np.savez_compressed(path, **self._checkpoint_payload(q))


class NumericalKSInitialOracle(NumericalKSOracle):
    """ETDRK4 KS oracle inferring unknown low-mode initial amplitudes without duplicate staging."""

    def __init__(self, observations, end, prior, protocol, out=None):
        """Initialize mode indices and fixed coefficients before building and staging once."""
        StateOracle.__init__(self)
        modes, count = int(protocol["modes"]), int(protocol["initial_state"]["modes"])
        self.select = np.r_[0, 1 : count + 1, modes + 1 : modes + count + 1]
        self.fixed_logs = jnp.log(jnp.asarray(protocol["coefficients"], dtype=jnp.float64))
        self.size = 2 * modes + 1
        self._build_model(observations, end, protocol)
        self._compile()
        self.stage(end, prior, out)

    def start(self, unknowns):
        """Embed the 17 unknown initial amplitudes into the full Fourier initial state."""
        return jnp.zeros(self.size).at[self.select].set(unknowns), self.fixed_logs

    def set_prior(self, prior):
        """Validate and store the stage prior vector of unknown initial amplitudes."""
        values = np.asarray(prior, dtype=np.float64)
        if values.shape != self.select.shape:
            raise ValueError("One prior amplitude per unknown initial mode is required")
        self.prior = values

    def variables(self, q):
        """Map optimization offsets q to candidate initial Fourier amplitudes."""
        return self.prior + q

    def coefficients(self, q):
        """Return the fixed physical KS PDE coefficients."""
        return np.exp(np.asarray(self.fixed_logs))

    def details(self, state):
        """Log candidate initial amplitudes alongside each oracle call."""
        return dict(initial_amplitudes=(self.prior + state["q"]).tolist())

    def _checkpoint_payload(self, q):
        """Extend the ETDRK4 checkpoint payload with inferred initial amplitudes and mode indices."""
        payload = super()._checkpoint_payload(q)
        payload.update(
            inferred_initial_amplitudes=self.prior + np.asarray(q),
            initial_mode_index=self.select,
            unknown="initial_state",
        )
        return payload


def run_ks_forward(out, protocol, method, started, *, slab_limit=None):
    """Execute the fixed-parameter Kuramoto-Sivashinsky forward benchmark for MOBS or ETDRK4."""
    require_backend("gpu")
    write_json(out / "execution.json", execution_record())
    write_json(out / "protocol.json", protocol)
    if method == "numerical":
        modes = int(protocol["modes"])
        start, end = protocol["time_window"]
        nodes = int(protocol["numerical"]["time_nodes"])
        times = np.linspace(start, end, nodes)
        dt = float(end - start) / (nodes - 1)
        operator = SpectralETDRK4(
            np.full(nodes - 1, dt, dtype=np.float64), modes, int(protocol["spatial_points"])
        )
        theta = np.asarray(protocol["control"]["coefficients"], dtype=np.float64)
        states = np.asarray(operator.march(jnp.asarray(initial_state(modes)), jnp.log(theta)))
        np.savez_compressed(
            out / "checkpoint.npz",
            node_times=times,
            node_coefficients=states,
            modes=modes,
            nx=int(protocol["spatial_points"]),
            inferred_coefficients=theta,
        )
        summary = dict(
            status="completed",
            problem="ks",
            mode="forward",
            method="numerical",
            inferred_coefficients=theta.tolist(),
            time_window=protocol["time_window"],
            training_process_seconds=time.perf_counter() - started,
            reference_used_in_fit=False,
        )
        finish(out, summary, dict(status="completed"))
        return summary

    setup_started = time.perf_counter()
    model = KSModel(protocol)
    limit = len(model.widths) if slab_limit is None else int(slab_limit)
    if not 1 <= limit <= len(model.widths):
        raise ValueError("slab_limit must lie within the configured partition")
    jax.block_until_ready(model.zero)
    setup_seconds = time.perf_counter() - setup_started
    widths_j = jnp.asarray(model.widths)

    @jax.jit
    def march(active):
        """Scan active forward KS slabs with backtracked Newton/LU."""

        def slab(carry, width):
            """Solve one forward KS slab and audit its off-node physical defect."""
            inlet, _ = carry
            c, _, _, norm, gradient = newton_root(
                lambda x: KSModel.residual(x, inlet, width, model.theta, *model.fixed),
                lambda x: KSModel.jacobian(x, inlet, width, model.theta, *model.fixed),
                model.zero,
                model.max_steps,
            )
            bt, bd, f, fx, _, k2, k4 = model.fixed
            abt, abd, aw = model.audit
            defect = KSModel.defect(c, inlet, width, model.theta, abt, abd, f, fx, aw, k2, k4)
            ok = (
                (norm <= 1e-11)
                & (gradient <= model.accuracy.gradient)
                & (defect <= model.accuracy.defect)
            )
            return (jnp.where(ok, KSModel.transfer(c, inlet), inlet), ok), (
                c,
                inlet,
                gradient,
                defect,
                ok,
            )

        _, outputs = causal_scan(
            slab,
            (model.initial, jnp.bool_(True)),
            widths_j,
            valid=lambda carry: carry[1],
            skipped=lambda carry, _: (
                model.zero,
                carry[0],
                jnp.float64(jnp.inf),
                jnp.float64(jnp.inf),
                jnp.bool_(False),
            ),
            active=active,
        )
        return outputs

    began = time.perf_counter()
    coeffs, inlets, gradients, defects, valids = jax.device_get(march(jnp.int32(limit)))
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
    write_json(out / "records.json", records)
    prefix_ok = len(records) == limit and all(r["valid"] for r in records)
    full = prefix_ok and limit == len(model.widths)
    np.savez_compressed(out / "checkpoint.npz", **model.checkpoint(coeffs[:stop], inlets[:stop]))
    summary = dict(
        status="completed" if full else "prefix_completed" if prefix_ok else "unresolved",
        problem="ks",
        mode="forward",
        method="mobs",
        complete_domain=full,
        requested_slabs=len(model.widths),
        attempted_slabs=len(records),
        completed_slabs=sum(r["valid"] for r in records),
        attempted_end_time=float(model.edges[len(records)]),
        parameter=model.description["parameter"],
        time_window=[float(model.edges[0]), float(model.edges[len(records)])],
        setup_seconds=setup_seconds,
        solve_seconds_including_jit=solve_seconds,
        training_process_seconds=time.perf_counter() - started,
        max_scaled_gradient=max(r["scaled_gradient_inf"] for r in records),
        max_physical_defect=max(r["physical_defect"] for r in records),
        reference_used_in_fit=False,
    )
    finish(out, summary)
    return summary


def run_ks_inverse(out, protocol, case_name, method, started):
    """Execute staged Kuramoto-Sivashinsky PDE-parameter or 17-mode IC inversion."""
    require_backend("gpu")
    write_json(out / "execution.json", execution_record())
    proto = dict(protocol)
    noisy = bool(proto.get("noisy"))
    proto["outer"] = configure_outer(proto.get("outer"), noisy=noisy)
    obs, _, _ = load_npz(
        proto["sensor_data"],
        proto["sensor_sha256"],
        ("observation_x", "observation_t", "observation_data"),
    )
    ends = proto["prefix_ends"]
    inlet = "initial_state" in proto
    if inlet:
        init_cfg = proto["initial_state"]
        prior = np.asarray(
            init_cfg.get("prior_amplitudes", np.zeros(2 * init_cfg["modes"] + 1)), dtype=np.float64
        )
        physical = lambda p, offset: p + offset
        coordinate = "initial_amplitudes"
    else:
        prior = np.asarray(proto["initial_coefficients"], dtype=np.float64)
        physical = lambda p, offset: np.exp(np.log(p) + offset)
        coordinate = "coefficients"
    inferred = f"inferred_{coordinate}"
    optimized = method == "mobs"
    write_json(out / "protocol.json", proto)
    if optimized:
        oracle = (KSInitialOracle if inlet else KSOracle)(obs, ends[-1], prior, proto)
    else:
        oracle = (NumericalKSInitialOracle if inlet else NumericalKSOracle)(
            obs, ends[-1], prior, proto
        )
    stages, history = [], []
    targets = gradient_targets(proto, len(ends), noisy=noisy)
    for index, end in enumerate(ends):
        stage_dir = out / ("full_domain" if index == len(ends) - 1 else f"prefix_{index + 1}")
        stage_dir.mkdir()
        oracle.stage(end, prior, stage_dir)
        began = time.perf_counter()
        fit, offsets = fit_stage(
            oracle,
            proto["outer"],
            targets[index],
            np.zeros_like(prior),
            history,
            out,
            stage_dir / "outer_trials.jsonl",
            lambda q, value, gradient, iteration, end=end, prior=prior: dict(
                prefix=end,
                iteration=iteration,
                **{coordinate: physical(prior, q).tolist()},
                data_loss=float(value),
                gradient=np.asarray(gradient).tolist(),
                elapsed_seconds=time.perf_counter() - started,
            ),
            accept=True,
            echo=True,
        )
        if index == len(ends) - 1:
            oracle.save(out / "checkpoint.npz", offsets)
        prior = physical(prior, offsets)
        if optimized:
            write_json(stage_dir / "forward_work.json", oracle.work)
        stages.append(
            dict(
                fit,
                window=[0.0, end],
                **{inferred: prior.tolist()},
                fit_seconds=time.perf_counter() - began,
                outer_settings=proto["outer"],
            )
        )
        write_json(out / "stages.json", stages)
    times = obs["observation_t"]
    values = int(np.sum((times >= -1e-14) & (times <= ends[-1] + 1e-14)))
    uncertainty = noisy_uncertainty(
        stages[-1],
        values,
        noisy,
        key="amplitude_standard_errors" if inlet else "relative_standard_errors",
        include_count=True,
    )
    status = fit_status(stages[-1])
    summary = dict(
        **status,
        problem="ks",
        mode="initial_state" if inlet else "inverse",
        case=case_name,
        method=method,
        **{inferred: prior.tolist()},
        time_window=[0.0, ends[-1]],
        stages=stages,
        iterations=sum(s["iterations"] for s in stages),
        data_loss=stages[-1]["data_loss"],
        gradient_inf=stages[-1]["gradient_inf"],
        success=stages[-1]["success"],
        stop_reason=stages[-1]["stop_reason"],
        training_process_seconds=time.perf_counter() - started,
        reference_used_in_fit=False,
        **uncertainty,
    )
    if inlet:
        summary.update(
            initial_mode_index=oracle.select.tolist(),
            inferred_coefficients=proto["coefficients"],
        )
    finish(out, summary, status)
    return summary
