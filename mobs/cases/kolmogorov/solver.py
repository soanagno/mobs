"""Kolmogorov matrix-free MOBS block, full-horizon MOBS/ETDRK4 oracles, and runner."""

import shutil
import time
import numpy as np
import mobs  # noqa: F401
from mobs.core.basis import gauss_time_basis, slab_state
from mobs.core.linear import causal_scan
from mobs.core.matrixfree import (
    STATUS_CONVERGED,
    MatrixFreeGaussNewton,
    MatrixFreeSettings,
    residual_columns,
)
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
    jsonl,
    load_npz,
    require_backend,
    write_json,
)
from mobs.cases.kolmogorov.model import (
    RECORD_COLUMNS,
    FullNumerical,
    FullProblem,
    full_partition,
    stage_counts,
)
import jax
import jax.numpy as jnp

SOLVER_DEFAULTS = dict(
    linear_tolerance=1e-05,
    linear_maxiter=128,
    scaling_probes=32,
    trajectory_device_cache_mib=512,
    krylov_precision="float64",
    sensitivity_linear_margin=100.0,
    warm_sensitivities=False,
)


def effective_settings(quadrature):
    """Merge protocol quadrature settings with matrix-free Kolmogorov solver defaults."""
    return {**SOLVER_DEFAULTS, **quadrature}


class MatrixFreeBlock:
    """Single Kolmogorov space-time slab: residual, off-node defect audit, and 1st-order sensitivities."""

    def __init__(self, problem, settings):
        """Initialize temporal Gauss quadrature tables, optional float32 operator, and GN solver."""
        self.problem = problem
        self.op = problem.operator
        self.settings = effective_settings(settings)
        self.accuracy = InnerAccuracy.from_quadrature(self.settings)
        self.terms = int(self.settings["degree"]) + 1
        audit_nodes = 2 * int(self.settings["degree"]) + 3
        nodes = int(self.settings.get("time_nodes") or audit_nodes)
        if not self.terms <= nodes <= audit_nodes:
            raise ValueError("time_nodes must lie between degree+1 and 2*degree+3")
        self.bt, self.bd, self.weights = self.quadrature(nodes)
        self.audit = None if nodes == audit_nodes else self.quadrature(audit_nodes)
        precision = self.settings["krylov_precision"]
        if precision not in ("float64", "float32"):
            raise ValueError("krylov_precision must be float64 or float32")
        self.low = None
        if precision == "float32":
            tables = tuple(v.astype(jnp.float32) for v in (self.bt, self.bd, self.weights))
            self.low = (self.op.single(), tables)
        self.cfg = MatrixFreeSettings(
            max_steps=int(self.settings["inner_maxiter"]),
            gradient_tolerance=self.accuracy.gradient,
            linear_maxiter=int(self.settings["linear_maxiter"]),
            linear_tolerance=float(self.settings["linear_tolerance"]),
            scaling_probes=int(self.settings["scaling_probes"]),
        )
        self.optimizer = MatrixFreeGaussNewton(
            self.residual,
            self.cfg,
            quality=self.defect,
            quality_tolerance=self.accuracy.defect,
            krylov_residual=None if self.low is None else self.krylov_residual,
        )
        self.finish = jax.jit(self._finish)

    def quadrature(self, nodes):
        """Build JAX Gauss-Legendre temporal basis, derivative, and weight arrays for this slab degree."""
        return tuple(map(jnp.asarray, gauss_time_basis(self.terms - 1, nodes)))

    def rows(self, op, tables, coefficients, incoming, q, width):
        """Evaluate quadrature-weighted projected Fourier-Galerkin vorticity residuals on a slab."""
        values, derivatives, weights = tables
        coefficients = coefficients.reshape(self.terms, op.dim)
        state, derivative = slab_state(coefficients, incoming, width, values, derivatives)
        parameters = self.problem.parameters(q).astype(coefficients.dtype)
        return jnp.sqrt(weights)[:, None] * (derivative - op.rhs(state, parameters)) / op.nx

    def residual(self, coefficients, incoming, q, width):
        """Evaluate the float64 slab residual at fitting quadrature nodes."""
        return self.rows(self.op, (self.bt, self.bd, self.weights), coefficients, incoming, q, width)

    def krylov_residual(self, coefficients, incoming, q, width):
        """Evaluate the float32 slab residual used exclusively inside Krylov normal products."""
        return self.rows(*self.low, coefficients, incoming, q, width)

    def loss(self, *args):
        """Evaluate the scalar least-squares slab residual objective 0.5 ||r||^2."""
        r = self.residual(*args)
        return 0.5 * jnp.vdot(r, r)

    def defect(self, c, incoming, q, width):
        """Evaluate the width-normalized PDE defect on the 2*degree+3 Gauss audit quadrature."""
        rows = (
            self.residual(c, incoming, q, width)
            if self.audit is None
            else self.rows(self.op, self.audit, c, incoming, q, width)
        )
        return (
            width
            * jnp.linalg.norm(rows)
            / jnp.maximum(1.0, jnp.linalg.norm(incoming) / self.op.nx)
        )

    def unknowns(self, coefficients):
        """Reshape slab coefficients into one 2*terms block per complex Fourier mode."""
        return coefficients.reshape(2 * self.terms, self.op.count)

    def observe_terminal(self, state, target, nobs):
        """Compute normalized velocity observation residuals at an interval-end state."""
        error = self.problem.velocities(state) - target
        return (error / jnp.sqrt(nobs)).ravel()

    def observe_tangent_terminal(self, state_tangent, nobs):
        """Project interval-end state tangents onto normalized point-velocity observation sensitivities."""
        velocity = jnp.einsum("kr,sck->scr", state_tangent, self.problem.features)
        return (velocity / jnp.sqrt(nobs)).reshape(-1, state_tangent.shape[1])

    def _finish(self, st, incoming, q, width):
        """Extract solved slab coefficients, terminal state, audit record, and validity flag."""
        c = st["x"].reshape(self.terms, self.op.dim)
        denom = jnp.maximum(1.0, jnp.linalg.norm(incoming) / self.op.nx)

        def recompute_defect(_):
            """Compute the off-node audit defect when the optimizer exited before auditing."""
            rms = (
                jnp.sqrt(2.0 * st["f"])
                if self.audit is None
                else jnp.linalg.norm(self.rows(self.op, self.audit, st["x"], incoming, q, width))
            )
            return width * rms / denom

        defect = jax.lax.cond(
            jnp.isfinite(st["quality"]),
            lambda _: st["quality"],
            recompute_defect,
            None,
        )
        rms = defect * denom / width
        record = jnp.stack(
            (
                st["trials"],
                st["evaluations"],
                st["status"],
                st["linear_iterations"],
                st["f"],
                st["gradient"],
                rms,
                defect,
            )
        ).astype(jnp.float64)
        valid = (
            (st["status"] == STATUS_CONVERGED)
            & jnp.all(jnp.isfinite(record))
            & (defect <= self.accuracy.defect)
        )
        return c, incoming + c.sum(axis=0), record, valid

    def solve_block(self, initial, incoming, q, width, *, mapping=None):
        """Solve one slab from an initial guess using fresh or cached block-Cholesky scaling."""
        args = (incoming, q, width)
        x0 = self.unknowns(initial)
        st = (
            self.optimizer.start(x0, args)
            if mapping is None
            else self.optimizer.start_cached(x0, args, mapping)
        )
        st = self.optimizer.advance(st, jnp.int32(self.cfg.max_steps), args)
        c, terminal, record, valid = self.finish(st, incoming, q, width)
        return st, terminal, c, record, valid

    def sensitivity(self, c, mapping, incoming, q, width, incoming_tangent, initial=None):
        """Solve first-order collocation sensitivity columns J dc_k = -(r_z dz_k + r_q e_k)."""
        if self.bt.shape[0] != self.terms:
            raise ValueError(
                "First-order residual sensitivities require square collocation (time_nodes == degree + 1)"
            )
        _, push_all = jax.linearize(
            lambda x, z, p: self.residual(x, z, p, width), c, incoming, q
        )
        zero_c = jnp.zeros_like(c)
        zero_z = jnp.zeros_like(incoming)
        zero_q = jnp.zeros_like(q)
        forcing = jax.lax.map(
            lambda col: push_all(zero_c, col[0], col[1]),
            (incoming_tangent.T, jnp.eye(q.size, dtype=c.dtype)),
        )
        solution, errors, work = residual_columns(
            self.residual,
            c,
            (incoming, q, width),
            -forcing,
            mapping,
            tolerance=self.accuracy.sensitivity,
            linear_margin=float(self.settings["sensitivity_linear_margin"]),
            krylov_residual=None if self.low is None else self.krylov_residual,
            initial=initial,
            jvp=lambda v: push_all(v, zero_z, zero_q),
        )
        return solution, jnp.max(errors), jnp.sum(work["gn_iterations"])


class TrajectoryStorage:
    """Bound GPU warm-start cache size by spilling excess slab coefficients to host memory."""

    def __init__(self, max_bytes):
        """Initialize device capacity budget and residency counters."""
        self.max_bytes = int(max_bytes)
        self.device_bytes = 0
        self.host_bytes = 0

    def keep(self, array):
        """Retain array on device while within budget, otherwise copy to NumPy host memory."""
        if self.device_bytes + array.nbytes <= self.max_bytes:
            self.device_bytes += array.nbytes
            return array
        self.host_bytes += array.nbytes
        return np.asarray(array)


def _stage_count(problem, count):
    """Validate and resolve the active observation-frame count for a Kolmogorov stage."""
    total = len(problem.times)
    count = total if count is None else int(count)
    if not 1 <= count <= total:
        raise ValueError("A stage holds between one and all observation times")
    return count


def _save_kolmogorov_checkpoint(path, problem, snapshots, count, q, edges, **extra):
    """Vectorize compact-spectrum extraction and save a uniform Kolmogorov checkpoint.npz."""
    op = problem.operator
    spectra = np.asarray(op.compact_spectrum(jnp.asarray(snapshots)))
    np.savez_compressed(
        path,
        snapshot_spectra=spectra,
        snapshot_times=problem.snapshot_times[: count + 1],
        mean_velocity=np.asarray(op.mean_velocity),
        offset=op.offset,
        modes=op.modes,
        work_grid=op.nx,
        inferred_coefficients=np.asarray(problem.parameters(jnp.asarray(q))),
        edges=edges,
        snapshot_resets=False,
        **extra,
    )


class NumericalFullOracle(StateOracle):
    """Full-horizon ETDRK4 oracle with exact forward-mode discrete parameter sensitivities."""

    def __init__(self, problem, protocol, event=None):
        """Build the ETDRK4 trajectory model and compile primal and forward-mode Jacobian executables."""
        super().__init__(event=event)
        self.problem = problem
        self.protocol = protocol
        numerical_protocol = dict(
            protocol,
            blocks_per_observation_interval=protocol["numerical"].get(
                "checkpoint_blocks_per_observation_interval",
                protocol["blocks_per_observation_interval"],
            ),
        )
        edges, widths = full_partition(problem, numerical_protocol)
        self.model = model = FullNumerical(
            problem, edges, protocol["numerical"]["steps_per_block"], widths=widths
        )
        self.rows = jax.jit(lambda *args: model._residual(*args)[1])
        self.linearization = jax.jit(jax.jacfwd(model._residual, has_aux=True))
        self.stage()

    def stage(self, count=None, out=None):
        """Restrict the active ETDRK4 prefix to the first count observation intervals."""
        super().stage(out)
        self.count = _stage_count(self.problem, count)
        self.active = int(self.model.owners[self.count - 1]) + 1
        self.end_time = float(self.problem.times[self.count - 1])
        self.mask = jnp.asarray(np.arange(len(self.problem.times)) < self.count, jnp.float64)

    def solve(self, q, sensitivities):
        """Run the ETDRK4 trajectory and optional forward-mode Jacobian at parameter offsets q."""
        arguments = (jnp.asarray(q), jnp.int32(self.active), self.mask)
        state = {}
        if sensitivities:
            jacobian, (rows, observed) = self.linearization(*arguments)
            rows_np = np.asarray(rows)
            keep = np.repeat(np.asarray(self.mask) > 0, rows_np.size // len(self.mask))
            state.update(jacobian=np.asarray(jacobian)[keep])
        else:
            rows, observed = self.rows(*arguments)
            rows_np = np.asarray(rows)
            keep = np.repeat(np.asarray(self.mask) > 0, rows_np.size // len(self.mask))
        rows_np = rows_np[keep]
        state.update(residual=rows_np, value=0.5 * float(rows_np @ rows_np))
        observed = observed[: self.count]
        if not np.isfinite(state["value"]) or not bool(jnp.all(jnp.isfinite(observed))):
            raise UnresolvedTrial("Nonfinite full-horizon numerical trajectory")
        state["snapshots"] = jnp.concatenate([self.problem.incoming[None], observed])
        return state

    def save(self, path, q):
        """Save the retained accepted ETDRK4 snapshot trajectory to checkpoint.npz."""
        accepted = self.require_accepted(q, "Export requires the final accepted numerical state")
        _save_kolmogorov_checkpoint(
            path,
            self.problem,
            accepted["snapshots"],
            self.count,
            q,
            self.model.edges[: self.active + 1],
            representation="full_horizon_etdrk4",
            steps_per_block=self.model.steps_per_slab,
        )
        return None


class OptimizedFullOracle(StateOracle):
    """Full-horizon matrix-free MOBS oracle with cross-slab scaling reuse and warm-started sensitivities."""

    def __init__(self, problem, protocol, event=None, *, fixed_coefficients=None):
        """Compile the single-interval causal slab scan and pre-allocate scaling and warm-start slots."""
        super().__init__(event=event)
        self.problem = problem
        self.protocol = protocol
        self.settings = settings = effective_settings(protocol["quadrature"])
        self.block = block = MatrixFreeBlock(problem, settings)
        self.per_interval = int(protocol["blocks_per_observation_interval"])
        self.edges, self.widths = full_partition(problem, protocol)
        owners = np.searchsorted(self.edges, problem.times, side="left") - 1
        ends = (np.arange(len(problem.times)) + 1) * self.per_interval - 1
        if not np.array_equal(owners, ends):
            raise ValueError("Every observation time must end its own interval of slabs")
        if not np.allclose(self.edges[ends + 1], problem.times, atol=1e-13, rtol=0):
            raise ValueError("Observation times must coincide with interval boundaries")
        self.retain_training_fields = fixed_coefficients is None
        d, nparams = block.terms, int(problem.prior.size)
        zero = jnp.zeros((d, problem.operator.dim))
        self.zero = jnp.zeros((self.per_interval,) + zero.shape)
        self.warm_sensitivities = bool(settings.get("warm_sensitivities", False))
        self.zero_tangent = jnp.zeros((self.per_interval, nparams) + zero.shape, jnp.float32)
        keys = [float(format(w, ".12g")) for w in self.widths]
        unique, width_owners = np.unique(keys, return_inverse=True)
        self.n_widths = len(unique)
        mapping_template = block.optimizer.empty_mapping(block.unknowns(zero))
        self.empty_mappings = jnp.zeros(
            (self.n_widths,) + mapping_template.shape, mapping_template.dtype
        )
        w_split = self.widths.reshape(len(problem.times), self.per_interval)
        o_split = np.asarray(width_owners, dtype=np.int32).reshape(
            len(problem.times), self.per_interval
        )
        targets = np.asarray(problem.target)
        self.samples = [
            jax.device_put((w, o, t)) for w, o, t in zip(w_split, o_split, targets)
        ]
        self.anchors = []
        self.tangent_anchors = []
        self.last_evaluation = None
        self.storage_bytes = int(settings.get("trajectory_device_cache_mib", 0) * 2**20)
        self.trajectory = self.compile_modes(self._interval)
        self.stage()

    def stage(self, count=None, out=None):
        """Restrict the active MOBS prefix to the first count observation intervals."""
        super().stage(out)
        self.count = _stage_count(self.problem, count)
        self.active = self.count * self.per_interval
        self.nobs = self.count * len(self.problem.points) * 2
        self.end_time = float(self.problem.times[self.count - 1])

    def _interval(self, q, carry, sample, anchor, tangent_anchor, nobs, sensitivities):
        """Scan all slabs within one observation interval, reusing scaling D across slabs until stale."""
        block, opt = self.block, self.block.optimizer
        widths, owners, target = sample

        def slab(carry, item):
            """Solve one Kolmogorov slab with cross-slab D caching and optional 1st-order sensitivities."""
            inlet, bank, occupied, ref_work, stale, alive, inlet_tangent = carry
            width, owner, zero, warm_t = item
            args = (inlet, q, width)
            x0 = block.unknowns(zero)

            def start_fresh(_):
                """Recompute block-Cholesky scaling D and store it in the width bank."""
                s = opt.start(x0, args)
                return (
                    s,
                    bank.at[owner].set(s["mapping"]),
                    occupied.at[owner].set(True),
                    ref_work.at[owner].set(-1.0),
                    stale.at[owner].set(False),
                )

            def start_reused(_):
                """Reuse the cached block-Cholesky scaling D for this slab width."""
                return opt.start_cached(x0, args, bank[owner]), bank, occupied, ref_work, stale

            st, bank, occupied, ref_work, stale = jax.lax.cond(
                occupied[owner] & ~stale[owner], start_reused, start_fresh, None
            )
            st = opt.advance(st, jnp.int32(opt.settings.max_steps), args)
            work = st["linear_iterations"] / jnp.maximum(1, st["trials"])
            fresh_ref = (ref_work[owner] < 0.0) & (st["linear_iterations"] > 0)
            ref_work = jnp.where(fresh_ref, ref_work.at[owner].set(work), ref_work)
            is_stale = (ref_work[owner] > 0.0) & (work > 2.0 * ref_work[owner])
            stale = stale.at[owner].set(is_stale)
            c, terminal, record, valid = block.finish(st, inlet, q, width)
            valid = alive & valid
            if sensitivities:
                initial_t = warm_t if self.warm_sensitivities else None
                tangent, error, sens_its = block.sensitivity(
                    c, st["mapping"], inlet, q, width, inlet_tangent, initial=initial_t
                )
                next_tangent = jnp.where(valid, inlet_tangent + tangent.sum(axis=1).T, inlet_tangent)
                saved_tangent = tangent.astype(jnp.float32) if self.warm_sensitivities else warm_t
                sens_counts = jnp.asarray([sens_its], jnp.float64)
            else:
                error = jnp.float64(0.0)
                next_tangent = inlet_tangent
                saved_tangent = warm_t
                sens_counts = jnp.zeros(1, jnp.float64)
            record = jnp.concatenate([record, sens_counts])
            end = jnp.where(valid, terminal, inlet)
            return (end, bank, occupied, ref_work, stale, valid, next_tangent), (
                c,
                saved_tangent,
                record,
                valid,
                error,
            )

        inlet, bank, occupied, ref_work, stale, inlet_tangent = carry
        (end, bank, occupied, ref_work, stale, _, tangent), (
            coeffs,
            saved_t,
            records,
            valids,
            errors,
        ) = causal_scan(
            slab,
            (inlet, bank, occupied, ref_work, stale, jnp.bool_(True), inlet_tangent),
            (widths, owners, anchor, tangent_anchor),
            valid=lambda carry: carry[5],
            skipped=lambda carry, item: (
                item[2],
                item[3],
                jnp.full((len(RECORD_COLUMNS),), jnp.inf),
                jnp.bool_(False),
                jnp.float64(jnp.inf),
            ),
        )
        residual = block.observe_terminal(end, target, nobs)
        jacobian = (
            block.observe_tangent_terminal(tangent, nobs)
            if sensitivities
            else jnp.zeros((residual.size, q.size))
        )
        return (end, bank, occupied, ref_work, stale, tangent), (
            coeffs,
            saved_t,
            records,
            valids,
            residual,
            jacobian,
            errors,
            end,
        )

    def solve(self, q, sensitivities):
        """March across active observation intervals, enforcing inner defect and sensitivity gates."""
        if sensitivities and not self.retain_training_fields:
            raise ValueError("Fixed-coefficient forward model has no parameter sensitivities")
        started = time.perf_counter()
        qj = jnp.asarray(q)
        bank = self.empty_mappings
        occupied = jnp.zeros(self.n_widths, dtype=bool)
        ref_work = jnp.full(self.n_widths, -1.0, dtype=jnp.float64)
        stale = jnp.zeros(self.n_widths, dtype=bool)
        state = self.problem.incoming
        carry = (state, bank, occupied, ref_work, stale, jnp.zeros((state.size, q.size)))
        physical, tangents_host, records, snapshots = [], [], [], [np.asarray(state)]
        rows, jacobian, errors = [], [], [0.0]
        storage = TrajectoryStorage(self.storage_bytes)
        nobs = jnp.float64(self.nobs)
        tolerance = self.block.accuracy.sensitivity
        for i in range(self.count):
            anchor = jnp.asarray(self.anchors[i]) if i < len(self.anchors) else self.zero
            t_anchor = (
                jnp.asarray(self.tangent_anchors[i])
                if (sensitivities and self.warm_sensitivities and i < len(self.tangent_anchors))
                else self.zero_tangent
            )
            carry, outputs = self.trajectory[sensitivities](
                qj, carry, self.samples[i], anchor, t_anchor, nobs
            )
            coefficients, saved_tangent, *host = outputs
            record, valid, residual, columns, error, end_state = jax.device_get(host)
            first = i * self.per_interval
            if not np.all(valid):
                bad = int(np.flatnonzero(~valid)[0])
                raise UnresolvedTrial(
                    "unresolved full-horizon inner fit: "
                    + str(
                        dict(
                            block=first + bad,
                            bounds=self.edges[first + bad : first + bad + 2].tolist(),
                            offsets=np.asarray(q).tolist(),
                            record=record[bad].tolist(),
                        )
                    )
                )
            if sensitivities:
                worst = float(np.max(error))
                if not np.isfinite(worst) or worst > tolerance:
                    raise UnresolvedTrial(
                        "unresolved full-horizon sensitivity: "
                        + str(
                            dict(
                                block=first + int(np.argmax(error)),
                                relative_residual=worst,
                                offsets=np.asarray(q).tolist(),
                            )
                        )
                    )
                errors.append(worst)
                jacobian.append(columns)
                if self.warm_sensitivities:
                    tangents_host.append(np.asarray(saved_tangent))
            rows.append(residual)
            snapshots.append(end_state)
            if self.retain_training_fields:
                physical.append(storage.keep(coefficients))
            records.append(record)
        records = np.concatenate(records)
        rows = np.concatenate(rows)
        solution = dict(
            value=0.5 * float(rows @ rows),
            physical=physical,
            tangents=tangents_host,
            storage=dict(device_bytes=storage.device_bytes, host_bytes=storage.host_bytes),
            records=records,
            snapshots=np.asarray(snapshots),
        )
        self.last_evaluation = dict(
            seconds=time.perf_counter() - started,
            blocks=self.active,
            inner_iterations=int(records[:, 0].sum()),
            linear_iterations=int(records[:, 3].sum()),
            maximum_stationarity=float(records[:, 5].max()),
            maximum_normalized_defect=float(records[:, 7].max()),
            trajectory_storage=solution["storage"],
        )
        if sensitivities:
            solution.update(
                residual=rows,
                jacobian=np.concatenate(jacobian),
                sensitivity_relative=max(errors),
            )
            self.last_evaluation.update(
                sensitivity_iterations=int(records[:, 8].sum()),
                maximum_sensitivity_relative_residual=max(errors),
            )
        return solution

    def accept(self, q):
        """Promote the resolved state to accepted and retain primal and sensitivity warm starts."""
        super().accept(q)
        self.anchors = self.accepted["physical"] + self.anchors[self.count :]
        if self.warm_sensitivities and self.accepted.get("tangents"):
            self.tangent_anchors = self.accepted["tangents"] + self.tangent_anchors[self.count :]

    def save(self, path, q):
        """Save the retained accepted MOBS snapshot trajectory using vectorized compact-spectrum packing."""
        accepted = self.require_accepted(q, "Export requires the final accepted trajectory")
        _save_kolmogorov_checkpoint(
            path,
            self.problem,
            accepted["snapshots"],
            self.count,
            q,
            self.edges[: self.active + 1],
            representation="full_horizon_chebyshev_fourier",
            time_degree=self.block.terms,
            chebyshev_degree=self.block.terms - 1,
        )
        return accepted["records"]


def run_kolmogorov(out, protocol, mode, method, started, *, coefficients=None):
    """Execute full-horizon Kolmogorov forward or staged inverse benchmarks for MOBS or ETDRK4."""
    require_backend("gpu")
    proto = dict(protocol)
    proto["mode"] = mode
    noisy = bool(proto.get("noisy"))
    proto["outer"] = configure_outer(proto.get("outer"), noisy=noisy)
    optimized = method == "mobs"
    if optimized:
        proto["quadrature"] = effective_settings(proto["quadrature"])
    write_json(out / "protocol.json", proto)
    payload, sensor, _ = load_npz(proto["sensor_data"], proto["sensor_sha256"])
    shutil.copy2(sensor, out / "observations.npz")
    total = len(payload["observation_times"])
    if mode == "inverse":
        stages = stage_counts(payload["observation_times"], proto["prefix_ends"])
        targets = gradient_targets(proto, len(stages), noisy=noisy)
        fixed = None
        q = np.zeros(3, dtype=np.float64)
    else:
        stages, targets = [total], [None]
        coeffs = coefficients if coefficients is not None else proto["control"]["coefficients"]
        fixed = np.asarray(coeffs, dtype=np.float64)
        prior = np.asarray(proto["initial_coefficients"], dtype=np.float64)
        if fixed.shape != (3,) or fixed[0] <= 0 or not np.isfinite(fixed).all():
            raise ValueError("Invalid fixed forward Kolmogorov coefficients")
        q = np.r_[np.log(fixed[0] / prior[0]), fixed[1:] - prior[1:]]

    write_json(
        out / "execution.json",
        execution_record(
            snapshot_resets=False,
            complete_horizon=True,
            reference_frames_loaded=False,
            inner_optimizer="Matrix-free Gauss-Newton" if optimized else "ETDRK4",
            krylov_precision=proto["quadrature"].get("krylov_precision") if optimized else None,
            time_nodes=proto["quadrature"].get("time_nodes") if optimized else None,
        ),
    )
    setup_started = time.perf_counter()
    problem = FullProblem(payload, proto)
    write_json(out / "incoming_audit.json", problem.audit)
    oracle = (
        OptimizedFullOracle(problem, proto, fixed_coefficients=fixed)
        if optimized
        else NumericalFullOracle(problem, proto)
    )
    setup_seconds = time.perf_counter() - setup_started
    stage_rows, history = [], []
    for stage_number, count in enumerate(stages):
        oracle.stage(count)
        oracle.event = jsonl(
            out / "oracle_calls.jsonl", stage=stage_number, end_time=oracle.end_time
        )
        bounds = [0.0, oracle.end_time]
        solve_started = time.perf_counter()

        def record(offsets, value, gradient, iteration):
            """Format one accepted Kolmogorov outer iteration for history.json."""
            row = dict(
                stage=stage_number,
                horizon=bounds,
                iteration=iteration,
                data_loss=float(value),
                gradient=np.asarray(gradient).tolist(),
                coefficients=np.asarray(problem.parameters(offsets)).tolist(),
                elapsed_process_seconds=time.perf_counter() - started,
            )
            if optimized:
                row["inner"] = oracle.last_evaluation
            return row

        if mode == "inverse":
            fit, q = fit_stage(
                oracle,
                proto["outer"],
                targets[stage_number],
                q,
                history,
                out,
                out / "outer_trials.jsonl",
                record,
                accept=True,
                echo=True,
                stage=stage_number,
            )
        else:
            value = oracle.value(q)
            if not np.isfinite(value):
                raise RuntimeError("Nonfinite forward Kolmogorov trajectory")
            oracle.accept(q)
            fit = dict(
                data_loss=float(value),
                stop_reason="fixed_coefficient_forward",
                inverse_fit_performed=False,
            )
        stage_rows.append(
            dict(
                stage=stage_number,
                bounds=bounds,
                scalar_observations=count * len(problem.points) * 2,
                modes=problem.operator.modes,
                work_grid=problem.operator.nx,
                setup_seconds=setup_seconds if stage_number == 0 else 0.0,
                solve_seconds_including_jit=time.perf_counter() - solve_started,
                fit=fit,
                forward_calls=oracle.forward_calls,
                sensitivity_calls=oracle.sensitivity_calls,
                oracle_seconds=sum(r["seconds"] for r in oracle.events),
                inferred_coefficients=np.asarray(problem.parameters(q)).tolist(),
            )
        )
        write_json(out / "stages.json", stage_rows)

    export_started = time.perf_counter()
    records = oracle.save(out / "checkpoint.npz", q)
    if records is not None:
        np.savez_compressed(
            out / "inner_records.npz", records=records, columns=np.asarray(RECORD_COLUMNS)
        )
    status = fit_status(fit) if mode == "inverse" else dict(status="completed", state_resolved=True)
    uncertainty = noisy_uncertainty(
        fit,
        stages[-1] * len(problem.points) * 2,
        mode == "inverse" and noisy,
        include_count=True,
    )
    final_count = stages[-1]
    actual_complete = bool(final_count == len(problem.times))
    actual_bounds = [0.0, float(problem.times[final_count - 1])]
    actual_snapshots = final_count + 1
    elapsed = time.perf_counter() - started
    summary = dict(
        **status,
        **uncertainty,
        problem="kolmogorov",
        method=method,
        mode=mode,
        complete_horizon=actual_complete,
        time_bounds=actual_bounds,
        snapshot_count=actual_snapshots,
        observations=problem.nvalues,
        inferred_coefficients=np.asarray(problem.parameters(q)).tolist(),
        stages=stage_rows,
        final_fit=fit,
        snapshot_resets=False,
        reference_used_in_fit=False,
        export_seconds=time.perf_counter() - export_started,
        training_process_seconds=elapsed,
        process_seconds=elapsed,
    )
    finish(
        out,
        summary,
        dict(
            **status,
            method=method,
            mode=mode,
            complete_horizon=actual_complete,
            time_bounds=actual_bounds,
            stop_reason=fit["stop_reason"],
        ),
    )
    return summary
