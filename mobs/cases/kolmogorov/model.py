"""2D Fourier-Galerkin vorticity operator, compact spectrum padding, observations, and ETDRK4 stepper."""

import copy
import numpy as np
import mobs  # noqa: F401
from mobs.core.etd import etd_step, real_etd_tables
from mobs.core.linear import causal_scan
import jax
import jax.numpy as jnp

RECORD_COLUMNS = [
    "iterations",
    "evaluations",
    "optimizer_status",
    "linear_iterations",
    "final_loss",
    "gradient_inf",
    "projected_pde_rms",
    "normalized_defect",
    "sensitivity_iterations",
]


def pad_compact_spectrum(spectrum, grid):
    """Embed a compact normalized rfft spectrum (..., 2m+1, m+1) into a full (..., grid, grid//2+1) grid."""
    spec = np.asarray(spectrum, dtype=np.complex128)
    m = (spec.shape[-2] - 1) // 2
    if spec.shape[-2:] != (2 * m + 1, m + 1) or grid <= 2 * m or grid % 2:
        raise ValueError("Invalid compact spectrum shape or even grid size")
    full = np.zeros(spec.shape[:-2] + (grid, grid // 2 + 1), dtype=np.complex128)
    rows = np.r_[np.arange(grid - m, grid), np.arange(m + 1)]
    full[..., rows, : m + 1] = spec
    return full


def aligned_widths(times, blocks_per_interval):
    """Subdivide each observation interval into equal float64 slab widths."""
    times = np.asarray(times, dtype=np.float64)
    n = int(blocks_per_interval)
    return np.concatenate(
        [np.full(n, (b - a) / n, dtype=np.float64) for a, b in zip(times[:-1], times[1:])]
    )


def aligned_edges(times, blocks_per_interval):
    """Return slab edge timestamps aligned exactly with observation times."""
    times = np.asarray(times, dtype=np.float64)
    return np.r_[
        times[0],
        np.concatenate(
            [np.linspace(a, b, int(blocks_per_interval) + 1)[1:] for a, b in zip(times[:-1], times[1:])]
        ),
    ]


def stage_counts(times, ends):
    """Convert stage end timestamps into strictly increasing observation counts."""
    times = np.asarray(times, dtype=np.float64)
    counts = []
    for end in ends:
        index = int(np.argmin(np.abs(times - end)))
        if abs(times[index] - end) > 1e-12:
            raise ValueError("A stage must end on an observation time")
        counts.append(index + 1)
    if any(b <= a for a, b in zip(counts, counts[1:])):
        raise ValueError("Stage ends must strictly increase")
    return counts


def full_partition(problem, protocol):
    """Construct slab edges and widths aligned with problem snapshot times."""
    blocks = int(protocol["blocks_per_observation_interval"])
    return (
        aligned_edges(problem.snapshot_times, blocks),
        aligned_widths(problem.snapshot_times, blocks),
    )


def parameters_from_offsets(offsets, prior):
    """Map offsets q to physical [nu, a, b] with log viscosity and additive forcing offsets."""
    return jnp.stack([prior[0] * jnp.exp(offsets[0]), prior[1] + offsets[1], prior[2] + offsets[2]])


class SpectralKF:
    """Dealiased 2D Fourier-Galerkin vorticity operator on the unit periodic torus."""

    def __init__(self, modes, grid, offset, mean_velocity=(0.0, 0.0), force_mode=2):
        """Precompute wave-number tables, Biot-Savart multipliers, and Kolmogorov forcing modes."""
        if (
            modes < 2
            or grid % 2
            or grid <= 3 * modes
            or not 1 <= force_mode <= modes
            or not np.isfinite(offset)
        ):
            raise ValueError("Need modes >= 2, even grid > 3*modes, finite offset, and retained forcing")
        mean = np.asarray(mean_velocity, dtype=float)
        if mean.shape != (2,) or not np.isfinite(mean).all():
            raise ValueError("Need two finite mean velocity components")
        self.modes = int(modes)
        self.nx = int(grid)
        self.offset = float(offset)
        self.force_mode = int(force_mode)
        self.points = self.nx * self.nx
        self.count = 2 * self.modes * (self.modes + 1)
        self.dim = 4 * self.modes * (self.modes + 1)
        self.scale = np.sqrt(2.0) * self.nx
        self.mean_velocity = jnp.asarray(mean)
        kx = 2.0 * np.pi * np.fft.rfftfreq(self.nx, d=1.0 / self.nx)
        ky = 2.0 * np.pi * np.fft.fftfreq(self.nx, d=1.0 / self.nx)
        self.kx = jnp.asarray(kx[None])
        self.ky = jnp.asarray(ky[:, None])
        self.k2 = self.kx**2 + self.ky**2
        self.inv_k2 = jnp.where(self.k2 > 0, 1.0 / jnp.where(self.k2 > 0, self.k2, 1.0), 0.0)
        self.mask = jnp.asarray(
            (abs(np.fft.fftfreq(self.nx) * self.nx)[:, None] <= self.modes)
            & (np.arange(self.nx // 2 + 1)[None] <= self.modes)
        )
        self.multipliers = jnp.stack(
            [
                1j * self.ky * self.inv_k2,
                -1j * self.kx * self.inv_k2,
                jnp.broadcast_to(1j * self.kx, self.k2.shape),
                jnp.broadcast_to(1j * self.ky, self.k2.shape),
            ]
        )
        y = self.offset + np.arange(self.nx) / self.nx
        wave = 2.0 * np.pi * self.force_mode
        self.force_sine = (
            jnp.asarray(
                np.fft.rfft2(np.broadcast_to((-wave * np.cos(wave * y))[:, None], (self.nx, self.nx)))
                / self.points
            )
            * self.mask
        )
        self.force_cosine = (
            jnp.asarray(
                np.fft.rfft2(np.broadcast_to((wave * np.sin(wave * y))[:, None], (self.nx, self.nx)))
                / self.points
            )
            * self.mask
        )
        rows = np.r_[np.arange(self.nx - self.modes, self.nx), np.arange(self.modes + 1)]
        pairs = np.asarray(
            [(r, c) for r in rows for c in range(self.modes + 1) if c > 0 or ky[r] > 0]
        )
        self.mode_x = kx[pairs[:, 1]]
        self.mode_y = ky[pairs[:, 0]]
        self.mode_k2 = jnp.asarray(np.tile(self.mode_x**2 + self.mode_y**2, 2))

    def single(self):
        """Return a float32/complex64 shallow copy of operator tables for Krylov normal products."""
        other = copy.copy(self)
        for name, value in vars(self).items():
            if isinstance(value, jax.Array) and value.dtype.kind in "fc":
                kind = jnp.complex64 if value.dtype.kind == "c" else jnp.float32
                setattr(other, name, value.astype(kind))
        other.scale = float(self.scale)
        return other

    def to_coordinates(self, spectrum):
        """Pack retained complex rfft2 modes into isometric real coordinates."""
        m, leading = self.modes, spectrum.shape[:-2]
        values = jnp.concatenate(
            [
                spectrum[..., -m:, 1 : m + 1].reshape(leading + (-1,)),
                spectrum[..., 0, 1 : m + 1],
                spectrum[..., 1 : m + 1, : m + 1].reshape(leading + (-1,)),
            ],
            axis=-1,
        )
        return self.scale * jnp.concatenate([values.real, values.imag], axis=-1)

    def to_spectrum(self, coordinates):
        """Unpack real coordinates into a zero-padded complex rfft2 array on the work grid."""
        m, n, k = self.modes, self.nx, self.count
        values = (coordinates[..., :k] + 1j * coordinates[..., k:]) / self.scale
        leading = coordinates.shape[:-1]
        lower = values[..., : m * (m + 1)].reshape(leading + (m + 1, m))
        upper = values[..., m * (m + 1) :].reshape(leading + (m, m + 1))
        first = jnp.concatenate([jnp.zeros(leading + (1, 1), values.dtype), lower[..., -1:, :]], -1)
        last = jnp.concatenate([jnp.conj(upper[..., ::-1, :1]), lower[..., :-1, :]], -1)
        middle = jnp.zeros(leading + (n - 2 * m - 1, m + 1), values.dtype)
        return jnp.concatenate(
            [
                jnp.concatenate([first, upper, middle, last], -2),
                jnp.zeros(leading + (n, n // 2 - m), values.dtype),
            ],
            -1,
        )

    def compact_spectrum(self, coordinates):
        """Extract the retained (..., 2m+1, m+1) complex rfft band from real coordinates."""
        full, m = self.to_spectrum(coordinates), self.modes
        return jnp.concatenate([full[..., -m:, : m + 1], full[..., : m + 1, : m + 1]], -2)

    def nonlinear(self, coordinates, parameters, *, project=True):
        """Evaluate dealiased curl(f) - v.grad(omega) in real modal coordinates or full spectrum."""
        _, a, b = parameters
        spectrum = self.to_spectrum(coordinates)
        fields = jnp.fft.irfft2(
            spectrum[..., None, :, :] * self.multipliers * self.points,
            s=(self.nx, self.nx),
        )
        product = (fields[..., 0, :, :] + self.mean_velocity[0]) * fields[..., 2, :, :] + (
            fields[..., 1, :, :] + self.mean_velocity[1]
        ) * fields[..., 3, :, :]
        result = a * self.force_sine + b * self.force_cosine - jnp.fft.rfft2(product) / self.points
        return self.to_coordinates(result) if project else result

    def rhs(self, coordinates, parameters):
        """Evaluate the full spectral vorticity right-hand side nu * Delta(omega) + nonlinear."""
        return -parameters[0] * self.mode_k2 * coordinates + self.nonlinear(coordinates, parameters)


def point_velocity_features(operator, points):
    """Build the exact Biot-Savart evaluation matrix mapping real coordinates to point velocities."""
    points = np.asarray(points, dtype=np.float64)
    phase = np.exp(
        1j
        * (
            (points[:, 0] - operator.offset)[:, None] * operator.mode_x
            + (points[:, 1] - operator.offset)[:, None] * operator.mode_y
        )
    )
    k2 = operator.mode_x**2 + operator.mode_y**2
    basis = np.stack(
        [phase * (1j * operator.mode_y / k2), phase * (-1j * operator.mode_x / k2)],
        axis=1,
    )
    return np.sqrt(2.0) / operator.nx * np.concatenate([basis.real, -basis.imag], axis=-1)


class FullProblem:
    """Full-horizon Kolmogorov initial condition, sparse velocity sensors, and spectral operator."""

    def __init__(self, data, protocol):
        """Validate observations and initial spectrum, and precompute point velocity features."""
        self.protocol = protocol
        self.times = np.asarray(data["observation_times"], dtype=np.float64)
        self.bounds = np.asarray(data["time_bounds"], dtype=np.float64)
        self.snapshot_times = np.r_[self.bounds[0], self.times]
        self.points = np.asarray(data["observation_xy"], dtype=np.float64)
        self.target = jnp.asarray(data["velocity"], dtype=jnp.float64)
        self.prior = jnp.asarray(protocol["initial_coefficients"], dtype=jnp.float64)
        if (
            self.bounds.shape != (2,)
            or self.bounds[0] != 0
            or not self.bounds[1] > 0
            or self.times.ndim != 1
            or len(self.times) < 1
            or np.any(np.diff(self.times) <= 0)
            or self.times[0] <= 0
            or self.times[-1] != self.bounds[-1]
        ):
            raise ValueError("Need ordered full-horizon observations after time zero")
        if (
            self.points.ndim != 2
            or self.points.shape[1] != 2
            or np.asarray(self.target).shape != (len(self.times), len(self.points), 2)
        ):
            raise ValueError("Point velocity observation shapes disagree")
        if not all(
            np.isfinite(np.asarray(v)).all()
            for v in (self.target, self.points, self.times, self.prior)
        ):
            raise ValueError("Nonfinite full-horizon Kolmogorov input")
        self.operator = op = SpectralKF(
            int(protocol["modes"]),
            int(protocol["spatial_points"]),
            float(data["offset"]),
            data["mean_velocity"],
            int(data["force_mode"]),
        )
        mi = int(data["initial_modes"])
        if mi > op.modes:
            raise ValueError("State truncation must retain the prescribed initial condition")
        initial = np.asarray(data["initial_spectrum"])
        if initial.shape != (2 * mi + 1, mi + 1):
            raise ValueError("Invalid prescribed initial spectrum shape")
        self.incoming = op.to_coordinates(jnp.asarray(pad_compact_spectrum(initial, op.nx)))
        self.features = jnp.asarray(point_velocity_features(op, self.points))
        self.nvalues = int(self.target.size)
        self.audit = dict(
            time_bounds=self.bounds.tolist(),
            observation_times=self.times.tolist(),
            scalar_measurements=self.nvalues,
            sensor_locations=len(self.points),
            hard_initial=True,
            reference_frames_used_in_fit=False,
            snapshot_resets=False,
            precision="float64",
            modes=op.modes,
            real_coordinates=op.dim,
        )

    def parameters(self, offsets):
        """Return physical Kolmogorov parameters [nu, a, b] for offsets q."""
        return parameters_from_offsets(offsets, self.prior)

    def velocities(self, states):
        """Evaluate point velocities at sensor locations for one or more modal states."""
        return jnp.einsum("...k,pck->...pc", states, self.features) + self.operator.mean_velocity


class ETDRK4:
    """Real-arithmetic Cox-Matthews ETDRK4 integrator with deduplicated wavenumber tables."""

    def __init__(self, operator, steps):
        """Deduplicate time steps and squared wavenumbers to minimize table computation."""
        self.operator = operator
        steps = np.asarray(steps, dtype=np.float64)
        if (
            steps.ndim != 1
            or not len(steps)
            or not np.isfinite(steps).all()
            or np.any(steps <= 0)
        ):
            raise ValueError("Need positive finite time steps")
        self.steps = steps.copy()
        self.unique_steps, index = np.unique(steps, return_inverse=True)
        self.uniform = len(self.unique_steps) == 1
        self.step_index = jnp.asarray(index, dtype=jnp.int32)
        rates, rate_index = np.unique(np.asarray(operator.mode_k2), return_inverse=True)
        self.unique_k2 = jnp.asarray(rates)
        self.rate_index = jnp.asarray(rate_index, dtype=jnp.int32)

    def tables(self, parameters):
        """Compute and expand real-arithmetic ETDRK4 coefficient tables for viscosity parameters[0]."""
        h = jnp.asarray(self.unique_steps)[:, None]
        z = -h * parameters[0] * self.unique_k2[None]
        compact = real_etd_tables(h, z)
        if self.uniform:
            return tuple(a[0][self.rate_index] for a in compact)
        return tuple(a[:, self.rate_index] for a in compact)

    def step(self, state, parameters, coefficients):
        """Advance one ETDRK4 step of the spectral Kolmogorov vorticity operator."""
        return etd_step(state, parameters, coefficients, self.operator.nonlinear)


class FullNumerical:
    """Full-horizon ETDRK4 trajectory and observation residual model for Kolmogorov flow."""

    def __init__(self, problem, edges, steps_per_slab, *, widths=None):
        """Validate slab alignment with observation times and construct the ETDRK4 integrator."""
        self.problem = problem
        self.edges = np.asarray(edges, dtype=np.float64)
        self.steps_per_slab = int(steps_per_slab)
        if self.steps_per_slab < 1:
            raise ValueError("Positive numerical substep count required")
        widths = np.diff(self.edges) if widths is None else np.asarray(widths, dtype=np.float64)
        steps = np.repeat(widths[:, None] / self.steps_per_slab, self.steps_per_slab, axis=1)
        self.integrator = ETDRK4(problem.operator, steps.ravel())
        self.indices = self.integrator.step_index.reshape(steps.shape)
        self.owners = np.searchsorted(self.edges, problem.times, side="left") - 1
        if np.any(self.owners < 0) or np.any(self.owners >= len(widths)):
            raise ValueError("Observation outside numerical horizon")
        if not np.allclose(self.edges[self.owners + 1], problem.times, atol=1e-14, rtol=0):
            raise ValueError("Numerical slab edges must include all stored observation times")

    def _advance(self, incoming, parameters, tables, indices):
        """Integrate all substeps within one numerical slab."""
        if self.integrator.uniform:
            return jax.lax.fori_loop(
                0,
                self.steps_per_slab,
                lambda _i, state: self.integrator.step(state, parameters, tables),
                incoming,
            )

        def step(state, pick):
            """Take one nonuniform-step ETDRK4 substep."""
            coeff = tuple(a[pick] for a in tables)
            return self.integrator.step(state, parameters, coeff), None

        return jax.lax.scan(step, incoming, indices)[0]

    def _forward(self, offsets, active=None):
        """March ETDRK4 across all slabs (or an active prefix) from the prescribed IC."""
        parameters = self.problem.parameters(offsets)
        tables = self.integrator.tables(parameters)

        def block(state, picks):
            """Advance one numerical block and emit its terminal state."""
            result = self._advance(state, parameters, tables, picks)
            return result, result

        if active is None:
            return jax.lax.scan(block, self.problem.incoming, self.indices)[1]
        return causal_scan(
            block,
            self.problem.incoming,
            self.indices,
            valid=lambda state: jnp.bool_(True),
            skipped=lambda state, _picks: state,
            active=active,
        )[1]

    def _residual(self, offsets, active=None, mask=None):
        """Compute normalized velocity residuals and return (rows, (rows, observed_states))."""
        measured = self._forward(offsets, active)[self.owners]
        error = self.problem.velocities(measured) - self.problem.target
        if mask is None:
            rows = (error / jnp.sqrt(self.problem.nvalues)).ravel()
        else:
            values = jnp.sum(mask) * error[0].size
            rows = (mask[:, None, None] * error / jnp.sqrt(values)).ravel()
        return rows, (rows, measured)
