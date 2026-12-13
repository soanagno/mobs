"""Kuramoto-Sivashinsky Fourier-Galerkin physics, ETDRK4 comparator, and field reconstruction."""

import json
import numpy as np
from numpy.polynomial.chebyshev import chebvander
import mobs  # noqa: F401
from mobs.core.basis import gauss_time_basis, slab_owner, slab_state, space_basis
from mobs.core.etd import contour_tables, etd_step
from mobs.core.linear import time_basis_jacobian
from mobs.core.runtime import ROOT, InnerAccuracy
import jax
import jax.numpy as jnp


def time_tables(degree, nodes=None):
    """Build square Gauss collocation tables and a separate 2*degree+3 off-node audit rule."""
    if nodes is not None and nodes != degree + 1:
        raise ValueError("KS requires square collocation: time_nodes must equal degree + 1")
    return gauss_time_basis(degree, degree + 1), gauss_time_basis(degree, 2 * degree + 3)


def initial_state(modes):
    """Return real Fourier coefficients of the prescribed initial condition cos(x) + 0.5 sin(2x)."""
    state = np.zeros(2 * modes + 1, dtype=np.float64)
    state[1], state[modes + 2] = 1.0, 0.5
    return state


class KSModel:
    """Fourier-Galerkin Kuramoto-Sivashinsky operator and forward slab configuration."""

    def __init__(self, protocol=None):
        """Construct spatial/temporal tables and tolerances from a KS protocol dictionary."""
        cfg = protocol or json.loads((ROOT / "configs/ks/forward.json").read_text())
        q = cfg["quadrature"]
        self.modes = int(cfg["modes"])
        self.degree = int(q["degree"])
        start, end = cfg["time_window"]
        slabs = round((end - start) * q["slabs_per_unit_time"])
        self.edges = np.linspace(start, end, slabs + 1)
        self.widths = np.diff(self.edges)
        self.theta = jnp.asarray(cfg["control"]["coefficients"], dtype=jnp.float64)
        (bt, bd, w), audit = time_tables(self.degree, q.get("time_nodes"))
        product_sites = int(q.get("spatial_points", 4 * self.modes + 1))
        if product_sites <= 3 * self.modes:
            raise ValueError("Quadrature spatial_points must exceed 3 * modes")
        self.x = 2.0 * np.pi * np.arange(product_sites) / product_sites
        f, fx, _, _ = space_basis(self.x, self.modes)
        wave = np.r_[0, np.arange(1, self.modes + 1), np.arange(1, self.modes + 1)]
        self.fixed = tuple(map(jnp.asarray, (bt, bd, f, fx, w, wave**2, wave**4)))
        self.audit = tuple(map(jnp.asarray, audit))
        self.initial = jnp.asarray(initial_state(self.modes))
        self.zero = jnp.zeros((self.degree + 1, 2 * self.modes + 1))
        self.accuracy = InnerAccuracy.from_quadrature(q)
        self.max_steps = int(q["inner_maxiter"])
        self.description = dict(
            spatial_modes=self.modes,
            spatial_sites=len(self.x),
            time_degree=self.degree,
            time_sites=len(w),
            defect_time_sites=2 * self.degree + 3,
            parameter=np.asarray(self.theta).tolist(),
        )

    @staticmethod
    def terms(z, zt, theta, f, fx, k2, k4):
        """Evaluate physical-space advection u*u_x and modal linear dispersion/dissipation terms."""
        nonlinear = theta[0] * (z @ f.T) * (z @ fx.T)
        linear = zt + (-theta[1] * k2 + theta[2] * k4) * z
        return nonlinear, linear

    @staticmethod
    def project(nonlinear, linear, f):
        """Project physical nonlinear product onto retained real Fourier modes."""
        moment = nonlinear @ f / f.shape[0]
        return linear + (2.0 * moment).at[..., 0].set(moment[..., 0])

    @staticmethod
    def norms(f):
        """Return L2 orthonormalization weights [1, sqrt(1/2), ...] for real Fourier modes."""
        return jnp.ones(f.shape[1]).at[1:].set(jnp.sqrt(0.5))

    @classmethod
    def residual(cls, c, inlet, width, theta, bt, bd, f, fx, w, k2, k4):
        """Compute quadrature-weighted projected KS residual on one space-time slab."""
        z, zt = slab_state(c, inlet, width, bt, bd)
        nonlinear, linear = cls.terms(z, zt, theta, f, fx, k2, k4)
        return jnp.sqrt(w)[:, None] * cls.project(nonlinear, linear, f) * cls.norms(f)

    @classmethod
    def defect(cls, c, inlet, width, theta, bt, bd, f, fx, w, k2, k4):
        """Compute normalized physical-space PDE defect on the off-node audit quadrature."""
        z, zt = slab_state(c, inlet, width, bt, bd)
        nonlinear, linear = cls.terms(z, zt, theta, f, fx, k2, k4)
        rms = jnp.sqrt(jnp.dot(w, jnp.mean((linear @ f.T + nonlinear) ** 2, axis=1)))
        size = jnp.sqrt(inlet[0] ** 2 + 0.5 * jnp.sum(inlet[1:] ** 2))
        return width * rms / jnp.maximum(1.0, size)

    @classmethod
    def point_residual(cls, theta, f, fx, k2, k4):
        """Return a per-time-node residual callable for chain-rule Jacobian assembly."""
        norms = cls.norms(f)

        def point(z, zt):
            """Evaluate modal KS residual at a single time node."""
            nonlinear, linear = cls.terms(z, zt, theta, f, fx, k2, k4)
            return norms * cls.project(nonlinear, linear, f)

        return point

    @classmethod
    def jacobian(cls, c, inlet, width, theta, bt, bd, f, fx, w, k2, k4):
        """Assemble the dense collocation Jacobian using the diagonal-mass chain-rule fast path."""
        return time_basis_jacobian(
            c,
            inlet,
            width,
            bt,
            bd,
            w,
            cls.point_residual(theta, f, fx, k2, k4),
            mass_diagonal=cls.norms(f),
        )

    @staticmethod
    def transfer(c, inlet):
        """Evaluate the slab terminal state at s=1 via lifted basis continuity."""
        return inlet + c.sum(axis=0)

    def checkpoint(self, coefficients, inlets):
        """Build the forward checkpoint dictionary for independent evaluation."""
        return dict(
            representation="continuous_spectral_slabs",
            trial_coefficients=np.asarray(coefficients),
            incoming=np.asarray(inlets),
            edges=self.edges,
            modes=self.modes,
            degree=self.degree,
            fixed_coefficients=np.asarray(self.theta),
        )


class SpectralETDRK4:
    """Fourier-Galerkin ETDRK4 integrator for Kuramoto-Sivashinsky on an even alias-free grid."""

    def __init__(self, steps, modes=96, grid=384):
        """Validate step widths and precompute Fourier wave numbers and step-width indices."""
        steps = np.asarray(steps, dtype=np.float64)
        if (
            steps.ndim != 1
            or not len(steps)
            or not np.isfinite(steps).all()
            or np.any(steps <= 0)
        ):
            raise ValueError("Need positive finite step widths")
        if modes < 2 or grid <= 3 * modes:
            raise ValueError("Need modes >= 2 and alias-safe grid > 3 * modes")
        self.modes = int(modes)
        self.nx = int(grid)
        self.steps = steps
        self.unique_steps, picks = np.unique(steps, return_inverse=True)
        self.uniform = len(self.unique_steps) == 1
        self.step_index = jnp.asarray(picks, dtype=jnp.int32)
        self.wave = jnp.asarray(np.arange(self.nx // 2 + 1, dtype=float))
        self.real_wave = jnp.asarray(np.r_[0, np.arange(1, self.modes + 1), np.arange(1, self.modes + 1)])
        self.march = jax.jit(self._march)

    def nonlinear(self, state, logs):
        """Evaluate dealiased spectral advection -A * (u * u_x) in real Fourier coordinates."""
        a = jnp.exp(logs[0])
        m = self.modes
        spectrum = jnp.zeros(state.shape[:-1] + (self.nx // 2 + 1,), dtype=jnp.complex128)
        spectrum = spectrum.at[..., 0].set(state[..., 0])
        spectrum = spectrum.at[..., 1 : m + 1].set(
            0.5 * (state[..., 1 : m + 1] - 1j * state[..., m + 1 :])
        )
        u = jnp.fft.irfft(spectrum * self.nx, n=self.nx, axis=-1)
        ux = jnp.fft.irfft(1j * self.wave * spectrum * self.nx, n=self.nx, axis=-1)
        product = jnp.fft.rfft(u * ux, axis=-1) / self.nx
        return -a * jnp.concatenate(
            [
                product[..., :1].real,
                2.0 * product[..., 1 : m + 1].real,
                -2.0 * product[..., 1 : m + 1].imag,
            ],
            axis=-1,
        )

    def tables(self, logs):
        """Compute contour-quadrature ETDRK4 tables for all unique step widths."""
        _, b, c = jnp.exp(logs)
        rate = b * self.real_wave**2 - c * self.real_wave**4
        h = jnp.asarray(self.unique_steps)[:, None]
        return contour_tables(h, h * rate[None])

    def step(self, state, logs, tables):
        """Advance one ETDRK4 step in real Fourier mode space."""
        return etd_step(state, logs, tables, self.nonlinear)

    def _march(self, incoming, logs, active=None):
        """Integrate all time steps (or an active prefix) and return every node state."""
        tables = self.tables(logs)
        if self.uniform:
            coeff = tuple(p[0] for p in tables)
            take = lambda state, _pick: self.step(state, logs, coeff)
        else:
            take = lambda state, pick: self.step(state, logs, tuple(p[pick] for p in tables))
        if active is None:
            _, states = jax.lax.scan(
                lambda state, pick: (take(state, pick),) * 2, incoming, self.step_index
            )
            return jnp.concatenate([incoming[None], states])

        def body(loop):
            """Take one active ETDRK4 step and store it in the trajectory buffer."""
            index, states = loop
            state = take(states[index], self.step_index[index])
            return index + 1, states.at[index + 1].set(state)

        states = jnp.broadcast_to(incoming, (len(self.steps) + 1,) + incoming.shape)
        limit = jnp.minimum(active, len(self.steps))
        return jax.lax.while_loop(lambda loop: loop[0] < limit, body, (jnp.int32(0), states))[1]


def time_window(ck):
    """Extract the solved [start, end] time interval from either KS checkpoint format."""
    if "node_coefficients" in ck:
        nodes = ck["node_times"]
        return float(nodes[0]), float(nodes[-1])
    edges = ck["edges"]
    return float(edges[0]), float(edges[len(ck["incoming"])])


def reconstruct_field(ck, x, times):
    """Independently reconstruct u(x, t) on NumPy CPU from a saved MOBS or ETDRK4 KS checkpoint."""
    start, end = time_window(ck)
    times = np.asarray(times, dtype=np.float64)
    if not np.all(np.isfinite(times) & (times >= start - 1e-13) & (times <= end + 1e-13)):
        raise ValueError("Requested KS time outside the solved checkpoint window")
    times = np.clip(times, start, end)
    modes = int(ck["modes"])
    if "node_coefficients" in ck:
        saved = ck["node_times"]
        picks = np.clip(np.searchsorted(saved, times), 0, len(saved) - 1)
        left = np.maximum(picks - 1, 0)
        picks = np.where(abs(saved[left] - times) < abs(saved[picks] - times), left, picks)
        np.testing.assert_allclose(saved[picks], times, rtol=0, atol=1e-13)
        z = ck["node_coefficients"][picks]
    else:
        coeffs, edges = ck["trial_coefficients"], ck["edges"]
        owner = slab_owner(edges, times, count=len(coeffs))
        s = (times - edges[owner]) / np.diff(edges)[owner]
        basis = s[:, None] * chebvander(2.0 * s - 1.0, coeffs.shape[1] - 1)
        z = ck["incoming"][owner] + np.einsum("tj,tjk->tk", basis, coeffs[owner])
    angle = x[:, None] * np.arange(1, modes + 1)
    phi = np.c_[np.ones(len(x)), np.cos(angle), np.sin(angle)]
    return (z @ phi.T).T
