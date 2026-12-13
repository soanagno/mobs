"""Chebyshev temporal/spatial bases, temporal quadrature rules, slab ownership, and Fourier bases."""

import numpy as np
from numpy.polynomial.chebyshev import chebder, chebvander


def cheb_basis(x, degree):
    """Evaluate 1D Chebyshev polynomials T_k(x) and first derivatives T'_k(x) for k=0..degree."""
    x = np.asarray(x, dtype=np.float64)
    values = chebvander(x, degree)
    if degree == 0:
        return values, np.zeros_like(values)
    derivative_matrix = chebder(np.eye(degree + 1))
    return values, values[:, :degree] @ derivative_matrix


def cheb_2d(xy, degree):
    """Evaluate 2D tensor-product Chebyshev values and first partial derivatives at points xy."""
    xy = np.asarray(xy, dtype=np.float64)
    vx, dx = cheb_basis(xy[:, 0], degree)
    vy, dy = cheb_basis(xy[:, 1], degree)

    def tensor(a, b):
        """Form the row-wise Kronecker product of two 1D basis matrices."""
        return np.einsum("qi,qj->qij", a, b).reshape(len(xy), -1)

    return tensor(vx, vy), tensor(dx, vy), tensor(vx, dy)


def time_basis(s, degree):
    """Evaluate lifted temporal basis s * T_k(2s - 1) and its s-derivative on [0, 1]."""
    s = np.asarray(s, dtype=np.float64)
    values, derivatives = cheb_basis(2.0 * s - 1.0, degree)
    return s[:, None] * values, values + 2.0 * s[:, None] * derivatives


def gauss_time_basis(degree, nodes):
    """Evaluate the lifted temporal basis and weights at Gauss-Legendre nodes on [0, 1]."""
    points, weights = np.polynomial.legendre.leggauss(nodes)
    return (*time_basis((points + 1.0) / 2.0, degree), weights / 2.0)


def radau_time_basis(degree, nodes):
    """Evaluate the lifted temporal basis and weights at right Gauss-Radau nodes on [0, 1]."""
    if nodes == 1:
        points, weights = np.array([1.0]), np.array([1.0])
    else:
        k = np.arange(nodes - 1, dtype=np.float64)
        diag = -1.0 / ((2.0 * k + 1.0) * (2.0 * k + 3.0))
        k1 = np.arange(1, nodes - 1, dtype=np.float64)
        off = 2.0 * np.sqrt(
            k1
            * k1
            * (k1 + 1.0)
            * (k1 + 1.0)
            / ((2.0 * k1 + 1.0) ** 2 * (2.0 * k1) * (2.0 * k1 + 2.0))
        )
        xi, vec = np.linalg.eigh(np.diag(diag) + np.diag(off, 1) + np.diag(off, -1))
        wi = 2.0 * vec[0] ** 2
        points = 0.5 * (np.r_[xi, 1.0] + 1.0)
        weights = 0.5 * np.r_[wi / (1.0 - xi), 2.0 / (nodes * nodes)]
    return (*time_basis(points, degree), weights)


def time_quadrature(degree, nodes, rule="uniform"):
    """Return lifted temporal basis, derivative, and weights for a uniform, Gauss, or Radau rule."""
    if rule == "uniform":
        return (*time_basis(np.linspace(0.0, 1.0, nodes), degree), np.ones(nodes) / nodes)
    if rule == "gauss":
        return gauss_time_basis(degree, nodes)
    if rule == "radau":
        return radau_time_basis(degree, nodes)
    raise ValueError(f"Unknown temporal quadrature rule: {rule}")


def slab_state(coefficients, incoming, width, basis, derivative):
    """Reconstruct lifted modal state and physical time derivative at temporal quadrature nodes."""
    return incoming + basis @ coefficients, derivative @ coefficients / width


def slab_owner(edges, times, *, count=None, tol=0.0):
    """Map query times to owning slab indices using clipped left-sided binary search."""
    edges = np.asarray(edges, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n_slabs = (len(edges) - 1) if count is None else int(count)
    return np.clip(np.searchsorted(edges, times - tol, side="left") - 1, 0, n_slabs - 1)


def fourier_values(x, modes):
    """Evaluate the real periodic Fourier basis [1, cos(kx), sin(kx)] for k=1..modes."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    angle = x[:, None] * np.arange(1, modes + 1)[None]
    return np.column_stack([np.ones(len(x)), np.cos(angle), np.sin(angle)])


def space_basis(x, modes):
    """Evaluate real periodic Fourier basis values and 1st, 2nd, and 4th spatial derivatives."""
    wave = np.arange(1, modes + 1)
    phase = np.asarray(x, dtype=np.float64)[:, None] * wave
    f = np.column_stack([np.ones(len(x)), np.cos(phase), np.sin(phase)])
    dx = np.column_stack([np.zeros(len(x)), -wave * np.sin(phase), wave * np.cos(phase)])
    k = np.r_[0, wave, wave]
    return f, dx, -f * k**2, f * k**4
