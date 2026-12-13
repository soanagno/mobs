"""Four-stage exponential time-differencing (ETDRK4) coefficient tables and stepper."""

import math
import jax.numpy as jnp


def contour_tables(h, z):
    """Compute ETDRK4 coefficients using a 32-point semicircular contour integral in the complex plane."""
    roots = jnp.exp(1j * jnp.pi * (jnp.arange(32) + 0.5) / 32)
    lr = z[..., None] + roots
    ex = jnp.exp(lr)
    mean = lambda v: h * jnp.real(jnp.mean(v, axis=-1))
    return (
        jnp.exp(z),
        jnp.exp(z / 2),
        mean(jnp.expm1(lr / 2) / lr),
        mean((-4 - lr + ex * (4 - 3 * lr + lr**2)) / lr**3),
        mean((2 + lr + ex * (-2 + lr)) / lr**3),
        mean((-4 - 3 * lr - lr**2 + ex * (4 - lr)) / lr**3),
    )


def phi_functions(z):
    """Evaluate real phi1, phi2, and phi3 functions using Taylor series near z=0 and closed form elsewhere."""
    small = abs(z) <= 1.0
    zs = jnp.where(small, z, 0.0)
    values = []
    for order in (1, 2, 3):
        term = jnp.ones_like(zs) / float(math.factorial(order))
        value = term
        for k in range(1, 21):
            term = term * zs / (k + order)
            value = value + term
        values.append(value)
    safe = jnp.where(small, 1.0, z)
    p1 = jnp.expm1(safe) / safe
    p2 = (p1 - 1.0) / safe
    p3 = (p2 - 0.5) / safe
    return tuple(jnp.where(small, series, direct) for series, direct in zip(values, (p1, p2, p3)))


def real_etd_tables(h, z):
    """Compute real-arithmetic Cox-Matthews ETDRK4 tables directly from stabilized phi functions."""
    p1, p2, p3 = phi_functions(z)
    half, _, _ = phi_functions(z / 2)
    return (
        jnp.exp(z),
        jnp.exp(z / 2),
        h * 0.5 * half,
        h * (p1 - 3 * p2 + 4 * p3),
        h * (p2 - 2 * p3),
        h * (-p2 + 4 * p3),
    )


def etd_step(state, parameters, coefficients, nonlinear):
    """Advance one Cox-Matthews ETDRK4 step given precomputed tables and a nonlinear right-hand side."""
    e, e2, q, f1, f2, f3 = coefficients
    nv = nonlinear(state, parameters)
    a = e2 * state + q * nv
    na = nonlinear(a, parameters)
    b = e2 * state + q * na
    nb = nonlinear(b, parameters)
    c = e2 * a + q * (2 * nb - nv)
    return e * state + f1 * nv + 2 * f2 * (na + nb) + f3 * nonlinear(c, parameters)
