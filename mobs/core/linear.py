"""Dense linear/nonlinear inner solvers, implicit root tangents, and causal slab scan."""

import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_factor, lu_solve
from mobs.core.basis import slab_state


def time_basis_jacobian(
    coefficients,
    inlet,
    width,
    basis,
    derivative,
    time_weights,
    point_residual,
    *,
    mass_diagonal=None,
):
    """Assemble the temporal-basis Jacobian via chain rule, with an optional diagonal-mass fast path."""
    z, zdot = slab_state(coefficients, inlet, width, basis, derivative)
    if mass_diagonal is None:
        jz, jdt = jax.vmap(jax.jacfwd(point_residual, argnums=(0, 1)))(z, zdot)
        jac = (
            basis[:, None, :, None] * jz[:, :, None, :]
            + derivative[:, None, :, None] * jdt[:, :, None, :] / width
        )
    else:
        jz = jax.vmap(jax.jacfwd(point_residual, argnums=0))(z, zdot)
        jac = basis[:, None, :, None] * jz[:, :, None, :]
        idx = jnp.arange(jz.shape[-1])
        jac = jac.at[:, idx, :, idx].add(
            (derivative[:, :, None] * mass_diagonal / width).transpose(2, 0, 1)
        )
    jac *= jnp.sqrt(time_weights)[:, None, None, None]
    return jac.reshape(jac.shape[0] * jac.shape[1], basis.shape[1] * jz.shape[-1])


def scaled_gradient(matrix, residual):
    """Compute the maximum column-normalized least-squares gradient over one or more linear systems."""
    transpose = matrix.swapaxes(-2, -1)
    gradient = (transpose @ residual[..., None])[..., 0]
    norms = jnp.linalg.norm(matrix, axis=-2)
    return jnp.max(jnp.abs(gradient) / jnp.maximum(norms, 1e-30))


def linear_root(matrix, load):
    """Solve a dense linear system via pivoted LU and return factors, scaled gradient, and guarded relative residual."""
    factors = lu_factor(matrix)
    state = lu_solve(factors, load)
    residual = (matrix @ state - load) / jnp.maximum(jnp.linalg.norm(load), 1e-30)
    return state, factors, scaled_gradient(matrix, residual), jnp.linalg.norm(residual)


def newton_root(residual, jacobian, guess, budget):
    """Solve a square nonlinear collocation system with backtracked damped Newton iterations."""

    def step(carry):
        """Perform one Newton step with halving backtracking line search."""
        state, res, count, norm, _ = carry
        delta = jnp.linalg.solve(jacobian(state), -res.ravel()).reshape(state.shape)

        def trial(length):
            """Evaluate residual and norm at a trial damping length."""
            candidate = state + length * delta
            cand_res = residual(candidate)
            return length, candidate, cand_res, jnp.linalg.norm(cand_res)

        _, candidate, cand_res, new_norm = jax.lax.while_loop(
            lambda row: (~jnp.isfinite(row[3]) | (row[3] >= norm)) & (row[0] > 0.5**15),
            lambda row: trial(row[0] * 0.5),
            trial(1.0),
        )
        improved = jnp.isfinite(new_norm) & (new_norm < norm)
        return (
            jnp.where(improved, candidate, state),
            jnp.where(improved, cand_res, res),
            count + 1,
            jnp.where(improved, new_norm, norm),
            improved,
        )

    res0 = residual(guess)
    state, res, steps, norm, _ = jax.lax.while_loop(
        lambda row: row[4] & (row[2] < budget) & (row[3] > 1e-11),
        step,
        (guess, res0, jnp.int32(0), jnp.linalg.norm(res0), jnp.bool_(True)),
    )
    matrix = jacobian(state)
    return state, matrix, steps, norm, scaled_gradient(matrix, res.ravel())


def root_tangents(residual, state, matrix, inputs, directions):
    """Solve batched implicit root tangents reusing the Jacobian and audit differentiated stationarity."""
    _, push_inputs = jax.linearize(lambda *args: residual(state, *args), *inputs)
    rhs = jax.vmap(lambda *d: push_inputs(*d).ravel(), in_axes=-1, out_axes=1)(*directions)
    columns = lu_solve(lu_factor(matrix), -rhs).reshape(state.shape + (rhs.shape[1],))

    def gradient(point, *args):
        """Evaluate the least-squares stationarity gradient J^T r at a primal point."""
        value, pull = jax.vjp(lambda x: residual(x, *args), point)
        return pull(value)[0]

    _, push_grad = jax.linearize(gradient, state, *inputs)
    zero_x = jnp.zeros_like(state)
    zero_inputs = tuple(jnp.zeros_like(a) for a in inputs)

    def error(column, *direction):
        """Compute the relative differentiated-stationarity residual for one tangent column."""
        load = push_grad(zero_x, *direction)
        action = push_grad(column, *zero_inputs)
        return jnp.linalg.norm(action + load) / jnp.maximum(jnp.linalg.norm(load), 1e-20)

    return columns, jnp.max(jax.vmap(error, in_axes=-1)(columns, *directions))


def causal_scan(step, initial, samples, *, valid, skipped, active=None):
    """March causal slabs sequentially until one becomes invalid or the active prefix completes."""
    count = jax.tree.leaves(samples)[0].shape[0]
    limit = count if active is None else jnp.minimum(active, count)
    records = jax.vmap(lambda sample: skipped(initial, sample))(samples)

    def body(loop):
        """Execute one causal slab update and write its outputs into the preallocated buffer."""
        index, carry, store = loop
        carry, record = step(carry, jax.tree.map(lambda leaf: leaf[index], samples))
        store = jax.tree.map(lambda buf, new: buf.at[index].set(new), store, record)
        return index + 1, carry, store

    _, carry, records = jax.lax.while_loop(
        lambda loop: (loop[0] < limit) & valid(loop[1]), body, (jnp.int32(0), initial, records)
    )
    return carry, records
