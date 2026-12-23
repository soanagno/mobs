"""Matrix-free Gauss-Newton and mixed-precision first-order implicit sensitivities via AD products."""

from dataclasses import dataclass
import jax
import jax.numpy as jnp

STATUS_RUNNING = 0
STATUS_CONVERGED = 1
STATUS_DEFECT_FAILED = 2
STATUS_FAILED = 3


@dataclass(frozen=True)
class MatrixFreeSettings:
    """Configuration for matrix-free Gauss-Newton iterations, CG solves, and block-Cholesky scaling."""

    max_steps: int = 500
    gradient_tolerance: float = 1e-08
    linear_tolerance: float = 1e-05
    linear_maxiter: int = 128
    scaling_probes: int = 32
    scaling_jitter: float = 1e-06
    scaling_floor: float = 1e-24
    seed: int = 20261106
    adaptive_linear: bool = True
    forcing_maximum: float = 0.1
    slow_ratio: float = 0.8
    slow_limit: int = 3
    linear_failure_limit: int = 8


def _single(value):
    """Cast floating-point JAX arrays to float32 while leaving non-floating values unchanged."""
    value = jnp.asarray(value)
    return value.astype(jnp.float32) if jnp.issubdtype(value.dtype, jnp.floating) else value


def apply_map(mapping, value, *, transpose=False):
    """Apply block-diagonal scaling factors D (or D^T when transpose=True) to a reshaped state array."""
    matrix = value.reshape(mapping.shape[1], -1)
    result = (
        jnp.einsum("kij,ik->jk", mapping, matrix)
        if transpose
        else jnp.einsum("kij,jk->ik", mapping, matrix)
    )
    return result.reshape(value.shape)


def conjugate_gradient(product, rhs, tolerance, maxiter):
    """Solve a symmetric positive-definite linear system using unit-RHS CG with residual verification."""
    tiny = jnp.finfo(rhs.dtype).tiny
    magnitude = jnp.linalg.norm(rhs)
    unit = rhs / jnp.maximum(magnitude, tiny)
    initial = (
        jnp.zeros_like(rhs),
        unit,
        unit,
        jnp.vdot(unit, unit),
        jnp.int32(0),
        jnp.bool_(True),
    )

    def active(st):
        """Return whether CG should continue iterating."""
        return (st[4] < maxiter) & (st[3] > tolerance**2) & st[5]

    def step(st):
        """Execute one conjugate-gradient iteration with positive-curvature guard."""
        x, r, p, rr, count, valid = st
        ap = product(p)
        pap = jnp.vdot(p, ap)
        good = jnp.isfinite(pap) & (pap > 0)
        alpha = jnp.where(good, rr / jnp.maximum(pap, tiny), 0.0)
        x = x + alpha * p
        r = r - alpha * ap
        next_rr = jnp.vdot(r, r)
        p = r + next_rr / jnp.maximum(rr, tiny) * p
        return (x, r, p, next_rr, count + 1, valid & good & jnp.isfinite(next_rr))

    x, _, _, _, count, valid = jax.lax.while_loop(active, step, initial)
    solution = magnitude * x
    error = jnp.linalg.norm(product(solution) - rhs) / jnp.maximum(magnitude, tiny)
    return solution, jnp.where(valid, error, jnp.inf), count


class MatrixFreeGaussNewton:
    """Matrix-free Gauss-Newton solver with Rademacher block-Cholesky scaling and optional float32 Krylov products."""

    def __init__(
        self,
        residual,
        settings=MatrixFreeSettings(),
        *,
        quality=None,
        quality_tolerance=float("inf"),
        krylov_residual=None,
    ):
        """Initialize the solver and JIT-compile its start, advance, and conditioning entry points."""
        self.residual = residual
        self.settings = settings
        self.krylov_residual = krylov_residual
        self.quality = quality
        self.quality_tolerance = quality_tolerance
        self.start = jax.jit(self._start)
        self.start_cached = jax.jit(self._start_cached)
        self.advance = jax.jit(self._advance)
        self.conditioning = jax.jit(self._conditioning)

    def _conditioning_from_vjp(self, x, r_shape, pull):
        """Estimate block-diagonal Gauss-Newton scaling D from signed Rademacher residual VJP probes."""
        cfg = self.settings
        d = x.shape[0] if x.ndim == 2 and x.shape[0] <= 32 else 1
        groups = x.size // d

        def probe(i, total):
            """Accumulate one Rademacher VJP outer-product sample into the block Gram matrix."""
            key = jax.random.fold_in(jax.random.key(cfg.seed), i)
            signed = jax.random.rademacher(key, r_shape, dtype=x.dtype)
            sample = pull(signed)[0].reshape(d, groups)
            return total + jnp.einsum("ik,jk->kij", sample, sample)

        probes = max(cfg.scaling_probes, 8 * d)
        gram = jax.lax.fori_loop(0, probes, probe, jnp.zeros((groups, d, d), x.dtype)) / probes
        diagonal = jnp.max(jnp.diagonal(gram, axis1=1, axis2=2), axis=1)
        floor = jnp.maximum(jnp.max(diagonal) * cfg.scaling_floor, 1e-30)
        regularized = gram + cfg.scaling_jitter * jnp.maximum(diagonal, floor)[
            :, None, None
        ] * jnp.eye(d, dtype=x.dtype)
        factor = jnp.linalg.cholesky(regularized)
        identity = jnp.broadcast_to(jnp.eye(d, dtype=x.dtype), factor.shape)
        return jax.lax.linalg.triangular_solve(
            jnp.swapaxes(factor, -1, -2), identity, left_side=True, lower=False
        )

    def _conditioning(self, x, args):
        """Compute block-diagonal scaling D at point x for the given residual arguments."""
        r, pull = jax.vjp(lambda v: self.residual(v, *args), x)
        return self._conditioning_from_vjp(x, r.shape, pull)

    def _converged(self, x, gradient, args):
        """Check gradient convergence and short-circuit the quality audit behind lax.cond when gradient fails."""
        ok = gradient <= self.settings.gradient_tolerance
        if self.quality is None:
            return jnp.where(ok, STATUS_CONVERGED, STATUS_RUNNING), jnp.float64(0.0)
        val = jax.lax.cond(
            ok,
            lambda _: jnp.asarray(self.quality(x, *args), jnp.float64),
            lambda _: jnp.float64(jnp.inf),
            None,
        )
        quality_ok = jnp.isfinite(val) & (val <= self.quality_tolerance)
        status = jnp.where(
            ok,
            jnp.where(quality_ok, STATUS_CONVERGED, STATUS_DEFECT_FAILED),
            STATUS_RUNNING,
        )
        return status, val

    def _state(self, x, args, mapping, *, cached_vjp=None):
        """Assemble the initial optimizer state dictionary from a primal point and block scaling."""
        r, pull = (
            jax.vjp(lambda v: self.residual(v, *args), x) if cached_vjp is None else cached_vjp
        )
        g = pull(r)[0]
        gradient = jnp.max(jnp.abs(apply_map(mapping, g, transpose=True)))
        conv_status, qval = self._converged(x, gradient, args)
        status = jnp.where(
            conv_status != STATUS_RUNNING,
            conv_status,
            jnp.where(~jnp.isfinite(gradient), STATUS_FAILED, STATUS_RUNNING),
        )
        return dict(
            x=x,
            g=g,
            f=0.5 * jnp.vdot(r, r),
            gradient=gradient,
            quality=qval,
            mapping=mapping,
            trials=jnp.int32(0),
            linear_iterations=jnp.int32(0),
            linear_failures=jnp.int32(0),
            evaluations=jnp.int32(1),
            slow=jnp.int32(0),
            status=status,
        )

    def _start(self, x, args):
        """Compute fresh block-Cholesky scaling and initialize optimizer state in a single VJP pass."""
        r, pull = jax.vjp(lambda v: self.residual(v, *args), x)
        mapping = self._conditioning_from_vjp(x, r.shape, pull)
        return self._state(x, args, mapping, cached_vjp=(r, pull))

    def _start_cached(self, x, args, mapping):
        """Initialize optimizer state reusing a cached block-Cholesky scaling matrix."""
        return self._state(x, args, mapping)

    @staticmethod
    def empty_mapping(x):
        """Allocate a zero-filled array matching the block-Cholesky scaling shape for state x."""
        d = x.shape[0] if x.ndim == 2 and x.shape[0] <= 32 else 1
        return jnp.zeros((x.size // d, d, d), x.dtype)

    def _advance(self, state, until, args):
        """Run matrix-free Gauss-Newton updates until convergence, failure, or the trial limit."""
        cfg = self.settings

        def active(st):
            """Return whether the outer Gauss-Newton loop should take another step."""
            return (
                (st["status"] == STATUS_RUNNING)
                & (st["trials"] < until)
                & (st["trials"] < cfg.max_steps)
            )

        def iteration(st):
            """Compute one Krylov Gauss-Newton step and accept it if objective or scaled gradient decreases."""
            mapping = st["mapping"]
            low = lambda value: value
            linear = lambda x: self.residual(x, *args)
            if self.krylov_residual is not None:
                low = _single
                low_args = jax.tree_util.tree_map(_single, args)
                linear = lambda x: self.krylov_residual(x, *low_args)
            base, scaling = low(st["x"]), low(mapping)
            _, push = jax.linearize(linear, base)
            pull = jax.linear_transpose(push, jnp.zeros_like(base))

            def normal(y):
                """Apply the scaled Gauss-Newton normal operator D^T J^T J D."""
                v = apply_map(scaling, y)
                return apply_map(scaling, pull(push(v))[0], transpose=True)

            rhs = -apply_map(mapping, st["g"], transpose=True)
            target = (
                jnp.maximum(
                    cfg.linear_tolerance,
                    cfg.forcing_maximum * 0.1 ** jnp.minimum(st["slow"], cfg.slow_limit),
                )
                if cfg.adaptive_linear
                else jnp.float64(cfg.linear_tolerance)
            )
            y, error, its = conjugate_gradient(normal, low(rhs), target / 3, cfg.linear_maxiter)
            y, error = y.astype(rhs.dtype), error.astype(jnp.float64)
            direction = apply_map(mapping, y)
            slope = jnp.vdot(st["g"], direction)
            valid = jnp.isfinite(error) & (error <= target) & jnp.all(jnp.isfinite(direction))

            def take_step(_):
                """Evaluate the full float64 residual and gradient at the candidate step."""
                x1 = st["x"] + direction
                r1, pull1 = jax.vjp(lambda v: self.residual(v, *args), x1)
                f1 = 0.5 * jnp.vdot(r1, r1)
                g1 = pull1(r1)[0]
                grad1 = jnp.max(jnp.abs(apply_map(mapping, g1, transpose=True)))
                ok = (
                    jnp.isfinite(f1)
                    & jnp.isfinite(grad1)
                    & ((f1 <= st["f"]) | (grad1 < st["gradient"]))
                )
                return jax.lax.cond(
                    ok,
                    lambda _: (x1, f1, g1, grad1, jnp.int32(1)),
                    lambda _: (st["x"], st["f"], st["g"], st["gradient"], jnp.int32(1)),
                    None,
                )

            def skip_step(_):
                """Preserve the current iterate when the linear solve fails or is not a descent direction."""
                return st["x"], st["f"], st["g"], st["gradient"], jnp.int32(0)

            x, f, g, gradient, calls = jax.lax.cond(valid & (slope < 0), take_step, skip_step, None)
            slow = jnp.where(gradient > cfg.slow_ratio * st["gradient"], st["slow"] + 1, 0)
            failures = st["linear_failures"] + (~valid).astype(jnp.int32)
            conv_status, qval = self._converged(x, gradient, args)
            status = jnp.where(
                conv_status != STATUS_RUNNING,
                conv_status,
                jnp.where(
                    ~jnp.isfinite(gradient) | (failures >= cfg.linear_failure_limit),
                    STATUS_FAILED,
                    STATUS_RUNNING,
                ),
            )
            return dict(
                st,
                x=x,
                g=g,
                f=f,
                gradient=gradient,
                quality=qval,
                trials=st["trials"] + 1,
                linear_iterations=st["linear_iterations"] + its,
                linear_failures=failures,
                evaluations=st["evaluations"] + calls,
                slow=slow,
                status=status,
            )

        return jax.lax.while_loop(active, iteration, state)


def residual_columns(
    residual,
    state,
    args,
    rhs,
    mapping,
    *,
    tolerance=1e-07,
    maxiter=256,
    linear_margin=100.0,
    krylov_residual=None,
    refinements=4,
    single_reduction=5e-05,
    initial=None,
    jvp=None,
):
    """Solve J y_k = rhs[k] via mixed-precision Gauss-Newton CG with float64 iterative refinement."""
    if jvp is None:
        _, jvp = jax.linearize(lambda x: residual(x, *args), state)

    if krylov_residual is None:
        low = lambda value: value
        push_k = jvp
        cotangent_dtype = rhs.dtype
        scaling = mapping
    else:
        low = _single
        low_args = jax.tree_util.tree_map(_single, args)
        primal_k, push_k = jax.linearize(
            lambda x: krylov_residual(x, *low_args), _single(state)
        )
        cotangent_dtype = primal_k.dtype
        scaling = _single(mapping)
    pull_k = jax.linear_transpose(push_k, jnp.zeros_like(low(state)))

    def gn_product(y):
        """Apply the scaled normal matrix D^T J^T J D in the Krylov precision."""
        v = apply_map(scaling, y)
        return apply_map(scaling, pull_k(push_k(v))[0], transpose=True)

    denominator = jnp.maximum(jax.vmap(jnp.linalg.norm)(rhs), 1e-12)
    strict = tolerance / linear_margin
    floor_red = single_reduction if krylov_residual is not None else strict
    rounds = 1 + refinements
    has_warm = initial is not None

    def solve_col(x0, b, scale):
        """Solve one right-hand-side column with optional warm start and iterative float64 refinement."""
        if has_warm:
            x0 = x0.astype(state.dtype)
            has_init = jnp.linalg.norm(x0) > 0.0
            rem0 = jax.lax.cond(has_init, lambda _: b - jvp(x0), lambda _: b, None)
            n_rem0 = jnp.linalg.norm(rem0)
            use = has_init & jnp.isfinite(n_rem0) & (n_rem0 < jnp.linalg.norm(b))
            phys0 = jnp.where(use, x0, jnp.zeros_like(state))
            rem0 = jnp.where(use, rem0, b)
        else:
            phys0 = jnp.zeros_like(state)
            rem0 = b
        rel0 = jnp.linalg.norm(rem0) / scale

        def cond(st):
            """Continue refinement rounds while making progress and residual exceeds tolerance."""
            _, _, rel, r_it, _, progress = st
            return progress & (r_it < rounds) & jnp.isfinite(rel) & (rel > tolerance)

        def body(st):
            """Compute one Krylov normal-equation correction and verify decrease in float64."""
            phys, rem, rel, r_it, tot_it, _ = st
            rem_norm = jnp.maximum(jnp.linalg.norm(rem), 1e-300)
            goal = apply_map(
                scaling, pull_k((rem / rem_norm).astype(cotangent_dtype))[0], transpose=True
            )
            red = jnp.clip(0.5 * strict / jnp.maximum(rel, 1e-300), floor_red, 0.5)
            corr_y, _, its = conjugate_gradient(gn_product, goal, red, maxiter)
            corr = jnp.where(
                jnp.all(jnp.isfinite(corr_y)),
                rem_norm * apply_map(mapping, corr_y.astype(state.dtype)),
                jnp.zeros_like(state),
            )
            trial = phys + corr
            trial_rem = b - jvp(trial)
            trial_rel = jnp.linalg.norm(trial_rem) / scale
            better = jnp.isfinite(trial_rel) & (trial_rel < rel)
            return (
                jnp.where(better, trial, phys),
                jnp.where(better, trial_rem, rem),
                jnp.where(better, trial_rel, rel),
                r_it + 1,
                tot_it + its,
                better,
            )

        return jax.lax.while_loop(
            cond, body, (phys0, rem0, rel0, jnp.int32(0), jnp.int32(0), jnp.bool_(True))
        )

    init_arr = initial if has_warm else jnp.zeros((rhs.shape[0],) + state.shape, state.dtype)
    physical, _, relative, _, gn_iterations, _ = jax.lax.map(
        lambda a: solve_col(*a), (init_arr, rhs, denominator)
    )
    work = dict(gn_iterations=gn_iterations)
    return physical, relative, work
