"""Kolmogorov developed-flow profiling: error split, sensitivity speedup, and GPU inner-optimizer benchmark."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import mobs  # noqa: F401
from mobs.cases.kolmogorov.model import FullProblem, pad_compact_spectrum
from mobs.cases.kolmogorov.solver import MatrixFreeBlock, effective_settings
from mobs.core.matrixfree import STATUS_CONVERGED, apply_map
from mobs.core.runtime import ROOT, execution_record, load_npz, require_backend, session, write_json
import jax
import jax.numpy as jnp


def make_scaled_lbfgs(residual_fn, *, history=10, grad_tol=1e-4, max_iters=500, dtype=jnp.float64):
    """Build a JIT-compiled pure-JAX two-loop scaled L-BFGS solver with Armijo backtracking."""
    c1 = jnp.asarray(1e-4, dtype)
    tol = jnp.asarray(grad_tol, dtype)
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)

    def solve(y0, mapping, args):
        """Run scaled L-BFGS until ||g||_inf <= grad_tol or max_iters is reached."""
        scale = mapping.astype(dtype)
        y0 = y0.astype(dtype)

        def val_and_grad(y):
            """Evaluate objective 0.5 ||r(D y)||^2 and scaled gradient D^T J^T r."""
            x = apply_map(scale, y)
            r, pull = jax.vjp(lambda v: residual_fn(v, *args), x)
            f = jnp.asarray(0.5, dtype) * jnp.vdot(r, r)
            g = apply_map(scale, pull(r)[0], transpose=True)
            return f, g

        def loss_only(y):
            """Evaluate objective 0.5 ||r(D y)||^2 without computing a VJP."""
            r = residual_fn(apply_map(scale, y), *args)
            return jnp.asarray(0.5, dtype) * jnp.vdot(r, r)

        f0, g0 = val_and_grad(y0)
        s_buf = jnp.zeros((history,) + y0.shape, dtype)
        y_buf = jnp.zeros((history,) + y0.shape, dtype)
        rho_buf = jnp.zeros((history,), dtype)
        init = (
            y0,
            f0,
            g0,
            jnp.max(jnp.abs(g0)),
            s_buf,
            y_buf,
            rho_buf,
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(0),
            jnp.int32(1),
            jnp.int32(0),
            jnp.bool_(True),
        )

        def cond(st):
            """Continue while gradient exceeds tolerance, budget remains, and step succeeded."""
            _, _, _, ginf, _, _, _, it, _, _, _, _, ok = st
            return ok & (it < max_iters) & jnp.isfinite(ginf) & (ginf > tol)

        def body(st):
            """Compute L-BFGS search direction via two-loop recursion and run Armijo line search."""
            y, f, g, _, sb, yb, rb, it, cursor, count, vjp_evals, extra_evals, _ = st
            q = g
            alphas = jnp.zeros((history,), dtype)

            def back_loop(k, carry):
                """First L-BFGS recursion pass from newest to oldest curvature pair."""
                q_cur, alpha_arr = carry
                idx = (cursor - 1 - k) % history
                valid = k < count
                a = jnp.where(valid, rb[idx] * jnp.vdot(sb[idx], q_cur), zero)
                q_cur = jnp.where(valid, q_cur - a * yb[idx], q_cur)
                alpha_arr = alpha_arr.at[k].set(a)
                return q_cur, alpha_arr

            q, alphas = jax.lax.fori_loop(0, history, back_loop, (q, alphas))
            last = (cursor - 1) % history
            yy = jnp.vdot(yb[last], yb[last])
            sy = jnp.vdot(sb[last], yb[last])
            gamma = jnp.where((count > 0) & (yy > 0), sy / jnp.maximum(yy, jnp.finfo(dtype).tiny), one)
            r = gamma * q

            def fwd_loop(k, r_cur):
                """Second L-BFGS recursion pass from oldest to newest curvature pair."""
                rev = history - 1 - k
                idx = (cursor - 1 - rev) % history
                valid = rev < count
                beta = jnp.where(valid, rb[idx] * jnp.vdot(yb[idx], r_cur), zero)
                return jnp.where(valid, r_cur + sb[idx] * (alphas[rev] - beta), r_cur)

            r = jax.lax.fori_loop(0, history, fwd_loop, r)
            direction = -r
            slope = jnp.vdot(g, direction)
            descent = jnp.isfinite(slope) & (slope < 0)
            direction = jnp.where(descent, direction, -g)
            slope = jnp.where(descent, slope, -jnp.vdot(g, g))

            def ls_cond(ls_st):
                """Backtrack until Armijo sufficient decrease holds or 12 halvings elapse."""
                _, f_new, tries = ls_st
                armijo = jnp.isfinite(f_new) & (f_new <= f + c1 * ls_st[0] * slope)
                return (~armijo) & (tries < 12)

            def ls_body(ls_st):
                """Halve step length and re-evaluate objective."""
                step_len, _, tries = ls_st
                half = step_len * jnp.asarray(0.5, dtype)
                return half, loss_only(y + half * direction), tries + 1

            f_unit, g_unit = val_and_grad(y + direction)
            unit_ok = jnp.isfinite(f_unit) & (f_unit <= f + c1 * slope)

            def backtrack(_):
                """Run Armijo backtracking after unit step rejection and evaluate gradient at accepted step."""
                half = jnp.asarray(0.5, dtype)
                step_len, _, tries = jax.lax.while_loop(
                    ls_cond, ls_body, (half, loss_only(y + half * direction), jnp.int32(1))
                )
                y_bt = y + step_len * direction
                f_bt, g_bt = val_and_grad(y_bt)
                bt_ok = jnp.isfinite(f_bt) & (f_bt <= f + c1 * step_len * slope)
                return y_bt, f_bt, g_bt, bt_ok, jnp.int32(2), tries

            y_new, f_new, g_new, accepted, add_vjp, add_loss = jax.lax.cond(
                unit_ok,
                lambda _: (y + direction, f_unit, g_unit, jnp.bool_(True), jnp.int32(1), jnp.int32(0)),
                backtrack,
                None,
            )
            s_vec = y_new - y
            y_vec = g_new - g
            sy_new = jnp.vdot(s_vec, y_vec)
            curv_ok = accepted & jnp.isfinite(sy_new) & (sy_new > jnp.asarray(1e-20, dtype))
            slot = cursor % history
            sb = jnp.where(curv_ok, sb.at[slot].set(s_vec), sb)
            yb = jnp.where(curv_ok, yb.at[slot].set(y_vec), yb)
            rb = jnp.where(curv_ok, rb.at[slot].set(one / jnp.maximum(sy_new, jnp.finfo(dtype).tiny)), rb)
            next_cursor = jnp.where(curv_ok, cursor + 1, cursor)
            next_count = jnp.where(curv_ok, jnp.minimum(count + 1, history), count)
            next_y = jnp.where(accepted, y_new, y)
            next_f = jnp.where(accepted, f_new, f)
            next_g = jnp.where(accepted, g_new, g)
            return (
                next_y,
                next_f,
                next_g,
                jnp.max(jnp.abs(next_g)),
                sb,
                yb,
                rb,
                it + 1,
                next_cursor,
                next_count,
                vjp_evals + add_vjp,
                extra_evals + add_loss,
                accepted,
            )

        y, f, _, ginf, _, _, _, it, _, _, vjp_evals, extra_evals, _ = jax.lax.while_loop(
            cond, body, init
        )
        return apply_map(scale, y), f, ginf, it, vjp_evals, extra_evals

    return jax.jit(solve)


def make_scaled_adam(residual_fn, *, grad_tol=1e-4):
    """Build a JIT-compiled pure-JAX float64 scaled Adam solver on f(y) = 0.5 ||r(D y)||^2."""
    b1, b2, eps = jnp.float64(0.9), jnp.float64(0.999), jnp.float64(1e-8)

    def solve(y0, mapping, args, lr, max_iters):
        """Run scaled Adam until ||g||_inf <= grad_tol or max_iters is reached."""
        step_size = jnp.asarray(lr, jnp.float64)
        init = (
            y0,
            jnp.zeros_like(y0),
            jnp.zeros_like(y0),
            jnp.float64(jnp.inf),
            jnp.float64(jnp.inf),
            jnp.int32(0),
        )

        def cond(st):
            """Continue while iterations remain and scaled gradient exceeds tolerance."""
            _, _, _, _, ginf, it = st
            return (it < max_iters) & (ginf > grad_tol)

        def body(st):
            """Execute one Adam step using exact float64 VJP gradients in scaled coordinates."""
            y, m, v, _, _, it = st
            x = apply_map(mapping, y)
            r, pull = jax.vjp(lambda z: residual_fn(z, *args), x)
            f = 0.5 * jnp.vdot(r, r)
            g = apply_map(mapping, pull(r)[0], transpose=True)
            ginf = jnp.max(jnp.abs(g))
            t = it + 1
            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * (g * g)
            m_hat = m / (1.0 - b1**t)
            v_hat = v / (1.0 - b2**t)
            y_next = jnp.where(ginf <= grad_tol, y, y - step_size * m_hat / (jnp.sqrt(v_hat) + eps))
            return y_next, m, v, f, ginf, t

        y, _, _, f, ginf, it = jax.lax.while_loop(cond, body, init)
        x_final = apply_map(mapping, y)

        def eval_final(_):
            """Evaluate final objective and scaled gradient at the returned iterate."""
            r_f, pull_f = jax.vjp(lambda z: residual_fn(z, *args), x_final)
            g_f = apply_map(mapping, pull_f(r_f)[0], transpose=True)
            return 0.5 * jnp.vdot(r_f, r_f), jnp.max(jnp.abs(g_f))

        f, ginf = jax.lax.cond(ginf <= grad_tol, lambda _: (f, ginf), eval_final, None)
        return x_final, f, ginf, it

    return jax.jit(solve)


def _load_developed_inlet(control_dir, op):
    """Load the t=0.98 developed-turbulence inlet and t=1.078 reference from a 9600-step ETDRK4 control."""
    with np.load(control_dir / "checkpoint.npz") as f:
        steps = (len(f["edges"]) - 1) * int(f["steps_per_block"])
        if steps != 9600:
            raise ValueError(f"Developed-flow reference requires 9600 steps, received {steps}")
        times = f["snapshot_times"]
        k = int(np.argmin(np.abs(times - 0.98)))
        np.testing.assert_allclose(times[k], 0.98, atol=1e-13, rtol=0)
        inlet = op.to_coordinates(jnp.asarray(pad_compact_spectrum(f["snapshot_spectra"][k], op.nx)))
        ref = np.asarray(
            op.to_coordinates(jnp.asarray(pad_compact_spectrum(f["snapshot_spectra"][k + 2], op.nx)))
        )
    return inlet, ref


def run_measurements(problem, protocol, inlet, reference, out):
    """Measure sensitivity speedup (reusing MatrixFreeBlock.sensitivity) and discretization-vs-stopping error split."""
    op = problem.operator
    q = jnp.array([np.log(0.5), 0.5, -0.5])
    result = {}

    # 1. Mixed-precision vs float64 first-order sensitivity speedup on 6 consecutive slabs from t=0.98
    for degree, nodes, width, tol in [(7, 8, 0.0098, 1e-7), (3, 4, 0.0049, 1e-8)]:
        base_q = dict(
            protocol["quadrature"],
            degree=degree,
            time_nodes=nodes,
            inner_gradient_tolerance=tol,
        )
        blocks = {
            "double_sequential": MatrixFreeBlock(
                problem, effective_settings(dict(base_q, krylov_precision="float64"))
            ),
            "single_sequential": MatrixFreeBlock(
                problem, effective_settings(dict(base_q, krylov_precision="float32"))
            ),
        }
        state_block = blocks["single_sequential"]
        state_fn = jax.jit(lambda init, z, p, w: state_block.solve_block(init, z, p, w))
        sens_fns = {
            label: jax.jit(
                lambda c, m, z, t, w, blk=blk: blk.sensitivity(c, m, z, q, w, t)
            )
            for label, blk in blocks.items()
        }
        w = jnp.float64(width)
        incoming = inlet
        tangent = jnp.zeros((op.dim, 3))
        rows = []
        for i in range(6):
            begin = time.perf_counter()
            st, terminal, c, _, valid = jax.block_until_ready(
                state_fn(jnp.zeros((state_block.terms, op.dim)), incoming, q, w)
            )
            if not bool(valid):
                raise RuntimeError(f"Unresolved diagnostic state: degree {degree}, slab {i}")
            row = dict(slab=i, state_seconds=time.perf_counter() - begin, variants={})
            reference_y = None
            for label in ("double_sequential", "single_sequential"):
                begin = time.perf_counter()
                y, max_rel, gn_its = jax.block_until_ready(
                    sens_fns[label](c, st["mapping"], incoming, tangent, w)
                )
                seconds = time.perf_counter() - begin
                if not np.isfinite(float(max_rel)) or float(max_rel) > blocks[label].accuracy.sensitivity:
                    raise RuntimeError(f"Unresolved sensitivity for {label}: {float(max_rel)}")
                row["variants"][label] = dict(
                    seconds=seconds,
                    maximum_audit=float(max_rel),
                    gn_iterations_total=int(gn_its),
                )
                if label == "double_sequential":
                    reference_y = y
                else:
                    row["variants"][label]["relative_to_double"] = float(
                        jnp.linalg.norm(y - reference_y) / jnp.linalg.norm(reference_y)
                    )
            rows.append(row)
            incoming = terminal
            tangent = tangent + jnp.moveaxis(reference_y, 0, -1).sum(axis=0)
        result[f"sensitivity_degree{degree}"] = dict(
            rows=rows,
            warm_mean_seconds={
                label: float(np.mean([r["variants"][label]["seconds"] for r in rows[1:]]))
                for label in rows[0]["variants"]
            },
        )
        write_json(out / "measurements.json", result)

    # 2. Discretization vs inner-stopping error split on [0.98, 1.078]
    for degree, nodes, slabs in [(7, 8, 10), (3, 4, 20)]:
        fields, records = {}, {}
        for tol in (1e-4, 1e-9):
            settings = effective_settings(
                dict(
                    protocol["quadrature"],
                    degree=degree,
                    time_nodes=nodes,
                    inner_gradient_tolerance=tol,
                    max_inner_defect=1.0,
                )
            )
            block = MatrixFreeBlock(problem, settings)
            fn = jax.jit(lambda init, z, p, w: block.solve_block(init, z, p, w))
            incoming = inlet
            statuses, work = [], []
            for _ in range(slabs):
                st, incoming, _, _, valid = jax.block_until_ready(
                    fn(jnp.zeros((block.terms, op.dim)), incoming, q, jnp.float64(0.098 / slabs))
                )
                if not bool(valid):
                    raise RuntimeError(f"Unresolved error-split state: degree {degree}, tol {tol}")
                statuses.append(int(st["status"]))
                work.append(int(st["trials"]))
            fields[tol] = np.asarray(incoming)
            records[str(tol)] = dict(statuses=statuses, updates=work)
        scale = np.linalg.norm(reference)
        result[f"error_split_degree{degree}"] = dict(
            discretization=float(np.linalg.norm(fields[1e-9] - reference) / scale),
            stopping=float(np.linalg.norm(fields[1e-4] - fields[1e-9]) / scale),
            records=records,
        )
    write_json(out / "measurements.json", result)
    return result


def run_optimizer_benchmark(problem, protocol, inlet, out):
    """Run the like-for-like GPU inner optimizer comparison (GN vs scaled L-BFGS vs scaled Adam)."""
    op = problem.operator
    q = jnp.array([np.log(0.5), 0.5, -0.5])
    configs = [
        ("default_dt4_N4_400slabs", 3, 4, 0.0049, 5, True),
        ("oversampled_dt8_N16_200slabs", 7, 16, 0.0098, 3, False),
    ]
    benchmark = {}
    for label, degree, nodes, width, n_slabs, include_lbfgs_f32 in configs:
        w = jnp.float64(width)
        base_q = dict(
            protocol["quadrature"],
            degree=degree,
            time_nodes=nodes,
            inner_gradient_tolerance=1e-4,
            max_inner_defect=1.0,
            inner_maxiter=50,
        )
        blk_f32 = MatrixFreeBlock(problem, effective_settings(dict(base_q, krylov_precision="float32")))
        blk_f64 = MatrixFreeBlock(problem, effective_settings(dict(base_q, krylov_precision="float64")))
        x0 = blk_f32.unknowns(jnp.zeros((blk_f32.terms, op.dim)))

        # Advance across n_slabs + 1 slabs (slab 0 warms JITs, slabs 1..n_slabs timed)
        inlets, mappings = [], []
        cur = inlet
        for _ in range(n_slabs + 1):
            inlets.append(cur)
            args = (cur, q, w)
            m = jax.block_until_ready(blk_f32.optimizer.conditioning(x0, args))
            mappings.append(m)
            st, cur, _, _, _ = jax.block_until_ready(
                blk_f32.solve_block(jnp.zeros((blk_f32.terms, op.dim)), cur, q, w, mapping=m)
            )

        section = {}
        # Gauss-Newton float32 and float64 Krylov
        for name, blk in (("GN_f32_krylov", blk_f32), ("GN_f64_krylov", blk_f64)):
            fn = jax.jit(
                lambda z, m, b=blk: b.optimizer.advance(
                    b.optimizer.start_cached(x0, (z, q, w), m), jnp.int32(b.cfg.max_steps), (z, q, w)
                )
            )
            rows = []
            for idx in range(n_slabs + 1):
                t0 = time.perf_counter()
                st = jax.block_until_ready(fn(inlets[idx], mappings[idx]))
                ms = (time.perf_counter() - t0) * 1e3
                if idx == 0:
                    continue
                updates = int(st["trials"])
                cg_iters = int(st["linear_iterations"])
                f64_vjp = int(st["evaluations"])
                k_jvp = cg_iters + updates
                defect = float(blk.defect(st["x"], inlets[idx], q, w))
                rows.append(
                    dict(
                        ms=ms,
                        updates=updates,
                        accepted=updates,
                        cg_iters=cg_iters,
                        f64_vjp=f64_vjp,
                        krylov_jvp=k_jvp,
                        krylov_vjp=k_jvp,
                        total_deriv_passes=f64_vjp + 2 * k_jvp,
                        loss=float(st["f"]),
                        grad_inf=float(st["gradient"]),
                        defect=defect,
                        converged=bool(int(st["status"]) == STATUS_CONVERGED),
                    )
                )
            section[name] = rows

        # Scaled L-BFGS (f64 m=10, f64 m=20, and optionally f32 m=10)
        lbfgs_specs = [("LBFGS_f64_m10", 10, jnp.float64), ("LBFGS_f64_m20", 20, jnp.float64)]
        if include_lbfgs_f32:
            lbfgs_specs.append(("LBFGS_f32_m10", 10, jnp.float32))
        for name, hist, dtype in lbfgs_specs:
            res_fn = blk_f32.krylov_residual if dtype == jnp.float32 else blk_f64.residual
            solver = make_scaled_lbfgs(res_fn, history=hist, grad_tol=1e-4, dtype=dtype)
            rows = []
            for idx in range(n_slabs + 1):
                args_d = (
                    (inlets[idx].astype(dtype), q.astype(dtype), w.astype(dtype))
                    if dtype == jnp.float32
                    else (inlets[idx], q, w)
                )
                if idx == 0:
                    jax.block_until_ready(solver(x0, mappings[idx], args_d))
                    continue
                t0 = time.perf_counter()
                x_sol, _, _, iters, vjp_evals, extra_loss = jax.block_until_ready(
                    solver(x0, mappings[idx], args_d)
                )
                ms = (time.perf_counter() - t0) * 1e3
                x64 = x_sol.astype(jnp.float64)
                r64, pull64 = jax.vjp(lambda v: blk_f64.residual(v, inlets[idx], q, w), x64)
                loss64 = float(0.5 * jnp.vdot(r64, r64))
                ginf64 = float(jnp.max(jnp.abs(apply_map(mappings[idx], pull64(r64)[0], transpose=True))))
                defect64 = float(blk_f64.defect(x64, inlets[idx], q, w))
                rows.append(
                    dict(
                        ms=ms,
                        iters=int(iters),
                        vjp_evals=int(vjp_evals),
                        extra_loss_evals=int(extra_loss),
                        loss=loss64,
                        grad_inf=ginf64,
                        defect=defect64,
                        converged=bool(ginf64 <= 1e-4),
                    )
                )
            section[name] = rows

        # Scaled Adam f64 on slab 1 for lr in {0.001, 0.003, 0.01}
        adam_solver = make_scaled_adam(blk_f64.residual, grad_tol=1e-4)
        args1 = (inlets[1], q, w)
        jax.block_until_ready(adam_solver(x0, mappings[1], args1, jnp.float64(0.001), jnp.int32(2)))
        for lr in (0.001, 0.003, 0.01):
            t0 = time.perf_counter()
            x_sol, f_val, g_inf, iters = jax.block_until_ready(
                adam_solver(x0, mappings[1], args1, jnp.float64(lr), jnp.int32(3000))
            )
            ms = (time.perf_counter() - t0) * 1e3
            defect64 = float(blk_f64.defect(x_sol, inlets[1], q, w))
            section[f"Adam_f64_lr{lr}"] = [
                dict(
                    ms=ms,
                    iters=int(iters),
                    vjp_evals=int(iters),
                    loss=float(f_val),
                    grad_inf=float(g_inf),
                    defect=defect64,
                    converged=bool(float(g_inf) <= 1e-4),
                )
            ]

        benchmark[label] = section
        write_json(out / "optimizer_benchmark.json", benchmark)
    return benchmark


def main():
    """CLI entry point reproducing Kolmogorov measurements.json and optimizer_benchmark.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("all", "measurements", "optimizers"), default="all")
    args = parser.parse_args()
    protocol_path = ROOT / "configs/kolmogorov/inverse.json"
    protocol = json.loads(protocol_path.read_text())
    with session(args.output, protocol=protocol_path) as out:
        require_backend("gpu")
        payload, _, _ = load_npz(protocol["sensor_data"], protocol["sensor_sha256"])
        problem = FullProblem(payload, protocol)
        inlet, reference = _load_developed_inlet(args.control.resolve(), problem.operator)
        if args.mode in ("all", "measurements"):
            run_measurements(problem, protocol, inlet, reference, out)
        if args.mode in ("all", "optimizers"):
            run_optimizer_benchmark(problem, protocol, inlet, out)
        write_json(out / "execution.json", execution_record())
        write_json(out / "run_status.json", dict(status="completed"))


if __name__ == "__main__":
    main()
