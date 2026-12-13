"""Outer trust-region Gauss-Newton optimizer, StateOracle lifecycle, staging, and linearized uncertainties."""

import json
import time
import numpy as np
from mobs.core.runtime import ROOT, jsonl, write_json

_FALLBACK_SHARED = {
    "outer": {
        "method": "Trust-region Gauss-Newton on least-squares data loss with audited sensitivities",
        "maxiter": 40,
        "max_calls": 400,
        "radius_initial": 0.25,
        "radius_maximum": 4.0,
        "radius_grow": 2.0,
        "radius_shrink": 0.25,
        "max_rejections": 5,
        "sufficient_decrease": 0.0001,
        "expand_ratio": 0.75,
        "shrink_ratio": 0.25,
        "step_tolerance": 1e-12,
        "loss_change_tolerance": 1e-12,
    },
    "noisy": {
        "gradient_tolerance": 1e-06,
        "step_tolerance": 1e-06,
        "loss_change_tolerance": 1e-08,
    },
}
_CONFIG_PATH = ROOT / "configs/outer.json"
_SHARED = json.loads(_CONFIG_PATH.read_text()) if _CONFIG_PATH.is_file() else _FALLBACK_SHARED
OUTER_DEFAULTS = _SHARED["outer"]
NOISY_OVERRIDES = _SHARED["noisy"]


class UnresolvedTrial(RuntimeError):
    """Raised when an outer candidate fails admissibility bounds or inner state/sensitivity gates."""


def configure_outer(overrides=None, *, noisy=False):
    """Merge shared outer defaults, explicit overrides, and noisy stopping criteria."""
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - {"maxiter", "max_calls"})
    if unknown:
        raise ValueError("Unsupported outer settings: " + ", ".join(unknown))
    result = dict(OUTER_DEFAULTS)
    result.update(overrides)
    if noisy:
        result.update(NOISY_OVERRIDES)
    return result


def gradient_targets(protocol, count, *, noisy=False):
    """Return one explicit outer gradient tolerance per fitting stage."""
    if noisy:
        return [NOISY_OVERRIDES["gradient_tolerance"]] * count
    targets = protocol["stage_gradient_tolerances"]
    if len(targets) != count or any(target is None for target in targets):
        raise ValueError("One explicit gradient target is required per stage")
    return list(targets)


class StateOracle:
    """Base interface shared by every PDE state and sensitivity generator."""

    parameter_dtype = np.float64

    def __init__(self, out=None, event=None):
        """Initialize oracle caching, call counters, and optional event logging."""
        self.out = out
        self.event = event
        self.cache = None
        self.accepted = None
        self.forward_calls = 0
        self.sensitivity_calls = 0
        self.events = []

    def stage(self, out=None):
        """Reset per-stage caches and counters while retaining compiled executables and warm starts."""
        self.out = out
        self.cache = None
        self.accepted = None
        self.forward_calls = 0
        self.sensitivity_calls = 0
        self.events = []

    def details(self, state):
        """Return optional case-specific metadata to log alongside each oracle evaluation."""
        return {}

    def solve(self, q, sensitivities):
        """Compute the resolved PDE state and observation residual (plus Jacobian if sensitivities=True)."""
        raise NotImplementedError

    def evaluate(self, q, sensitivities=False):
        """Evaluate or retrieve cached state and optional Gauss-Newton curvature at parameter offsets q."""
        q = np.asarray(q, dtype=self.parameter_dtype)
        row = dict(phase="linearize" if sensitivities else "value", q=q.tolist(), success=False)
        began = time.perf_counter()
        try:
            if q.ndim != 1 or not q.size or not np.isfinite(q).all():
                raise UnresolvedTrial("Invalid PDE parameter offsets")
            state = self.cache
            fresh = state is None or not np.array_equal(q, state["q"])
            if fresh or (sensitivities and "jacobian" not in state):
                state = dict(self.solve(q, sensitivities), q=q.copy())
                self.forward_calls += 1
                if sensitivities:
                    residual = np.asarray(state["residual"], self.parameter_dtype).ravel()
                    jacobian = np.asarray(state["jacobian"], self.parameter_dtype)
                    expected = (residual.size, q.size)
                    if jacobian.shape != expected:
                        raise ValueError(
                            f"Expected observation Jacobian shape {expected}, got {jacobian.shape}"
                        )
                    if not (np.isfinite(residual).all() and np.isfinite(jacobian).all()):
                        raise UnresolvedTrial("Nonfinite observation residual or sensitivity")
                    state.update(
                        residual=residual,
                        jacobian=jacobian,
                        value=0.5 * float(residual @ residual),
                        gradient=jacobian.T @ residual,
                        curvature=jacobian.T @ jacobian,
                    )
                    self.sensitivity_calls += 1
                state["value"] = float(state["value"])
                if not np.isfinite(state["value"]):
                    raise UnresolvedTrial("Nonfinite observation objective")
                self.cache = state
            row.update(
                success=True,
                loss=state["value"],
                gradient=state["gradient"].tolist() if "gradient" in state else None,
                sensitivity_relative=state.get("sensitivity_relative"),
                **self.details(state),
            )
            return state
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            row["seconds"] = time.perf_counter() - began
            self.events.append(row)
            if self.event is not None:
                self.event(row)
            if self.out is not None:
                with (self.out / "oracle_calls.jsonl").open("a") as file:
                    file.write(json.dumps(row) + "\n")

    def value(self, q):
        """Evaluate the scalar least-squares data loss at offsets q."""
        return self.evaluate(q)["value"]

    def linearize(self, q):
        """Evaluate loss, gradient, and Gauss-Newton curvature at offsets q."""
        state = self.evaluate(q, True)
        return state["value"], state["gradient"].copy(), state["curvature"].copy()

    def accept(self, q):
        """Promote the resolved cached state at offsets q to the retained accepted iterate."""
        if self.cache is None or not np.array_equal(q, self.cache["q"]):
            raise ValueError("Only a resolved current iterate may be accepted")
        self.accepted = self.cache

    def require_accepted(self, q, message="Export requires the final accepted state"):
        """Return the retained accepted state, verifying it matches the requested offsets q."""
        if self.accepted is None or not np.array_equal(q, self.accepted["q"]):
            raise RuntimeError(message)
        return self.accepted

    @staticmethod
    def compile_modes(fn):
        """JIT-compile a trajectory function separately for sensitivities=(False, True)."""
        import jax

        return {flag: jax.jit(lambda *args, flag=flag: fn(*args, flag)) for flag in (False, True)}


def newton_step(gradient, curvature, radius):
    """Solve the quadratic trust-region subproblem min g.s + 0.5 s.H.s subject to ||s|| <= radius."""
    values, vectors = np.linalg.eigh(0.5 * (curvature + curvature.T))
    projected = vectors.T @ gradient
    if not (np.isfinite(values).all() and np.isfinite(projected).all() and np.any(projected)):
        return None
    floor = max(0.0, -values.min())
    length = lambda shift: np.linalg.norm(projected / (values + shift))
    shift = 0.0
    if floor > 0 or values.min() <= 1e-14 * max(values.max(), 1e-300) or length(0.0) > radius:
        low = floor + 1e-14 * max(values.max(), np.linalg.norm(gradient) / radius, 1e-300)
        high = floor + np.linalg.norm(gradient) / radius
        if length(low) <= radius:
            shift = low
        else:
            for _ in range(200):
                shift = np.sqrt(low * high)
                low, high = (shift, high) if length(shift) > radius else (low, shift)
            shift = high
    step = -vectors @ (projected / (values + shift))
    predicted = -(gradient @ step + 0.5 * step @ curvature @ step)
    if not np.isfinite(step).all() or not predicted > 0:
        return None
    return step, float(predicted)


def standard_errors(curvature, loss, values):
    """Compute linearized parameter standard errors and estimated noise SD from a converged fit."""
    curvature = np.asarray(curvature, float)
    freedom = int(values) - len(curvature)
    if freedom <= 0 or not loss >= 0:
        raise ValueError("Need more fitted values than parameters and a nonnegative loss")
    covariance = 2.0 * float(loss) / freedom * np.linalg.inv(curvature)
    deviation = float(np.sqrt(2.0 * float(loss) * int(values) / freedom))
    return np.sqrt(np.diag(covariance)), deviation


def minimize(oracle, settings, gradient_tolerance, callback=None, event=None, *, initial_q):
    """Minimize the least-squares observation loss 0.5 ||r(q)||^2 via trust-region Gauss-Newton."""
    settings = {**OUTER_DEFAULTS, **settings}
    dtype = getattr(oracle, "parameter_dtype", np.float64)
    q = np.asarray(initial_q, dtype=dtype).copy()
    if q.ndim != 1 or not q.size or not np.isfinite(q).all():
        raise ValueError("initial_q must be a nonempty vector of finite offsets")
    radius, largest = float(settings["radius_initial"]), float(settings["radius_maximum"])
    grow, shrink = float(settings["radius_grow"]), float(settings["radius_shrink"])
    if not (0 < radius <= largest and grow > 1 and 0 < shrink < 1):
        raise ValueError("Need 0 < radius_initial <= radius_maximum, grow > 1, 0 < shrink < 1")
    calls = {"linearize": 0}
    rejected = []

    def evaluate(point):
        """Invoke oracle.linearize within the evaluation budget and record unresolved trials."""
        if settings["max_calls"] is not None and calls["linearize"] >= settings["max_calls"]:
            raise StopIteration
        calls["linearize"] += 1
        try:
            value, gradient, curvature = oracle.linearize(point)
            value = float(value)
            gradient = np.asarray(gradient, dtype)
            curvature = np.asarray(curvature, dtype)
            if not (
                np.isfinite(value) and np.isfinite(gradient).all() and np.isfinite(curvature).all()
            ):
                raise UnresolvedTrial("nonfinite loss, gradient or curvature")
            return value, gradient, curvature
        except UnresolvedTrial as error:
            rejected.append(dict(offsets=point.tolist(), reason=str(error)))
            raise

    def converged(gradient):
        """Check whether the infinity norm of the outer gradient meets the tolerance."""
        return bool(
            gradient_tolerance is not None and np.max(np.abs(gradient)) <= gradient_tolerance
        )

    value, gradient, curvature = evaluate(q)
    scale_loss = max(abs(value), 1e-30)
    history = []
    if callback is not None:
        callback(q, value, gradient, 0)
    stop = "iteration_budget"
    for iteration in range(settings["maxiter"]):
        if converged(gradient):
            break
        found = budget = False
        for trial in range(settings["max_rejections"]):
            proposal = newton_step(gradient, curvature, radius)
            record = dict(iteration=iteration + 1, trial=trial + 1, radius=radius)
            ratio = -np.inf
            if proposal is None:
                record.update(rejection="no descent step", accepted=False)
            else:
                step, predicted = proposal
                if (
                    trial == 0
                    and np.max(np.abs(step)) <= settings["step_tolerance"]
                    and predicted <= settings["loss_change_tolerance"] * scale_loss
                ):
                    stop = "stagnation"
                    break
                candidate = q + step
                record.update(offsets=candidate.tolist(), predicted_decrease=predicted)
                try:
                    trial_value, trial_gradient, trial_curvature = evaluate(candidate)
                    ratio = (value - trial_value) / predicted
                    record.update(trial_loss=trial_value, decrease_ratio=ratio)
                    found = bool(ratio >= settings["sufficient_decrease"])
                except UnresolvedTrial as error:
                    record["rejection"] = str(error)
                except StopIteration:
                    budget = True
                    record["rejection"] = "evaluation budget"
                record["accepted"] = found
            if event is not None:
                event(record)
            if budget:
                break
            if found:
                on_boundary = np.linalg.norm(step) >= 0.99 * radius
                if ratio >= settings["expand_ratio"] and on_boundary:
                    radius = min(largest, radius * grow)
                elif ratio < settings["shrink_ratio"]:
                    radius *= shrink
                break
            radius = shrink * (radius if proposal is None else min(radius, np.linalg.norm(step)))
        if stop == "stagnation":
            break
        if not found:
            stop = "evaluation_budget" if budget else "trust_region_exhausted"
            break
        q, value, gradient, curvature = candidate, trial_value, trial_gradient, trial_curvature
        history.append(
            dict(
                iteration=iteration + 1,
                offsets=q.tolist(),
                data_loss=value,
                gradient=gradient.tolist(),
                gradient_inf=float(np.max(np.abs(gradient))),
                step_inf=float(np.max(np.abs(step))),
                decrease_ratio=float(ratio),
                next_radius=radius,
                trials=trial + 1,
            )
        )
        if callback is not None:
            callback(q, value, gradient, iteration + 1)
    success = converged(gradient)
    if success:
        stop = "gradient_tolerance"
    return dict(
        offsets=q.tolist(),
        data_loss=value,
        gradient=gradient.tolist(),
        gradient_inf=float(np.max(np.abs(gradient))),
        curvature=curvature.tolist(),
        iterations=len(history),
        success=success,
        stop_reason=stop,
        calls=calls,
        rejected_unresolved=rejected,
        history=history,
        gradient_tolerance=gradient_tolerance,
    )


def fit_stage(
    oracle,
    settings,
    target,
    initial,
    history,
    output,
    trial_log,
    record,
    *,
    accept=True,
    echo=False,
    **labels,
):
    """Run one outer trust-region stage, recording accepted iterates and writing history.json."""

    def accepted(point, value, gradient, iteration):
        """Accept the resolved iterate on the oracle and persist its history row."""
        if accept:
            oracle.accept(point)
        row = record(point, value, gradient, iteration)
        if echo:
            print(row, flush=True)
        history.append(row)
        write_json(output / "history.json", history)

    fit = minimize(
        oracle, settings, target, accepted, jsonl(trial_log, **labels), initial_q=initial
    )
    return fit, np.asarray(fit["offsets"])


def noisy_uncertainty(
    fit, count, noisy, *, key="offset_standard_errors", include_count=False, factors=None
):
    """Compute post-fit linearized standard errors and noise SD estimate for noisy benchmarks."""
    if not noisy:
        return {}
    errors, deviation = standard_errors(fit["curvature"], fit["data_loss"], count)
    out = {key: errors.tolist(), "estimated_noise_standard_deviation": deviation}
    if factors is not None:
        out["parameter_standard_errors"] = (errors * factors).tolist()
    if include_count:
        out["fitted_values"] = count
    return out
