"""Curved P2/P1 Taylor-Hood 3D Stokes FEM comparator (default nz=16, 3072 tetrahedra)."""

from dataclasses import replace
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import skfem as fem
from skfem import BilinearForm, LinearForm
from mobs.core.outer import StateOracle, UnresolvedTrial, configure_outer, gradient_targets
from mobs.core.runtime import finish, fit_status, load_npz, portable, write_json
from mobs.cases.stokes.model import (
    INITIAL,
    LENGTH,
    LOWER,
    PRESSURE_DROP,
    UPPER,
    VELOCITY_SCALE,
    VISCOSITY,
    WIDTH,
    fit_stokes_shape,
    pullback,
    radius,
    stokes_uncertainty,
)


def shape(q):
    """Map scalar optimization offset q to stenosis depth alpha and unit derivative dalpha/dq."""
    return INITIAL + float(q[0]), 1.0


def cylinder_mesh(nrefs=2, nz=16):
    """Generate an isoparametric curved P2 reference cylinder mesh (default 3072 tetrahedra)."""
    disk = fem.MeshTri.init_circle(nrefs=nrefs)
    n = disk.p.shape[1]
    z = np.linspace(0.0, LENGTH, nz + 1)
    points = np.vstack((np.tile(disk.p, (1, nz + 1)), np.repeat(z, n)))
    cells = []
    for layer in range(nz):
        for tri in np.sort(disk.t, axis=0).T:
            a, b, c = tri + layer * n
            cells.extend([[a, b, c, c + n], [a, b, b + n, c + n], [a, a + n, b + n, c + n]])
    mesh = fem.MeshTet(points, np.asarray(cells).T)
    boundary = mesh.boundary_facets()
    vertices = mesh.facets[:, boundary]
    on_circle = np.isclose(np.sum(mesh.p[:2] ** 2, axis=0), 1.0, atol=1e-12)
    side = boundary[np.all(on_circle[vertices], axis=0)]
    inlet = mesh.facets_satisfying(lambda x: np.isclose(x[2], 0.0))
    outlet = mesh.facets_satisfying(lambda x: np.isclose(x[2], LENGTH))
    curved = fem.MeshTet2.from_mesh(mesh)
    ids = curved.dofs.get_facet_dofs(side).flatten()
    nodes = curved.doflocs.copy()
    nodes[:2, ids] /= np.linalg.norm(nodes[:2, ids], axis=0)
    return replace(curved, doflocs=nodes), side, inlet, outlet


class FEMStokes:
    """Smoothly deformed curved P2/P1 Taylor-Hood 3D Stokes finite-element solver."""

    def __init__(self, nrefs=2, nz=16, intorder=4):
        """Construct the fixed curved cylinder mesh, P2/P1 bases, boundary DOFs, and inlet load."""
        started = time.perf_counter()
        self.mesh, self.side, self.inlet, self.outlet = cylinder_mesh(nrefs, nz)
        self.nrefs, self.nz, self.intorder = int(nrefs), int(nz), int(intorder)
        self.v = fem.Basis(self.mesh, fem.ElementTetP2(), intorder=self.intorder)
        self.p = fem.Basis(self.mesh, fem.ElementTetP1(), quadrature=self.v.quadrature)
        self.nv, self.np = int(self.v.N), int(self.p.N)
        self.affine = fem.MeshTet.from_mesh(self.mesh)
        self.centres = cKDTree(self.affine.p[:, self.affine.t].mean(axis=1).T)
        walls = self.v.get_dofs(facets=self.side).all()
        caps = self.v.get_dofs(facets=np.r_[self.inlet, self.outlet]).all()
        fixed = np.r_[
            np.union1d(walls, caps),
            self.nv + np.union1d(walls, caps),
            2 * self.nv + walls,
        ]
        self.free = np.setdiff1d(np.arange(3 * self.nv + self.np), fixed)
        boundary = fem.FacetBasis(
            self.mesh, fem.ElementTetP2(), facets=self.inlet, intorder=self.intorder
        )
        self.inlet_load = fem.asm(LinearForm(lambda v, w: PRESSURE_DROP * v), boundary)
        self.setup_seconds = time.perf_counter() - started
        self.timing = []

    @staticmethod
    def _mapped_grad(field, x, y, r, rz, ra, rza, derivative):
        """Compute physical-space mapped gradient and optional alpha-derivative on the reference cylinder."""
        radial = x * field.grad[0] + y * field.grad[1]
        grad = (field.grad[0] / r, field.grad[1] / r, field.grad[2] - (rz / r) * radial)
        if not derivative:
            return grad, None
        inv_r2 = 1.0 / (r * r)
        dgrad = (
            -field.grad[0] * (ra * inv_r2),
            -field.grad[1] * (ra * inv_r2),
            -(rza / r - rz * ra * inv_r2) * radial,
        )
        return grad, dgrad

    def assemble(self, alpha, derivative=False):
        """Assemble the reduced mixed P2/P1 Stokes matrix and load (or their alpha derivatives)."""
        assembled = time.perf_counter()
        blocks = [[None] * 3 for _ in range(3)]
        for a in range(3):
            for b in range(a, 3):

                @BilinearForm
                def energy(u, v, w, a=a, b=b):
                    """Evaluate the deformed viscous bilinear form or its alpha-derivative."""
                    r, rz, ra, rza = radius(w.x[2], alpha)
                    x, y = w.x[0], w.x[1]
                    gu, du = self._mapped_grad(u, x, y, r, rz, ra, rza, derivative)
                    gv, dv = self._mapped_grad(v, x, y, r, rz, ra, rza, derivative)
                    value = gu[a] * gv[b]
                    if a == b:
                        value = value + gu[0] * gv[0] + gu[1] * gv[1] + gu[2] * gv[2]
                    if not derivative:
                        return VISCOSITY * value * (r * r)
                    delta = du[a] * gv[b] + gu[a] * dv[b]
                    if a == b:
                        delta = (
                            delta
                            + (du[0] * gv[0] + gu[0] * dv[0])
                            + (du[1] * gv[1] + gu[1] * dv[1])
                            + (du[2] * gv[2] + gu[2] * dv[2])
                        )
                    return VISCOSITY * (delta * (r * r) + 2.0 * value * (r * ra))

                block = fem.asm(energy, self.v).tocsr()
                blocks[a][b] = block
                if b > a:
                    blocks[b][a] = block.T.tocsr()
        div = []
        for a in range(3):

            @BilinearForm
            def divergence(u, p, w, a=a):
                """Evaluate the deformed divergence constraint block or its alpha-derivative."""
                r, rz, ra, rza = radius(w.x[2], alpha)
                gu, du = self._mapped_grad(u, w.x[0], w.x[1], r, rz, ra, rza, derivative)
                if not derivative:
                    return p * gu[a] * (r * r)
                return p * (du[a] * (r * r) + 2.0 * gu[a] * (r * ra))

            div.append(fem.asm(divergence, self.v, self.p).tocsr())
        aa = sp.bmat(blocks, format="csr")
        dd = sp.hstack(div, format="csr")
        matrix = sp.bmat([[aa, -dd.T], [-dd, None]], format="csc")
        r, _, ra, _ = radius(0.0, alpha)
        force = (2.0 * r * ra if derivative else r * r) * self.inlet_load
        rhs = np.r_[np.zeros(2 * self.nv), force, np.zeros(self.np)]
        self.timing.append(
            dict(
                phase="derivative_assembly" if derivative else "assembly",
                assembly_seconds=time.perf_counter() - assembled,
                alpha=float(alpha),
            )
        )
        return matrix[self.free][:, self.free], rhs[self.free]

    def solve(self, alpha):
        """Assemble and solve the sparse P2/P1 mixed Stokes system by serial SuperLU."""
        matrix, rhs = self.assemble(alpha)
        started = time.perf_counter()
        factor = splu(matrix)
        reduced = factor.solve(rhs)
        state = np.zeros(3 * self.nv + self.np)
        state[self.free] = reduced
        relative = np.linalg.norm(matrix @ reduced - rhs) / np.linalg.norm(rhs)
        self.timing.append(
            dict(
                phase="factorization_and_solve",
                seconds=time.perf_counter() - started,
                relative_residual=float(relative),
            )
        )
        if not np.isfinite(state).all() or not np.isfinite(relative) or relative > 1e-08:
            raise UnresolvedTrial("Unresolved FEM Stokes state")
        return dict(
            state=state,
            reduced=reduced,
            factor=factor,
            matrix=matrix,
            rhs=rhs,
            relative_residual=float(relative),
        )

    def probes(self, points, alpha, derivative=False, *, located=None):
        """Build a sparse P2 velocity interpolation matrix (or its shape-pullback derivative) at points."""
        started = time.perf_counter()
        if located is None:
            coords = pullback(points, alpha).T
            cells, local = self.locate(coords)
        else:
            cells, local = located
        rows = np.tile(np.arange(len(points), dtype=np.int32), self.v.Nbfun)
        cols = self.v.element_dofs[:, cells].flatten()
        if derivative:
            r, _, ra, _ = radius(points[:, 2], alpha)
            dx = -points[:, 0] * ra / r**2
            dy = -points[:, 1] * ra / r**2
            parts = []
            for k in range(self.v.Nbfun):
                g = self.v.elem.gbasis(self.v.mapping, local, k, tind=cells)[0].grad
                parts.append(g[0, :, 0] * dx + g[1, :, 0] * dy)
            values = np.asarray(parts).ravel()
        else:
            values = np.array(
                [
                    self.v.elem.gbasis(self.v.mapping, local, k, tind=cells)[0]
                    for k in range(self.v.Nbfun)
                ]
            ).ravel()
        result = sp.coo_matrix((values, (rows, cols)), shape=(len(points), self.nv)).tocsr()
        self.timing.append(
            dict(
                phase="observation_map_derivative" if derivative else "observation_map",
                seconds=time.perf_counter() - started,
            )
        )
        return result

    def locate(self, coords):
        """Locate curved tetrahedra and reference coordinates for physical-pullback points via Newton."""
        guess = coords.copy()
        norm = np.linalg.norm(guess[:2], axis=0)
        guess[:2] *= np.minimum(1.0, 0.9 / np.maximum(norm, 1e-20))
        first = self.affine.element_finder()(*guess)
        found = np.zeros(len(first), bool)
        cells = np.zeros(len(first), int)
        local = np.zeros((3, len(first), 1))
        neighbours = None
        for attempt in range(25):
            missing = np.flatnonzero(~found)
            if not len(missing):
                break
            if attempt == 0:
                candidate = first[missing]
            else:
                if neighbours is None:
                    neighbours = self.centres.query(coords.T, k=24)[1]
                candidate = neighbours[missing, attempt - 1]
            target = coords[:, missing, None]
            x = self.affine.mapping().invF(target, tind=candidate)
            for _ in range(12):
                delta = np.einsum(
                    "ijkl,jkl->ikl",
                    self.v.mapping.invDF(x, candidate),
                    target - self.v.mapping.F(x, candidate),
                )
                x += delta
                if np.max(abs(delta)) < 1e-11:
                    break
            residual = np.max(abs(self.v.mapping.F(x, candidate) - target), axis=(0, 2))
            inside = (
                (x.min(axis=(0, 2)) >= -1e-09)
                & (x.sum(axis=0)[:, 0] <= 1.0 + 1e-09)
                & (residual < 1e-09)
            )
            ids = missing[inside]
            cells[ids] = candidate[inside]
            local[:, ids] = x[:, inside]
            found[ids] = True
        if not found.all():
            raise ValueError(f"{np.sum(~found)} evaluation points outside curved mesh")
        return cells, local


class FEMStokesOracle(StateOracle):
    """Curved P2/P1 FEM Stokes oracle with exact analytic shape sensitivities."""

    def __init__(self, model, points, data, out=None):
        """Attach the FEM solver and physical velocity sensor data."""
        super().__init__(out)
        self.model = model
        self.points = points
        self.data = data

    def solve(self, q, sensitivities):
        """Solve the deformed P2/P1 system and optionally differentiate via reused SuperLU factors."""
        if q.shape != (1,) or not LOWER < shape(q)[0] < UPPER:
            raise UnresolvedTrial("Shape outside admissible bounds")
        alpha, da = shape(q)
        m = self.model
        c = m.solve(alpha)
        try:
            located = m.locate(pullback(self.points, alpha).T)
        except ValueError as exc:
            raise UnresolvedTrial(str(exc)) from exc
        probe = m.probes(self.points, alpha, located=located)
        velocity = lambda state, matrix: np.column_stack(
            [matrix @ state[a * m.nv : (a + 1) * m.nv] for a in range(3)]
        )
        weight = VELOCITY_SCALE * np.sqrt(self.data.size)
        rows = ((velocity(c["state"], probe) - self.data) / weight).ravel()
        c.update(alpha=alpha, value=0.5 * float(rows @ rows))
        if sensitivities:
            derivative, drhs = m.assemble(alpha, derivative=True)
            tangent = np.zeros_like(c["state"])
            tangent[m.free] = -c["factor"].solve(derivative @ c["reduced"] - drhs)
            moved = m.probes(self.points, alpha, derivative=True, located=located)
            change = velocity(tangent, probe) + velocity(c["state"], moved)
            c.update(residual=rows, jacobian=(da * change / weight).reshape(rows.size, 1))
        return c

    def details(self, state):
        """Log stenosis depth alpha alongside each FEM oracle call."""
        return dict(parameter=state["alpha"])


def numerical_field(ck, points, with_divergence=False):
    """Independently evaluate P2 FEM velocity (and optional physical divergence) from a saved checkpoint."""
    model = FEMStokes.__new__(FEMStokes)
    model.mesh = fem.MeshTet2(doflocs=ck["coordinates"], t=ck["triangles"])
    model.v = fem.Basis(model.mesh, fem.ElementTetP2(), intorder=4)
    model.nv = model.v.N
    model.timing = []
    model.affine = fem.MeshTet.from_mesh(model.mesh)
    model.centres = cKDTree(model.affine.p[:, model.affine.t].mean(axis=1).T)
    alpha = float(ck["alpha"])
    coords = pullback(points, alpha).T
    cells, local = model.locate(coords)
    probe = model.probes(points, alpha, located=(cells, local))
    prediction = np.column_stack(
        [probe @ ck["state"][a * model.nv : (a + 1) * model.nv] for a in range(3)]
    )
    if not with_divergence:
        return prediction
    r, rz, _, _ = radius(points[:, 2], alpha)
    grad = np.zeros((3, 3, len(points)))
    for j in range(model.v.Nbfun):
        g = model.v.elem.gbasis(model.v.mapping, local, j, tind=cells)[0].grad[:, :, 0]
        for a in range(3):
            grad[a] += g * ck["state"][a * model.nv + model.v.element_dofs[j, cells]][None]
    div = (
        (grad[0, 0] + grad[1, 1]) / r
        + grad[2, 2]
        - (rz / r) * (coords[0] * grad[2, 0] + coords[1] * grad[2, 1])
    )
    return prediction, div


def run_stokes_fem(out, protocol, mode, started, *, nrefs=None, nz=None):
    """Execute forward or inverse 3D stenosed-pipe Stokes using curved P2/P1 FEM (default nz=16)."""
    num_cfg = protocol.get("numerical", {})
    nrefs_val = int(num_cfg.get("nrefs", 2) if nrefs is None else nrefs)
    nz_val = int(num_cfg.get("nz", 16) if nz is None else nz)
    intorder = int(num_cfg.get("intorder", 4))
    noisy = bool(protocol.get("noisy", False))
    proto_out = dict(
        problem="stokes",
        method="numerical",
        mode=mode,
        length=LENGTH,
        width=WIDTH,
        viscosity=VISCOSITY,
        pressure_drop=PRESSURE_DROP,
        alpha_bounds=[LOWER, UPPER],
        initial_alpha=INITIAL,
        noisy=noisy,
        reference_used_in_fit=False,
        precision="float64",
        parameter_fitted=mode == "inverse",
    )
    data = None
    if mode == "forward":
        alpha_fixed = float(protocol.get("alpha", 0.3))
        proto_out["prescribed_alpha"] = alpha_fixed
    else:
        data, resolved, digest = load_npz(
            protocol["observations"], protocol["observations_sha256"]
        )
        proto_out.update(
            observations=portable(resolved),
            observations_sha256=digest,
            observation_count=len(data["points"]),
            observed_components=3,
        )
    setup_started = time.perf_counter()
    model = FEMStokes(nrefs=nrefs_val, nz=nz_val, intorder=intorder)
    setup_seconds = time.perf_counter() - setup_started
    proto_out.update(
        device="CPU sparse LU",
        nrefs=nrefs_val,
        nz=nz_val,
        intorder=model.intorder,
        velocity_dofs=3 * model.nv,
        pressure_dofs=model.np,
        free_dofs=len(model.free),
        tetrahedra=int(model.mesh.t.shape[1]),
    )
    if mode == "inverse":
        oracle = FEMStokesOracle(model, data["points"], data["velocity"], out)
        settings = configure_outer(protocol.get("outer"), noisy=noisy)
        target = gradient_targets(protocol, 1, noisy=noisy)[0]
        proto_out["outer"] = settings
        proto_out["outer_gradient_tolerance"] = target
        write_json(out / "protocol.json", proto_out)
        began = time.perf_counter()
        fit, offsets = fit_stokes_shape(oracle, settings, target, out, started, "alpha")
        fit_seconds = time.perf_counter() - began
        state = oracle.require_accepted(offsets, "Export requires the final accepted FEM state")
        alpha = float(INITIAL + offsets[0])
        summary = dict(
            fit,
            **stokes_uncertainty(fit, data["velocity"].size, noisy),
            inferred_alpha=alpha,
            parameter=alpha,
            fit_seconds=fit_seconds,
            forward_calls=oracle.forward_calls,
            sensitivity_calls=oracle.sensitivity_calls,
            oracle_records=oracle.events,
        )
        status = fit_status(fit)
    else:
        write_json(out / "protocol.json", proto_out)
        began = time.perf_counter()
        alpha = alpha_fixed
        state = model.solve(alpha)
        summary = dict(
            supplied_alpha=alpha,
            parameter=alpha,
            solve_seconds=time.perf_counter() - began,
            parameter_fitted=False,
        )
        status = dict(status="completed", state_resolved=True)
    np.savez_compressed(
        out / "checkpoint.npz",
        representation="fem_p2_p1_stokes",
        state=state["state"],
        coordinates=model.mesh.p,
        triangles=model.mesh.t,
        alpha=alpha,
        nv=model.nv,
    )
    summary.update(
        **status,
        relative_primal_residual=state["relative_residual"],
        tetrahedra=int(model.mesh.t.shape[1]),
        nz=nz_val,
        nrefs=nrefs_val,
        fem_timing=model.timing,
        setup_seconds=setup_seconds,
        training_process_seconds=time.perf_counter() - started,
        reference_used_in_fit=False,
        problem="stokes",
        mode=mode,
        method="numerical",
    )
    finish(out, summary, status)
    return summary
