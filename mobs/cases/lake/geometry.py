"""Lake polygon extraction, clipped Gauss quadrature, weak spectral operator, release model, and P2 FEM mesh."""

import contourpy
import numpy as np
from PIL import Image
import scipy.linalg as sla
from scipy.ndimage import distance_transform_edt, gaussian_filter
import scipy.spatial as spt
from shapely import contains_xy
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
import mobs  # noqa: F401
from mobs.core.basis import cheb_2d
from mobs.core.outer import UnresolvedTrial
from mobs.core.runtime import ROOT, verified_hash

jax = jnp = _gpu_qr_r = _gpu_stiffness_eigh = None


def _load_jax():
    """Lazily import JAX and compile GPU lake setup helpers so pure-CPU FEM avoids JAX startup."""
    global jax, jnp, _gpu_qr_r, _gpu_stiffness_eigh
    if jax is None:
        import jax as _jax
        import jax.numpy as _jnp

        jax, jnp = _jax, _jnp

        @jax.jit
        def _qr_r(mat):
            return jnp.linalg.qr(mat, mode="r")

        @jax.jit
        def _stiffness_eigh(dx, dy, map_scale, sqrt_w):
            gx = sqrt_w * (dx @ map_scale)
            gy = sqrt_w * (dy @ map_scale)
            return jnp.linalg.eigh(gx.T @ gx + gy.T @ gy)

        _gpu_qr_r = _qr_r
        _gpu_stiffness_eigh = _stiffness_eigh


def lake_polygon(mask_path=None, smoothing=1.5, simplify=0.0015):
    """Extract the oriented Taal Lake polygon (outer shore plus Volcano Island hole) from domain.png."""
    path = mask_path or ROOT / "data/lake/domain.png"
    pixels = np.flipud(np.asarray(Image.open(path).convert("L"), float)) / 255.0
    smooth = gaussian_filter(pixels, smoothing)
    lines = contourpy.contour_generator(
        x=np.linspace(-1.0, 1.0, pixels.shape[1]),
        y=np.linspace(-1.0, 1.0, pixels.shape[0]),
        z=smooth,
    ).lines(0.5)
    lines.sort(key=lambda ring: abs(Polygon(ring).area), reverse=True)
    polygon = Polygon(lines[0], lines[1:]).simplify(simplify, preserve_topology=True)
    if not polygon.is_valid:
        raise ValueError("Invalid lake contour polygon")
    return orient(polygon, sign=1.0)


def interior_rule(polygon, order):
    """Build a clipped tensor-product Gauss-Legendre rule normalized by its retained interior area."""
    z, w = np.polynomial.legendre.leggauss(order)
    x, y = np.meshgrid(z, z, indexing="ij")
    xy = np.column_stack((x.ravel(), y.ravel()))
    weights = np.outer(w, w).ravel()
    keep = contains_xy(polygon, xy[:, 0], xy[:, 1])
    xy, weights = xy[keep], weights[keep]
    area = float(weights.sum())
    return xy, weights / area, area


def initial_parameters(polygon):
    """Return the geometry-defined Gaussian release parameters centered at the deepest interior point."""
    z = np.linspace(-1.0, 1.0, 301)
    x, y = np.meshgrid(z, z, indexing="xy")
    inside = contains_xy(polygon, x, y)
    distance = distance_transform_edt(inside) * 2.0 / (len(z) - 1)
    j, i = np.unravel_index(np.argmax(distance), distance.shape)
    return {
        "centre": [float(z[i]), float(z[j])],
        "sigma": 0.23,
        "amplitude": 0.5,
        "background": 1.0,
    }


def _householder_null(vector):
    """Construct an orthonormal basis for the (k-1)-dimensional nullspace of a 1D vector."""
    u = vector / np.linalg.norm(vector)
    v = u.copy()
    v[0] += 1.0 if u[0] >= 0.0 else -1.0
    v /= np.linalg.norm(v)
    return np.eye(u.size)[:, 1:] - 2.0 * np.outer(v, v[1:])


class LakeProblem:
    """Mass-orthonormal, stiffness-diagonalized zero-mean weak spectral basis on the clipped lake."""

    def __init__(self, xy, weights, incoming, *, degree=32):
        """Build the weighted SVD, zero-mass Householder subspace, and stiffness eigenbasis."""
        _load_jax()
        self.degree = int(degree)
        self.lift_raw = np.asarray(incoming["space_map"]) @ np.asarray(incoming["initial"])
        self.lift_degree = int(incoming["spatial_degree"])
        f, dx, dy = cheb_2d(xy, self.degree)
        sqrt_w = np.sqrt(weights)[:, None]
        use_gpu = jax.default_backend() == "gpu"
        if use_gpu:
            r0 = np.asarray(_gpu_qr_r(jnp.asarray(sqrt_w * f)))
        else:
            r0 = sla.qr(sqrt_w * f, mode="r")[0]
        _, singular, vt = sla.svd(r0, full_matrices=False)
        keep = singular > 1e-10 * singular[0]
        base_map = vt[keep].T / singular[keep]
        base = f @ base_map
        constraint = weights @ base
        null = _householder_null(constraint)
        map_scale = base_map @ null
        if use_gpu:
            eigenvalues_j, rotation_j = _gpu_stiffness_eigh(
                jnp.asarray(dx), jnp.asarray(dy), jnp.asarray(map_scale), jnp.asarray(sqrt_w)
            )
            self.eigenvalues = np.maximum(np.asarray(eigenvalues_j), 0.0)
            rotation = np.asarray(rotation_j)
        else:
            grad_x = sqrt_w * (dx @ map_scale)
            grad_y = sqrt_w * (dy @ map_scale)
            eigenvalues, rotation = sla.eigh(grad_x.T @ grad_x + grad_y.T @ grad_y)
            self.eigenvalues = np.maximum(eigenvalues, 0.0)
        transform = null @ rotation
        self.space_map = base_map @ transform
        self.rank = self.space_map.shape[1]
        self.retained_rank = int(keep.sum())
        self.mass_constraint = constraint @ transform
        np.testing.assert_allclose(self.mass_constraint, 0.0, atol=1e-11)
        if self.lift_degree == 0:
            self.forcing = np.zeros(self.rank, dtype=np.float64)
        else:
            _, gx, gy = cheb_2d(xy, self.lift_degree)
            lift_dx, lift_dy = gx @ self.lift_raw, gy @ self.lift_raw
            grad_x = dx @ map_scale
            grad_y = dy @ map_scale
            self.forcing = rotation.T @ (
                grad_x.T @ (weights * lift_dx) + grad_y.T @ (weights * lift_dy)
            )


def gaussian_model(protocol):
    """Load the verified frozen Gaussian inlet lift and construct the weak lake spectral operator."""
    path = ROOT / protocol["incoming"]
    verified_hash(path, protocol["incoming_sha256"])
    with np.load(path) as data:
        incoming = {name: data[name].copy() for name in ("initial", "space_map", "spatial_degree")}
    q = protocol["quadrature"]
    xy, weights, area = interior_rule(lake_polygon(), int(q["quadrature_order"]))
    return LakeProblem(xy, weights, incoming, degree=int(q["spatial_degree"])), len(xy), area


def release_model(settings):
    """Build the lake polygon, interior quadrature rule, and zero-forcing spectral operator for release inversion."""
    polygon = lake_polygon()
    xy, weights, _ = interior_rule(polygon, int(settings["quadrature_order"]))
    incoming = dict(space_map=np.ones((1, 1)), initial=np.ones(1), spatial_degree=0)
    model = LakeProblem(xy, weights, incoming, degree=int(settings["spatial_degree"]))
    return model, xy, weights, polygon


def release_parameters(prior, q):
    """Map 5-vector optimization offsets q to physical release parameters [kappa, x0, y0, A, sigma]."""
    _load_jax()
    return jnp.array(
        [
            prior[0] * jnp.exp(q[0]),
            prior[1] + q[1],
            prior[2] + q[2],
            prior[3] * jnp.exp(q[3]),
            prior[4] * jnp.exp(q[4]),
        ]
    )


def validate_release(prior, q, polygon=None):
    """Validate 5-parameter release offsets and ensure diffusivity, amplitude, width, and lake center are admissible."""
    q_arr = np.asarray(q, dtype=np.float64)
    if q_arr.shape != (5,) or not np.isfinite(q_arr).all():
        raise UnresolvedTrial("Invalid number or values of release parameters")
    prior_arr = np.asarray(prior, dtype=np.float64)
    params = np.array(
        [
            prior_arr[0] * np.exp(q_arr[0]),
            prior_arr[1] + q_arr[1],
            prior_arr[2] + q_arr[2],
            prior_arr[3] * np.exp(q_arr[3]),
            prior_arr[4] * np.exp(q_arr[4]),
        ],
        dtype=np.float64,
    )
    if (
        not np.isfinite(params).all()
        or np.any(params[[0, 3, 4]] <= 0)
        or (polygon is not None and not polygon.contains(Point(params[1], params[2])))
    ):
        raise UnresolvedTrial("Invalid release parameters or centre outside the lake")
    return params


class Release:
    """Differentiable Gaussian release projection onto conserved mean and zero-mass spectral modes."""

    size = 5

    def __init__(self, model, xy, weights, prior, *, polygon=None):
        """Precompute quadrature projection weights and compile forward and tangent projectors."""
        _load_jax()
        self.prior = jnp.asarray(prior, dtype=jnp.float64)
        self.xy = jnp.asarray(xy, dtype=jnp.float64)
        self.weights = jnp.asarray(weights, dtype=jnp.float64)
        phi = cheb_2d(xy, model.degree)[0] @ model.space_map
        self.projection = jnp.asarray(phi.T * weights[None], dtype=jnp.float64)
        self.polygon = polygon
        self.project = jax.jit(self._project)
        self._linearize_fn = jax.jacfwd(self._project_with_aux, has_aux=True)
        self.linearize = jax.jit(self._linearize_fn)

    def parameters(self, q):
        """Return physical release parameters [kappa, x0, y0, A, sigma] for offset vector q."""
        return release_parameters(self.prior, q)

    def _project(self, q):
        """Project the Gaussian excess onto the conserved lake mean and zero-mass spatial modes."""
        _, x0, y0, amplitude, sigma = self.parameters(q)
        excess = amplitude * jnp.exp(
            -jnp.sum((self.xy - jnp.array([x0, y0])) ** 2, axis=1) / (2.0 * sigma**2)
        )
        return 1.0 + self.weights @ excess, self.projection @ excess

    def _project_with_aux(self, q):
        """Return projected mean and modes twice so jax.jacfwd yields both primal and tangent outputs."""
        value = self._project(q)
        return value, value

    def validate(self, q):
        """Check admissibility of candidate release offsets against positivity and polygon containment."""
        return validate_release(self.prior, q, self.polygon)


def _resample_ring(coords, h_max):
    """Subdivide polygon boundary edges longer than h_max into uniform segments."""
    pts = np.asarray(coords)[:-1]
    out = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        out.append(a)
        dist = float(np.linalg.norm(b - a))
        if dist > h_max:
            k = int(np.ceil(dist / h_max))
            for j in range(1, k):
                out.append(a + (j / k) * (b - a))
    return np.asarray(out)


def lake_mesh(polygon, h_target=0.16, *, smooth_iters=3):
    """Generate a boundary-fitted Delaunay triangulation of the lake polygon with Laplacian smoothing."""
    from skfem import MeshTri

    ext = _resample_ring(polygon.exterior.coords, h_target)
    holes = [_resample_ring(r.coords, h_target) for r in polygon.interiors]
    bnd_pts = np.vstack([ext, *holes])

    minx, miny, maxx, maxy = polygon.bounds
    dy = h_target * np.sqrt(3.0) / 2.0
    ys = np.arange(miny, maxy + dy, dy)
    rows = []
    for idx, y in enumerate(ys):
        shift = 0.5 * h_target if (idx % 2) else 0.0
        xs = np.arange(minx + shift, maxx + h_target, h_target)
        rows.append(np.column_stack([xs, np.full_like(xs, y)]))
    grid = np.vstack(rows)
    buf = polygon.buffer(-0.55 * h_target)
    interior = (
        grid[contains_xy(buf, grid[:, 0], grid[:, 1])] if not buf.is_empty else np.empty((0, 2))
    )

    all_pts = np.vstack([bnd_pts, interior]) if len(interior) else bnd_pts
    n_bnd = len(bnd_pts)
    simplices = spt.Delaunay(all_pts).simplices
    v0, v1, v2 = all_pts[simplices[:, 0]], all_pts[simplices[:, 1]], all_pts[simplices[:, 2]]
    areas = 0.5 * np.abs(
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    )
    centroids = all_pts[simplices].mean(axis=1)
    inside = contains_xy(polygon, centroids[:, 0], centroids[:, 1]) & (areas > 1e-12)
    tris = simplices[inside]

    used, inv = np.unique(tris, return_inverse=True)
    pts = all_pts[used].copy()
    tris = inv.reshape(-1, 3)
    is_bnd = used < n_bnd
    for _ in range(smooth_iters):
        nbr_sum = np.zeros_like(pts)
        nbr_cnt = np.zeros(len(pts))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(nbr_sum, tris[:, a], pts[tris[:, b]])
            np.add.at(nbr_sum, tris[:, b], pts[tris[:, a]])
            np.add.at(nbr_cnt, tris[:, a], 1.0)
            np.add.at(nbr_cnt, tris[:, b], 1.0)
        move = (~is_bnd) & (nbr_cnt > 0)
        pts[move] = nbr_sum[move] / nbr_cnt[move, None]

    v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    signed = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    )
    tris[signed < 0] = tris[signed < 0][:, [0, 2, 1]]
    return MeshTri(np.ascontiguousarray(pts.T), np.ascontiguousarray(tris.T))
