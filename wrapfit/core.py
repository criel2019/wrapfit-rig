"""Small geometry solver. All coordinates must share one world space and unit."""

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix, eye
from scipy.sparse import diags
from scipy.sparse.linalg import factorized


def points3(value, name="points"):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite (N, 3) array")
    return value


class LandmarkWarp:
    """Global thin-plate RBF displacement with an affine term.

    Normalizing the coordinates makes smoothing independent of asset units.
    This fits supplied point pairs only; it does not infer correspondence or
    guarantee collision-free clothing. Evaluation is batched to bound memory.
    """

    def __init__(self, source, target, smoothing=0.0):
        source = points3(source, "source landmarks")
        target = points3(target, "target landmarks")
        if source.shape != target.shape or len(source) < 4:
            raise ValueError("Provide at least four paired 3D landmarks")
        if smoothing < 0 or not np.isfinite(smoothing):
            raise ValueError("smoothing must be finite and nonnegative")
        self.center = source.mean(axis=0)
        self.scale = float(np.linalg.norm(np.ptp(source, axis=0)))
        if self.scale <= 0:
            raise ValueError("Source landmarks have zero extent")
        normalized = (source - self.center) / self.scale
        if (
            np.linalg.matrix_rank(np.column_stack([np.ones(len(source)), normalized]))
            < 4
        ):
            raise ValueError("3D landmarks must not all lie on one plane")
        # Coincident seam handles are valid only if their destinations agree.
        _, first, inverse = np.unique(
            np.round(normalized, 11), axis=0, return_index=True, return_inverse=True
        )
        if (
            np.max(np.linalg.norm(target - target[first[inverse]], axis=1))
            > self.scale * 1e-8
        ):
            raise ValueError(
                "Coincident source landmarks have conflicting destinations"
            )
        source, target, normalized = source[first], target[first], normalized[first]
        self._rbf = RBFInterpolator(
            normalized,
            (target - source) / self.scale,
            kernel="thin_plate_spline",
            degree=1,
            smoothing=smoothing,
        )

    def __call__(self, positions, batch_size=8192):
        positions = points3(positions)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        result = np.empty_like(positions)
        for start in range(0, len(positions), batch_size):
            p = positions[start : start + batch_size]
            result[start : start + batch_size] = p + self.scale * self._rbf(
                (p - self.center) / self.scale
            )
        if not np.isfinite(result).all():
            raise FloatingPointError("Warp produced non-finite positions")
        return result


def landmark_matrix(faces, markers, vertex_count):
    """Faceform-style triangle markers: [face_index, weight0, weight1]."""
    faces = np.asarray(faces, dtype=np.int64)
    markers = np.asarray(markers, dtype=float)
    indices = markers[:, 0].astype(np.int64)
    weights = np.column_stack([markers[:, 1:], 1 - markers[:, 1:].sum(axis=1)])
    if (
        (indices < 0).any()
        or (indices >= len(faces)).any()
        or not np.isfinite(markers).all()
    ):
        raise ValueError("Invalid landmark face reference")
    if np.min(weights) < -1e-5 or np.max(weights) > 1 + 1e-5:
        raise ValueError("Landmark barycentric weights are outside their triangle")
    return coo_matrix(
        (
            weights.ravel(),
            (np.repeat(np.arange(len(markers)), 3), faces[indices].ravel()),
        ),
        shape=(len(markers), vertex_count),
    ).tocsr()


def mesh_edges(faces):
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def fit_surface(
    rest,
    faces,
    initial,
    constraints,
    destinations,
    nearest,
    iterations=20,
    attraction=0.2,
    landmark_weight=200.0,
    method="smooth",
    smoothness=10.0,
    attraction_weights=None,
    progress=None,
):
    """Surface refinement with smooth correction or optional ARAP.

    `nearest` returns closest points on an already inflated target. Positive
    uniform edge weights avoid unstable cotangents on imperfect source meshes.
    The RBF initialization must already put corresponding body regions near
    each other. This is a local fit, not a global registration algorithm.
    ``progress``, when supplied, receives a copy of each iteration's metrics.
    """
    rest, initial = points3(rest), points3(initial)
    if rest.shape != initial.shape:
        raise ValueError("Rest and initial meshes must have matching vertices")
    if iterations < 0 or attraction < 0 or landmark_weight <= 0 or smoothness <= 0:
        raise ValueError("Invalid fitting parameters")
    n = len(rest)
    weights = (
        np.ones(n)
        if attraction_weights is None
        else np.asarray(attraction_weights, dtype=float)
    )
    if weights.shape != (n,) or not np.isfinite(weights).all() or np.min(weights) < 0:
        raise ValueError("attraction_weights must be finite nonnegative vertex weights")
    attraction_per_vertex = attraction * weights
    edges = mesh_edges(faces)
    a, b = edges.T
    delta = rest[a] - rest[b]
    laplacian = coo_matrix(
        (
            np.tile([1.0, 1.0, -1.0, -1.0], (len(edges), 1)).ravel(),
            (
                np.column_stack([a, b, a, b]).ravel(),
                np.column_stack([a, b, b, a]).ravel(),
            ),
        ),
        shape=(n, n),
    ).tocsc()
    retention = 0.002
    if method == "smooth":
        # Penalize curvature of the *correction*, preserving the existing
        # garment detail. ARAP's resistance to sizing changes can buckle cloth.
        degree = laplacian.diagonal()
        normalized = laplacian.multiply((1 / np.maximum(degree, 1))[:, None]).tocsc()
        regularizer = smoothness * (normalized.T @ normalized)
        system = (
            regularizer
            + diags(attraction_per_vertex + retention, format="csc")
            + landmark_weight * (constraints.T @ constraints)
        ).tocsc()
        solve = factorized(system)
        base_rhs = (
            regularizer @ initial
            + retention * initial
            + landmark_weight * (constraints.T @ destinations)
        )
        q, history = initial.copy(), []
        for step in range(iterations):
            rhs = base_rhs + attraction_per_vertex[:, None] * nearest(q)
            updated = np.column_stack([solve(rhs[:, axis]) for axis in range(3)])
            change = float(np.max(np.linalg.norm(updated - q, axis=1)))
            q = updated
            history.append(
                dict(
                    iteration=step + 1,
                    maximum_step=change,
                    landmark_max=float(
                        np.linalg.norm(constraints @ q - destinations, axis=1).max(
                            initial=0.0
                        )
                    ),
                )
            )
            if progress is not None:
                progress(history[-1].copy())
            if change < 1e-6:
                break
        if not np.isfinite(q).all():
            raise FloatingPointError("Surface fitting produced non-finite positions")
        return q, history
    if method != "arap":
        raise ValueError("method must be smooth or arap")
    if attraction_weights is not None:
        raise ValueError("Spatial attraction masks are supported by the smooth method")
    system = (
        laplacian
        + (attraction + retention) * eye(n, format="csc")
        + landmark_weight * (constraints.T @ constraints)
    ).tocsc()
    solve = factorized(system)
    pinned = landmark_weight * (constraints.T @ destinations)
    q = initial.copy()
    history = []
    for step in range(iterations):
        difference = q[a] - q[b]
        outer = np.einsum("ni,nj->nij", difference, delta)
        covariance = np.zeros((n, 3, 3))
        np.add.at(covariance, a, outer)
        np.add.at(covariance, b, outer)
        u, _, vt = np.linalg.svd(covariance)
        rotation = u @ vt
        reflected = np.linalg.det(rotation) < 0
        u[reflected, :, -1] *= -1
        rotation = u @ vt
        rotated_edges = np.einsum(
            "nij,nj->ni", (rotation[a] + rotation[b]) * 0.5, delta
        )
        rhs = np.zeros((n, 3))
        np.add.at(rhs, a, rotated_edges)
        np.add.at(rhs, b, -rotated_edges)
        closest = nearest(q)
        rhs += attraction * closest + retention * initial + pinned
        updated = np.column_stack([solve(rhs[:, axis]) for axis in range(3)])
        change = float(np.max(np.linalg.norm(updated - q, axis=1)))
        q = updated
        history.append(
            dict(
                iteration=step + 1,
                maximum_step=change,
                landmark_max=float(
                    np.linalg.norm(constraints @ q - destinations, axis=1).max(
                        initial=0.0
                    )
                ),
            )
        )
        if progress is not None:
            progress(history[-1].copy())
        if change < 1e-6:
            break
    if not np.isfinite(q).all():
        raise FloatingPointError("Surface fitting produced non-finite positions")
    return q, history
