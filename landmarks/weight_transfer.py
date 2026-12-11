# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Body-to-garment binding in a shared, caller-defined coordinate system.

Prepare DonorSurface once per request and reuse it for every garment. Geometry
and bone order are never changed. Confidence-gated triangle barycentric transfer
is followed by a sparse fixed-boundary solve. The positive-edge harmonic method
is a positive-graph approximation to Abdrashitov et al. (SIGGRAPH Asia 2023).
https://doi.org/10.1145/3610543.3626180
The biharmonic method independently implements the author's cotangent/mixed
Voronoi energy Q=-L+L M^-1 L, L=2*cotmatrix. graph_biharmonic is a separate
positive graph approximation. No inferred skeleton or pelvis
fallback is used. Callers own units, transforms and articulated quality review.
"""

from __future__ import annotations

try:
    from parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS

from dataclasses import dataclass
import heapq
import math

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from time import perf_counter


class TransferError(ValueError):
    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


@dataclass
class TransferResult:
    weights: np.ndarray
    diagnostics: dict
    # Only with allow_unsupported_components: original-order rows solved from
    # trusted seeds. Unresolved rows are zero and must be completed by the caller.
    resolved: np.ndarray | None = None


def _surface(vertices, triangles):
    v = np.asarray(vertices, dtype=np.float64)
    raw = np.asarray(triangles)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise TransferError("Vertices must be a nonempty finite N x 3 array.")
    if raw.ndim != 2 or raw.shape[1] != 3 or not len(raw):
        raise TransferError("Triangles must be a nonempty F x 3 array.")
    if not np.issubdtype(raw.dtype, np.integer):
        raise TransferError("Triangle indices must be integers.")
    f = raw.astype(np.int64)
    if f.min() < 0 or f.max() >= len(v):
        raise TransferError("Triangle index is outside the vertex array.")
    return v.copy(), f.copy()


def _normals(v, f):
    n = np.zeros_like(v)
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for slot in range(3):
        np.add.at(n, f[:, slot], face)
    return _unit(n)


def _unit(n):
    lengths = np.linalg.norm(n, axis=1)
    return n / np.maximum(lengths[:, None], np.finfo(float).tiny)


def _cotangent_voronoi_operator(v, f):
    """Author's energy using standard half-cot stiffness and mixed Voronoi mass.

    Equation reference: Rinat Abdrashitov et al., utils.py in
    https://github.com/rin-23/RobustSkinWeightsTransferCode (MIT; see NOTICES).
    Implementation is independent NumPy/SciPy geometry assembly. Mixed mass
    assigns half triangle area to an obtuse vertex and quarter to the others.
    """
    p = v[f]
    cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    twice_area = np.linalg.norm(cross, axis=1)
    if np.any(
        twice_area
        <= np.finfo(float).eps
        * np.maximum(
            np.sum((p[:, 1] - p[:, 0]) ** 2, axis=1),
            np.sum((p[:, 2] - p[:, 0]) ** 2, axis=1),
        )
    ):
        raise TransferError(
            "Cotangent inpainting requires nondegenerate garment triangles; clean solver topology or use harmonic."
        )
    cot = np.empty((len(f), 3))
    for corner in range(3):
        first = p[:, (corner + 1) % 3] - p[:, corner]
        second = p[:, (corner + 2) % 3] - p[:, corner]
        cot[:, corner] = np.einsum("ij,ij->i", first, second) / twice_area
    rows, cols, coefficients = [], [], []
    for corner in range(3):
        a, b = f[:, (corner + 1) % 3], f[:, (corner + 2) % 3]
        rows.extend((a, b))
        cols.extend((b, a))
        coefficients.extend((0.5 * cot[:, corner], 0.5 * cot[:, corner]))
    off = coo_matrix(
        (np.concatenate(coefficients), (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(v), len(v)),
    ).tocsr()
    stiffness = diags(np.asarray(off.sum(axis=1)).ravel()) - off
    local_mass = np.empty((len(f), 3))
    for corner in range(3):
        a = np.sum((p[:, (corner + 1) % 3] - p[:, corner]) ** 2, axis=1)
        b = np.sum((p[:, (corner + 2) % 3] - p[:, corner]) ** 2, axis=1)
        local_mass[:, corner] = (
            a * cot[:, (corner + 2) % 3] + b * cot[:, (corner + 1) % 3]
        ) / 8
    obtuse = np.any(cot < 0, axis=1)
    local_mass[obtuse] = twice_area[obtuse, None] / 8
    for corner in range(3):
        is_obtuse = cot[:, corner] < 0
        local_mass[is_obtuse, corner] = twice_area[is_obtuse] / 4
    mass = np.zeros(len(v))
    for corner in range(3):
        np.add.at(mass, f[:, corner], local_mass[:, corner])
    if np.any(mass <= 0) or not np.isfinite(mass).all():
        raise TransferError(
            "Cotangent inpainting requires positive-area support at every vertex; remove loose solver vertices or use harmonic."
        )
    # libigl cotmatrix is negative stiffness, including the one-half convention.
    lap = -2 * stiffness
    return (-lap + lap @ diags(1 / mass) @ lap).tocsr()


def _closest_pairs(p, triangles):
    """Row-wise _closest: point p[i] against triangle triangles[i] (same arithmetic)."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    aa = np.einsum("ij,ij->i", ab, ab)
    bb = np.einsum("ij,ij->i", ab, ac)
    cc = np.einsum("ij,ij->i", ac, ac)
    da = np.einsum("ij,ij->i", ap, ab)
    dc = np.einsum("ij,ij->i", ap, ac)
    determinant = aa * cc - bb * bb
    u = (da * cc - dc * bb) / determinant
    w = (dc * aa - da * bb) / determinant
    bary = np.stack((1 - u - w, u, w), axis=1)
    projected = np.einsum("ij,ijk->ik", bary, triangles)
    dist = np.sum((projected - p) ** 2, axis=1)
    dist[np.any(bary < 0, axis=1)] = np.inf
    for first, second in ((0, 1), (1, 2), (2, 0)):
        x, y = triangles[:, first], triangles[:, second]
        direction = y - x
        t = np.clip(
            np.einsum("ij,ij->i", p - x, direction)
            / np.einsum("ij,ij->i", direction, direction),
            0,
            1,
        )
        point = x + t[:, None] * direction
        candidate = np.sum((point - p) ** 2, axis=1)
        better = candidate < dist
        dist[better] = candidate[better]
        bary[better] = 0
        bary[better, first] = 1 - t[better]
        bary[better, second] = t[better]
    return dist, bary


def _closest(p, triangles):
    """Exact closest point on nondegenerate triangles, vectorized per BVH leaf."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    aa = np.einsum("ij,ij->i", ab, ab)
    bb = np.einsum("ij,ij->i", ab, ac)
    cc = np.einsum("ij,ij->i", ac, ac)
    da = np.einsum("ij,ij->i", ap, ab)
    dc = np.einsum("ij,ij->i", ap, ac)
    determinant = aa * cc - bb * bb
    u = (da * cc - dc * bb) / determinant
    w = (dc * aa - da * bb) / determinant
    bary = np.stack((1 - u - w, u, w), axis=1)
    projected = np.einsum("ij,ijk->ik", bary, triangles)
    dist = np.sum((projected - p) ** 2, axis=1)
    dist[np.any(bary < 0, axis=1)] = np.inf
    for first, second in ((0, 1), (1, 2), (2, 0)):
        x, y = triangles[:, first], triangles[:, second]
        direction = y - x
        t = np.clip(
            np.einsum("ij,ij->i", p - x, direction)
            / np.einsum("ij,ij->i", direction, direction),
            0,
            1,
        )
        point = x + t[:, None] * direction
        candidate = np.sum((point - p) ** 2, axis=1)
        better = candidate < dist
        dist[better] = candidate[better]
        bary[better] = 0
        bary[better, first] = 1 - t[better]
        bary[better, second] = t[better]
    return dist, bary


class DonorSurface:
    """Immutable copied donor geometry/weights and reusable exact triangle BVH."""

    def __init__(self, vertices, triangles, weights, normals=None, leaf_size=16):
        self.vertices, source_faces = _surface(vertices, triangles)
        w = np.asarray(weights, dtype=np.float64)
        if (
            w.ndim != 2
            or w.shape[0] != len(self.vertices)
            or not w.shape[1]
            or not np.isfinite(w).all()
            or np.any(w < 0)
            or np.any(w.sum(axis=1) <= 0)
        ):
            raise TransferError(
                "Donor weights must be finite nonnegative N x B with positive row sums."
            )
        self.weights = w.copy() / w.sum(axis=1, keepdims=True)
        cross = np.cross(
            self.vertices[source_faces[:, 1]] - self.vertices[source_faces[:, 0]],
            self.vertices[source_faces[:, 2]] - self.vertices[source_faces[:, 0]],
        )
        usable = np.sum(cross * cross, axis=1) > 0
        self.faces = source_faces[usable]
        self.degenerate_faces = int(np.count_nonzero(~usable))
        if not len(self.faces):
            raise TransferError("Donor has no nondegenerate triangles.")
        if normals is None:
            self.normals = _normals(self.vertices, self.faces)
        else:
            n = np.asarray(normals, dtype=float)
            if n.shape != self.vertices.shape or not np.isfinite(n).all():
                raise TransferError(
                    "Donor normals must match finite vertex coordinates."
                )
            self.normals = _unit(n.copy())
        self._triangles = self.vertices[self.faces]
        self._nodes = []
        leaf_size = max(2, int(leaf_size))
        centers = self._triangles.mean(axis=1)

        def build(ids):
            index = len(self._nodes)
            points = self._triangles[ids]
            low, high = points.min(axis=(0, 1)), points.max(axis=(0, 1))
            self._nodes.append(None)
            if len(ids) <= leaf_size:
                self._nodes[index] = (low, high, ids, None)
            else:
                axis = int(np.argmax(np.ptp(centers[ids], axis=0)))
                order = ids[np.argsort(centers[ids, axis], kind="stable")]
                mid = len(order) // 2
                self._nodes[index] = (
                    low,
                    high,
                    None,
                    (build(order[:mid]), build(order[mid:])),
                )
            return index

        build(np.arange(len(self.faces)))
        for array in (
            self.vertices,
            self.faces,
            self.weights,
            self.normals,
            self._triangles,
        ):
            array.flags.writeable = False

    def nearest(self, points):
        """Return triangle indices, barycentrics and distances (exact).

        Candidate triangles come from a centroid k-d tree with the exact bound
        |p-c|-r <= distance, r being a triangle's centroid radius; the rare
        largest triangles are always tested. Equal distances choose the lowest
        triangle index. The exact BVH traversal remains in nearest_bvh.
        """
        points = np.asarray(points, dtype=float)
        count = len(points)
        if not count:
            return np.empty(0, dtype=int), np.empty((0, 3)), np.empty(0)
        if not hasattr(self, "_fast"):
            centres = self._triangles.mean(axis=1)
            radius = np.sqrt(
                np.max(
                    np.sum((self._triangles - centres[:, None]) ** 2, axis=2), axis=1
                )
            )
            split = float(np.quantile(radius, 0.995))
            tiers = []
            for members in (
                np.flatnonzero(radius <= split),
                np.flatnonzero(radius > split),
            ):
                if len(members):
                    tiers.append(
                        (
                            cKDTree(centres[members]),
                            members,
                            float(radius[members].max()),
                        )
                    )
            self._fast = tiers
        best = np.full(count, np.inf)
        ids = np.full(count, len(self.faces), dtype=int)
        bary = np.zeros((count, 3))
        sentinel = len(self.faces)

        def offer(rows, faces):
            # rows are grouped and ascending; keep the least (distance, face).
            if not len(rows):
                return
            d, b = _closest_pairs(points[rows], self._triangles[faces])
            starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
            low = np.minimum.reduceat(d, starts)
            expanded = np.repeat(low, np.diff(np.r_[starts, len(rows)]))
            face = np.minimum.reduceat(np.where(d == expanded, faces, sentinel), starts)
            pick = np.flatnonzero(
                (d == expanded)
                & (faces == np.repeat(face, np.diff(np.r_[starts, len(rows)])))
            )
            pick = pick[np.r_[True, rows[pick][1:] != rows[pick][:-1]]]
            r, f_, dd, bb = rows[pick], faces[pick], d[pick], b[pick]
            better = (dd < best[r]) | ((dd == best[r]) & (f_ < ids[r]))
            r, f_, dd, bb = r[better], f_[better], dd[better], bb[better]
            best[r] = dd
            ids[r] = f_
            bary[r] = bb

        tree, members, reach = self._fast[0]
        k = min(8, len(members))
        centre_distance, nearest = tree.query(points, k=k)
        centre_distance = centre_distance.reshape(count, k)
        nearest = nearest.reshape(count, k)
        offer(np.repeat(np.arange(count), k), members[nearest.ravel()])
        bound = np.sqrt(best)
        for tier, (tree, members, reach) in enumerate(self._fast):
            rows = (
                np.flatnonzero(centre_distance[:, -1] - reach <= bound)
                if tier == 0 and k < len(members)
                else np.empty(0, int)
                if tier == 0
                else np.arange(count)
            )
            for start in range(0, len(rows), 4096):
                block = rows[start : start + 4096]
                lists = tree.query_ball_point(
                    points[block], bound[block] + reach, return_sorted=False
                )
                sizes = np.fromiter(
                    (len(x) for x in lists), dtype=int, count=len(lists)
                )
                total = int(sizes.sum())
                if total:
                    offer(
                        np.repeat(block, sizes),
                        members[
                            np.fromiter(
                                (i for x in lists for i in x), dtype=int, count=total
                            )
                        ],
                    )
        return ids, bary, np.sqrt(best)

    def nearest_bvh(self, points):
        """Return triangle indices, barycentrics and distances; exact AABB pruning."""
        ids = np.empty(len(points), dtype=int)
        bary = np.empty((len(points), 3))
        distances = np.empty(len(points))
        for row, point in enumerate(points):
            heap = [(0.0, 0)]
            best = np.inf
            while heap:
                lower, node_id = heapq.heappop(heap)
                if lower > best:
                    break
                _, _, leaf, children = self._nodes[node_id]
                if leaf is not None:
                    d, b = _closest(point, self._triangles[leaf])
                    at = int(np.argmin(d))
                    if d[at] < best:
                        best = float(d[at])
                        ids[row] = leaf[at]
                        bary[row] = b[at]
                else:
                    for child in children:
                        low, high, _, _ = self._nodes[child]
                        delta = np.maximum(np.maximum(low - point, point - high), 0)
                        bound = float(delta @ delta)
                        if bound <= best:
                            heapq.heappush(heap, (bound, child))
            distances[row] = math.sqrt(best)
        return ids, bary, distances


def _seam_quotient(vertices, attachments, groups):
    """Validate declared equivalence; source geometry and topology stay intact."""
    if not isinstance(groups, (list, tuple)):
        raise TransferError(
            "seam_groups must be a sequence of disjoint integer index groups."
        )
    tolerance = (
        float(np.linalg.norm(np.ptp(vertices, axis=0)))
        * DEFAULTS.topology_relative_tolerance
    )
    representative = np.arange(len(vertices))
    seen = set()
    validated = []
    maximum = 0.0
    for group in groups:
        try:
            indices = np.asarray(group)
        except (ValueError, TypeError) as error:
            raise TransferError(
                "Each seam group requires a flat integer vertex-index sequence."
            ) from error
        if (
            indices.ndim != 1
            or len(indices) < 2
            or not np.issubdtype(indices.dtype, np.integer)
        ):
            raise TransferError(
                "Each seam group requires at least two integer vertex indices."
            )
        if np.any(indices < 0) or np.any(indices >= len(vertices)):
            raise TransferError("Seam group references an invalid vertex index.")
        ids = indices.astype(np.int64).tolist()
        if len(set(ids)) != len(ids) or seen.intersection(ids):
            raise TransferError(
                "Seam groups must contain unique, disjoint vertex indices."
            )
        seen.update(ids)
        distance = float(
            np.max(np.linalg.norm(vertices[indices] - vertices[indices[0]], axis=1))
        )
        maximum = max(maximum, distance)
        if distance > tolerance:
            raise TransferError(
                "Declared seam vertices are not coincident within scale-relative tolerance.",
                {"group": ids, "distance": distance, "tolerance": tolerance},
            )
        pins = np.unique(attachments[indices][attachments[indices] >= 0])
        if len(pins) > 1:
            raise TransferError(
                "Conflicting explicit attachment pins in seam group.",
                {"group": ids, "pins": pins.tolist()},
            )
        representative[indices] = indices[0]
        validated.append(ids)
    first, inverse = np.unique(representative, return_inverse=True)
    prolongation = coo_matrix(
        (np.ones(len(vertices)), (np.arange(len(vertices)), inverse)),
        shape=(len(vertices), len(first)),
    ).tocsc()
    pins = np.full(len(first), -1, dtype=int)
    for i in np.flatnonzero(attachments >= 0):
        pins[inverse[i]] = attachments[i]
    return (
        prolongation,
        first,
        inverse,
        pins,
        {
            "explicit_seam_groups": validated,
            "seam_group_count": len(validated),
            "seam_member_vertices": len(seen),
            "seam_coincidence_tolerance": tolerance,
            "seam_max_rest_distance": maximum,
            "original_vertices": len(vertices),
            "quotient_vertices": len(first),
            "seam_policy": "Explicit source-index equivalence; original geometry and topology preserved; no automatic position weld.",
        },
    )


def transfer_weights(
    donor,
    garment_vertices,
    garment_triangles,
    *,
    max_distance,
    max_angle_degrees=DEFAULTS.garment_max_angle_degrees,
    max_influences=DEFAULTS.max_influences,
    method="harmonic",
    seam_tolerance=None,
    allowed_bone_indices=None,
    anchor_indices=None,
    anchor_weights=None,
    seam_groups=None,
    allow_unsupported_components=False,
):
    """Transfer bind weights, preserving vertex/bone order and topology.

    max_distance and seam_tolerance use caller coordinates. Normals must face
    outward consistently. seam_tolerance explicitly connects coincident/near
    duplicate vertices; it can bridge unrelated surfaces if chosen too large.
    Unsupported components fail with vertex/bounds diagnostics for repositioning,
    donor selection or an explicit attachment choice. Clipping graph-biharmonic
    or biharmonic negatives and normalizing unknown rows is a production
    deviation from the author's unbounded solve, and is measured in diagnostics.
    Trusted rows remain fixed until requested runtime influence pruning.
    This is not a bounded quadratic optimization.
    Explicit allowed_bone_indices restricts anatomical ownership. A geometric
    match with any forbidden donor influence is not trusted; it is inpainted
    only from permitted seeds. No automatic anatomical ownership is inferred.
    Paired anchor_indices/anchor_weights are explicit artist-authored Dirichlet
    constraints in full donor bone order. Rows must already sum to one; they
    override geometric confidence without inferring attachment, and remain
    fixed until the same requested runtime influence pruning as regular seeds.
    Explicit seam_groups declares source-index equivalence without changing
    geometry or triangles. It restricts the original energy to W=P Z, solves
    P.T Q P, and lifts identical rows. It is mutually exclusive with proximity
    seam_tolerance. Artist group anchors win; conflicting anchor rows or
    inconsistent trusted automatic rows fail instead of being averaged.
    With allow_unsupported_components, components without any trusted seed are
    excluded from the solve and returned as zero rows with resolved=False; the
    caller must complete them explicitly or fail. Seeded components are solved
    exactly as in the default mode.
    """
    started = perf_counter()
    v, f = _surface(garment_vertices, garment_triangles)
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise TransferError(
            "max_distance must be positive in the shared coordinate units."
        )
    if not np.isfinite(max_angle_degrees) or not 0 <= max_angle_degrees < 90:
        raise TransferError("Normal confidence angle must be in [0, 90) degrees.")
    if method not in ("harmonic", "graph_biharmonic", "biharmonic"):
        raise TransferError("Choose harmonic, graph_biharmonic or biharmonic.")
    if not isinstance(max_influences, (int, np.integer)) or max_influences < 1:
        raise TransferError("max_influences must be a positive integer.")
    if seam_groups is not None and seam_tolerance is not None:
        raise TransferError(
            "Choose explicit seam_groups or proximity seam_tolerance, not both."
        )
    quotient = (
        _seam_quotient(v, np.full(len(v), -1, dtype=int), seam_groups)
        if seam_groups is not None
        else None
    )
    allowed = None
    if allowed_bone_indices is not None:
        raw = np.asarray(allowed_bone_indices)
        if raw.ndim != 1 or not len(raw) or not np.issubdtype(raw.dtype, np.integer):
            raise TransferError(
                "Allowed bone indices must be a nonempty integer array."
            )
        if (
            raw.min() < 0
            or raw.max() >= donor.weights.shape[1]
            or len(np.unique(raw)) != len(raw)
        ):
            raise TransferError(
                "Allowed bone indices must be unique valid donor column indices."
            )
        allowed = raw.astype(np.int64)
    anchors = np.empty(0, dtype=np.int64)
    anchor_values = np.empty((0, donor.weights.shape[1]), dtype=float)
    if (anchor_indices is None) != (anchor_weights is None):
        raise TransferError("Artist anchors require both indices and weights.")
    if anchor_indices is not None:
        raw = np.asarray(anchor_indices)
        anchor_values = np.asarray(anchor_weights, dtype=float)
        if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
            raise TransferError(
                "Anchor indices must be a one-dimensional integer array."
            )
        if len(np.unique(raw)) != len(raw) or (
            len(raw) and (raw.min() < 0 or raw.max() >= len(v))
        ):
            raise TransferError(
                "Anchor vertex indices must be unique and in garment range."
            )
        if (
            anchor_values.shape != (len(raw), donor.weights.shape[1])
            or not np.isfinite(anchor_values).all()
            or np.any(anchor_values < 0)
            or not np.allclose(
                anchor_values.sum(axis=1), 1.0, rtol=0, atol=DEFAULTS.matrix_tolerance
            )
        ):
            raise TransferError(
                "Anchor weights must be finite nonnegative normalized rows in full donor bone order."
            )
        anchors = raw.astype(np.int64)
        if allowed is not None:
            forbidden = np.ones(donor.weights.shape[1], dtype=bool)
            forbidden[allowed] = False
            if np.any(anchor_values[:, forbidden] > 0):
                raise TransferError(
                    "Explicit artist anchor contains forbidden ownership bone weights; anchors are not filtered."
                )
    if quotient is not None and len(anchors):
        anchor_row = np.full(len(v), -1, dtype=int)
        anchor_row[anchors] = np.arange(len(anchors))
        for declared in quotient[4]["explicit_seam_groups"]:
            rows = anchor_row[declared]
            rows = rows[rows >= 0]
            if len(rows) and not all(
                np.array_equal(anchor_values[row], anchor_values[rows[0]])
                for row in rows
            ):
                raise TransferError(
                    "Conflicting explicit artist anchor rows in seam group.",
                    {"anchor_indices": anchors[rows].tolist()},
                )
    normals = _normals(v, f)
    nearest, bary, distances = donor.nearest(v)
    matching_seconds = perf_counter() - started
    donor_normals = _unit(
        np.einsum("ij,ijk->ik", bary, donor.normals[donor.faces[nearest]])
    )
    alignment = np.einsum("ij,ij->i", normals, donor_normals)
    matched = (
        (distances <= max_distance)
        & (alignment >= math.cos(math.radians(max_angle_degrees)))
        & (np.linalg.norm(normals, axis=1) > 0)
    )
    values = np.einsum("ij,ijk->ik", bary, donor.weights[donor.faces[nearest]])
    anatomical_rejected = 0
    if allowed is not None:
        forbidden = np.ones(values.shape[1], dtype=bool)
        forbidden[allowed] = False
        permitted_seed = ~np.any(values[:, forbidden] > 0, axis=1)
        anatomical_rejected = int(np.count_nonzero(matched & ~permitted_seed))
        matched &= permitted_seed
        # Restricted columns throughout solve, clipping, normalization and
        # pruning. Rejecting foreign seeds must not create an implicit pelvis
        # fallback or retain their foreign initial values at unknown vertices.
        values = values[:, allowed].copy()
    anchor_overridden_confidence = int(np.count_nonzero(~matched[anchors]))
    automatic_seed_vertices = int(matched.sum())
    values[anchors] = anchor_values if allowed is None else anchor_values[:, allowed]
    matched[anchors] = True
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    seams = np.empty((0, 2), dtype=int)
    if seam_tolerance is not None:
        if not np.isfinite(seam_tolerance) or seam_tolerance <= 0:
            raise TransferError("seam_tolerance must be positive or None.")
        seams = cKDTree(v).query_pairs(seam_tolerance, output_type="ndarray")
        edges = np.concatenate((edges, seams))
    edges.sort(axis=1)
    edges = np.unique(edges[edges[:, 0] != edges[:, 1]], axis=0)
    length = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    epsilon = max(
        np.linalg.norm(np.ptp(v, axis=0)) * DEFAULTS.topology_relative_tolerance,
        np.finfo(float).eps,
    )
    coefficients = 1 / np.maximum(length, epsilon)
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))
    adjacency = coo_matrix(
        (np.tile(coefficients, 2), (rows, cols)), shape=(len(v), len(v))
    ).tocsr()
    original_adjacency = adjacency
    original_matched = matched.copy() if quotient is not None else None
    if quotient is not None:
        prolongation, first, inverse, _, seam_diagnostics = quotient
        group_matched = np.asarray(prolongation.T @ matched.astype(int)).ravel() > 0
        group_values = np.zeros((len(first), values.shape[1]), dtype=values.dtype)
        first_seed = np.full(len(first), len(v), dtype=int)
        seed_ids = np.flatnonzero(matched)
        np.minimum.at(first_seed, inverse[seed_ids], seed_ids)
        group_values[group_matched] = values[first_seed[group_matched]]
        has_anchor = np.zeros(len(first), dtype=bool)
        has_anchor[inverse[anchors]] = True
        group_values[inverse[anchors]] = values[anchors]
        automatic_group_difference = 0.0
        for declared in seam_diagnostics["explicit_seam_groups"]:
            members = np.asarray(declared, dtype=int)
            group = inverse[members[0]]
            if has_anchor[group]:
                continue
            automatic = members[matched[members]]
            if not len(automatic):
                continue
            rows = values[automatic]
            difference = float(np.max(np.abs(rows - rows[0])))
            automatic_group_difference = max(automatic_group_difference, difference)
            if difference > DEFAULTS.matrix_tolerance:
                raise TransferError(
                    "Conflicting trustworthy automatic donor rows in seam group.",
                    {"seed_indices": automatic.tolist(), "max_difference": difference},
                )
        group_anchor_overridden = int(
            np.count_nonzero(
                matched
                & has_anchor[inverse]
                & np.any(
                    np.abs(values - group_values[inverse]) > DEFAULTS.matrix_tolerance,
                    axis=1,
                )
            )
        )
        group_seed_change = (
            float(np.max(np.abs(values[matched] - group_values[inverse[matched]])))
            if np.any(matched)
            else 0.0
        )
        values, matched = group_values, group_matched
        adjacency = (prolongation.T @ adjacency @ prolongation).tocsr()
    count, labels = connected_components(adjacency, directed=False)
    diagnostics = {
        "method": method,
        "donor_triangles": len(donor.faces),
        "donor_degenerate_triangles_ignored": donor.degenerate_faces,
        "vertices": len(v),
        "seed_vertices": int(matched.sum()),
        "inpainted_vertices": int((~matched).sum()),
        "components": int(count),
        "seam_edges": len(seams),
        "max_distance": float(max_distance),
        "max_angle_degrees": float(max_angle_degrees),
        "nearest_distance_max": float(distances.max()),
        "matching_seconds": matching_seconds,
        "artist_anchor_vertices": len(anchors),
        "automatic_seed_vertices": automatic_seed_vertices,
        "anchor_overridden_confidence_vertices": anchor_overridden_confidence,
        "anchor_source_policy": (
            "explicit_artist_rows_no_attachment_inference"
            if len(anchors)
            else "no_artist_anchors"
        ),
    }
    if allowed is not None:
        diagnostics.update(
            allowed_bone_indices=allowed.tolist(),
            anatomical_rejected_seed_vertices=anatomical_rejected,
            ownership_policy="explicit_allowed_bones_no_inference",
        )
    if quotient is not None:
        diagnostics.update(seam_diagnostics)
        propagated = matched[inverse] & ~original_matched
        diagnostics.update(
            seed_vertices=int(original_matched.sum()),
            inpainted_vertices=int((~original_matched).sum()),
            original_seed_vertices=int(original_matched.sum()),
            original_inpainted_vertices=int((~original_matched).sum()),
            quotient_seed_vertices=int(matched.sum()),
            quotient_unknown_vertices=int((~matched).sum()),
            group_seed_propagated_vertices=int(propagated.sum()),
            group_seed_propagated_indices=np.flatnonzero(propagated).tolist(),
            group_anchor_overridden_automatic_seed_vertices=group_anchor_overridden,
            automatic_group_agreement_max_difference=automatic_group_difference,
            group_fixed_seed_max_change_before_pruning=group_seed_change,
            quotient_factorizations=int(np.any(~matched)),
            seam_seed_policy="Exact artist group anchors override geometric rows; automatic trusted rows must agree within 1e-8.",
            seam_energy_policy="Original operator restricted by P.T Q P; original triangles and vertex order unchanged.",
        )
    unsupported = []
    seeded_components = np.bincount(labels[matched], minlength=count)
    for component in np.flatnonzero(seeded_components == 0):
        members = np.flatnonzero(labels == component)
        if quotient is not None:
            members = np.flatnonzero(labels[inverse] == component)
        unsupported.append(
            {
                "component": int(component),
                "vertices": len(members),
                "example_vertex": int(members[0]),
                "bounds_min": v[members].min(axis=0).tolist(),
                "bounds_max": v[members].max(axis=0).tolist(),
                "nearest_distance_min": float(distances[members].min()),
            }
        )
    if unsupported:
        diagnostics["unsupported_components"] = unsupported
        if not allow_unsupported_components:
            raise TransferError(
                "Garment components have no trustworthy donor seeds. Check placement, outward normals, "
                "donor surface selection, or choose explicit accessory attachment; no bone was guessed.",
                diagnostics,
            )
        diagnostics["unsupported_policy"] = (
            "returned_unresolved_for_explicit_caller_completion"
        )
    supported = seeded_components[labels] > 0
    unknown, known = np.flatnonzero(~matched & supported), np.flatnonzero(matched)
    solve_started = perf_counter()
    if len(unknown):
        laplacian = (
            diags(np.asarray(original_adjacency.sum(axis=1)).ravel())
            - original_adjacency
        )
        operator = laplacian
        if method == "biharmonic":
            if len(seams):
                raise TransferError(
                    "Biharmonic seam coupling needs a welded solver mesh and explicit vertex mapping; use harmonic with seam_tolerance or supply welded triangles.",
                    diagnostics,
                )
            operator = _cotangent_voronoi_operator(v, f)
        if method == "graph_biharmonic":
            # Length-scaled combination of graph first/second derivative energies.
            scale = (
                float(np.median(length[length > 0])) if np.any(length > 0) else epsilon
            )
            operator = laplacian + scale * (laplacian @ laplacian)
        if quotient is not None:
            diagnostics["original_operator_nnz"] = int(operator.nnz)
            operator = (prolongation.T @ operator @ prolongation).tocsr()
            diagnostics["quotient_operator_nnz"] = int(operator.nnz)
        system = operator[unknown][:, unknown].tocsc()
        rhs = -operator[unknown][:, known] @ values[known]
        try:
            values[unknown] = splu(system).solve(rhs)
        except RuntimeError as exc:
            raise TransferError(
                "Inpainting factorization failed; inspect degenerate garment topology.",
                diagnostics,
            ) from exc
        residual = np.max(np.abs(system @ values[unknown] - rhs)) / max(
            1.0, float(np.max(np.abs(rhs)))
        )
        diagnostics["relative_solve_residual"] = float(residual)
        if not np.isfinite(residual) or residual > DEFAULTS.linear_residual_tolerance:
            raise TransferError(
                "Inpainting solve failed its residual check.", diagnostics
            )
    diagnostics["negative_values_clipped"] = int(
        np.count_nonzero(values < -DEFAULTS.negative_weight_roundoff)
    )
    if not np.isfinite(values).all():
        raise TransferError("Inpainting produced nonfinite weights.", diagnostics)
    original_seeds = values[known].copy()
    before_correction = values[unknown].copy()
    values[unknown] = np.maximum(values[unknown], 0)
    # Rows of unseeded components hold no solved value; never export their
    # nearest-donor initial guesses.
    values[~supported] = 0
    if np.any(values[supported].sum(axis=1) <= 0):
        raise TransferError(
            "Inpainting produced vertices without positive influence.", diagnostics
        )
    values[unknown] /= values[unknown].sum(axis=1, keepdims=True)
    diagnostics["inpainting_postprocess_max_change"] = (
        float(np.max(np.abs(values[unknown] - before_correction)))
        if len(unknown)
        else 0.0
    )
    diagnostics["seed_change_before_pruning"] = float(
        np.max(np.abs(values[known] - original_seeds), initial=0)
    )
    keep = min(max_influences, values.shape[1])
    before = values.copy()
    if keep < values.shape[1]:
        order = np.argsort(-values, axis=1, kind="stable")[:, :keep]
        pruned = np.zeros_like(values)
        np.put_along_axis(
            pruned, order, np.take_along_axis(values, order, axis=1), axis=1
        )
        values = pruned / np.maximum(
            pruned.sum(axis=1, keepdims=True), np.finfo(float).tiny
        )
    diagnostics["max_pruned_mass"] = float(
        np.max(np.sum(np.where(values == 0, before, 0), axis=1))
    )
    diagnostics["max_influences"] = keep
    diagnostics["accepted_seed_indices"] = (
        np.flatnonzero(original_matched).tolist()
        if quotient is not None
        else known.tolist()
    )
    resolved = supported
    if quotient is not None:
        diagnostics["quotient_accepted_seed_indices"] = known.tolist()
        values = values[inverse]
        resolved = supported[inverse]
    diagnostics["solve_and_postprocess_seconds"] = perf_counter() - solve_started
    diagnostics["total_seconds"] = perf_counter() - started
    if allowed is not None:
        expanded = np.zeros((len(v), donor.weights.shape[1]), dtype=values.dtype)
        expanded[:, allowed] = values
        values = expanded
    if not allow_unsupported_components:
        return TransferResult(values, diagnostics)
    diagnostics["unresolved_vertices"] = int(np.count_nonzero(~resolved))
    return TransferResult(
        values, diagnostics, resolved=np.asarray(resolved, dtype=bool)
    )
