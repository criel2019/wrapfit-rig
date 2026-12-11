"""Exact nearest point on a triangle mesh, replacing Blender's BVHTree.

The rest of this package is pure NumPy/SciPy; this module removes the last
Blender dependency, so the engine runs in a plain Python environment and in
containers. It reproduces `BVHTree.FromPolygons(...).find_nearest(p)`: the
same closest point, the same face index, and the same face normal.

The search is a cKDTree over triangle centroids followed by an exact
point-to-triangle test on the candidates. A centroid being far away does not
by itself rule its triangle out, so the search radius carries the triangles'
reach; every triangle that could win is tested, and the result is exact
rather than approximate.
"""

from itertools import chain

import numpy as np
from scipy.spatial import cKDTree

from .core import points3


class SurfaceProbe:
    """Result of a nearest-surface lookup, one row per query point."""

    __slots__ = ("location", "normal", "face", "distance", "signed_distance")

    def __init__(self, location, normal, face, distance, signed_distance):
        self.location = location
        self.normal = normal
        self.face = face
        self.distance = distance
        self.signed_distance = signed_distance


def closest_on_triangles(p, a, b, c):
    """Closest point on each triangle (a, b, c) to the matching point in p.

    Ericson's region test, vectorized. Vertex and edge regions overwrite the
    interior solution last, so a point outside the triangle never returns a
    barycentric combination from outside it.
    """
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    denominator = 1.0 / np.maximum(va + vb + vc, 1e-30)
    result = a + ab * (vb * denominator)[..., None] + ac * (vc * denominator)[..., None]

    on_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = np.where(on_ab, d1 / np.where(d1 - d3 == 0, 1e-30, d1 - d3), 0.0)
    result = np.where(on_ab[..., None], a + ab * t[..., None], result)

    on_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = np.where(on_ac, d2 / np.where(d2 - d6 == 0, 1e-30, d2 - d6), 0.0)
    result = np.where(on_ac[..., None], a + ac * t[..., None], result)

    on_bc = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    span = (d4 - d3) + (d5 - d6)
    t = np.where(on_bc, (d4 - d3) / np.where(span == 0, 1e-30, span), 0.0)
    result = np.where(on_bc[..., None], b + (c - b) * t[..., None], result)

    at_a = (d1 <= 0) & (d2 <= 0)
    result = np.where(at_a[..., None], a, result)
    at_b = (d3 >= 0) & (d4 <= d3)
    result = np.where(at_b[..., None], b, result)
    at_c = (d6 >= 0) & (d5 <= d6)
    result = np.where(at_c[..., None], c, result)
    return result


class NearestSurface:
    """The three shapes the solvers ask a target surface for.

    A subclass supplies `probe`; the solvers take these adapters. Both the
    triangle-mesh and the point-cloud target answer the same questions, so
    either can be passed anywhere the other is accepted.
    """

    def __call__(self, points, chunk=4096):
        """Closest points only. Drop-in for `fit_surface`'s `nearest`."""
        return self.probe(points, chunk).location

    def contact(self, points, chunk=4096):
        """(closest point, normal). Drop-in for `resolve_body_contacts`."""
        found = self.probe(points, chunk)
        return found.location, found.normal

    def shell(self, points, chunk=4096):
        """(closest point, normal, signed distance).

        Drop-in for both of `fit_shell`'s surfaces: its `query` and its
        `contact_query`. `resolve_body_contacts` wants `contact` instead.
        """
        found = self.probe(points, chunk)
        return found.location, found.normal, found.signed_distance


class SurfaceQuery(NearestSurface):
    """Nearest point, face and normal on a fixed triangle mesh.

    A triangle can beat a known distance d only if its centroid lies within
    d plus its own reach, the distance from its centroid to its farthest
    corner. One global reach would be set by the single largest triangle and
    would rule almost nothing out, so triangles are grouped into octaves of
    reach and each group is searched within its own radius.

    So the search is: a nearest-centroid pass for an upper bound, then one
    radius query per octave that returns exactly the triangles still able to
    beat it. `candidates` only widens the first pass; correctness does not
    depend on it.
    """

    OCTAVES = 8
    CANDIDATES_PER_PASS = 2_000_000

    def __init__(self, positions, faces, candidates=4):
        self.positions = points3(positions, "surface positions")
        self.faces = np.asarray(faces, dtype=np.int64)
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError("faces must be an (F, 3) triangle array")
        if len(self.faces) == 0:
            raise ValueError("The surface has no triangles")
        if self.faces.min() < 0 or self.faces.max() >= len(self.positions):
            raise ValueError("faces reference vertices outside the position array")
        if candidates < 1:
            raise ValueError("candidates must be positive")
        self.candidates = int(candidates)
        self._triangles = self.positions[self.faces]
        self._centroids = self._triangles.mean(axis=1)
        self._tree = cKDTree(self._centroids)
        reach = np.linalg.norm(self._triangles - self._centroids[:, None], axis=2).max(
            axis=1
        )
        self._groups = self._octave_groups(reach)
        edge1 = self._triangles[:, 1] - self._triangles[:, 0]
        edge2 = self._triangles[:, 2] - self._triangles[:, 0]
        normals = np.cross(edge1, edge2)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        if float(length.min()) <= 0:
            raise ValueError("The surface has a degenerate triangle")
        self._face_normals = normals / length

    def _octave_groups(self, reach):
        """Triangles bucketed by reach, smallest bucket first.

        Each bucket carries the largest reach it contains, which is the only
        bound its own pruning needs. Small-reach buckets prune hard and are
        visited first, so the bound is already tight when the coarse buckets
        are reached.
        """
        largest = float(reach.max())
        octave = np.floor(np.log2(largest / np.maximum(reach, largest * 1e-12)))
        octave = np.clip(octave, 0, self.OCTAVES - 1).astype(np.int64)
        groups = []
        for level in range(self.OCTAVES - 1, -1, -1):
            ids = np.flatnonzero(octave == level)
            if not len(ids):
                continue
            groups.append((ids, cKDTree(self._centroids[ids]), float(reach[ids].max())))
        return groups

    def probe(self, points, chunk=4096):
        """Nearest surface point for every row of `points`."""
        points = points3(points, "query points")
        count = len(points)
        location = np.empty((count, 3))
        face = np.empty(count, dtype=np.int64)
        for start in range(0, count, chunk):
            block = points[start : start + chunk]
            block_location, block_face = self._solve(block)
            location[start : start + chunk] = block_location
            face[start : start + chunk] = block_face
        normal = self._face_normals[face]
        offset = points - location
        distance = np.linalg.norm(offset, axis=1)
        return SurfaceProbe(
            location, normal, face, distance, np.einsum("ij,ij->i", offset, normal)
        )

    def _solve(self, block):
        best = np.full(len(block), np.inf)
        location = np.zeros((len(block), 3))
        face = np.zeros(len(block), dtype=np.int64)
        # A nearest-centroid pass first. It usually returns the answer outright,
        # and always returns an upper bound tight enough to keep the radius
        # queries below down to a handful of triangles each.
        rows = np.arange(len(block))
        ids = self._nearest_ids(self._tree, block, self.candidates)
        self._absorb(
            block, np.repeat(rows, ids.shape[1]), ids.ravel(), best, location, face
        )
        for group, tree, bound in self._groups:
            # Everything in this group that could still beat `best`, and nothing
            # else. No iteration: the radius is already the proof.
            radius = best + bound
            counts = tree.query_ball_point(
                block, radius, workers=-1, return_length=True
            )
            if not counts.any():
                continue
            # A query point far from the mesh has a large `best`, so its radius
            # can sweep up most of the group. Counting first costs one extra
            # traversal and keeps the triangle test from allocating gigabytes.
            for first, last in self._budgeted(counts):
                found = tree.query_ball_point(
                    block[first:last],
                    radius[first:last],
                    workers=-1,
                    return_sorted=False,
                )
                part = counts[first:last]
                local = np.fromiter(
                    chain.from_iterable(found), np.int64, int(part.sum())
                )
                if not len(local):
                    continue
                self._absorb(
                    block,
                    np.repeat(rows[first:last], part),
                    group[local],
                    best,
                    location,
                    face,
                )
        return location, face

    def _budgeted(self, counts):
        """Split a block into spans of at most CANDIDATES_PER_PASS triangles.

        Usually one span covers everything, so this is one `searchsorted`.
        """
        running = np.cumsum(counts)
        spans = []
        first = 0
        while first < len(counts):
            last = int(
                np.searchsorted(
                    running,
                    running[first] - counts[first] + self.CANDIDATES_PER_PASS,
                    "right",
                )
            )
            spans.append((first, max(last, first + 1)))
            first = spans[-1][1]
        return spans

    @staticmethod
    def _nearest_ids(tree, points, k):
        """The k nearest centroids, as an (N, k) index array."""
        # Asking for more neighbours than the tree holds pads the result with
        # an out-of-range index, so never ask for more than it has.
        k = min(k, tree.n)
        ids = tree.query(points, k=k, workers=-1)[1]
        return ids[:, None] if k == 1 else ids

    def _absorb(self, block, rows, ids, best, location, face):
        """Keep, per point, whichever candidate triangle beats the running best.

        `rows` and `ids` are flat and parallel, so one point may appear any
        number of times and different points may carry different numbers of
        candidates.
        """
        points = block[rows]
        corners = self._triangles[ids]
        candidate = closest_on_triangles(
            points, corners[:, 0], corners[:, 1], corners[:, 2]
        )
        distance = np.linalg.norm(candidate - points, axis=1)
        # Sorting by point, then by distance, puts each point's winner first.
        order = np.lexsort((distance, rows))
        ordered = rows[order]
        pick = order[
            np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))
        ]
        target = rows[pick]
        improved = distance[pick] < best[target]
        pick, target = pick[improved], target[improved]
        best[target] = distance[pick]
        location[target] = candidate[pick]
        face[target] = ids[pick]
