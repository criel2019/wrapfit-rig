# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Read-only, world-axis volume checks for editable anatomical landmarks.

Intersections are paired per surface component, so a ray through two separated
limbs does not mistake the gap for body volume. This is an independent tool
implementation of the documented joint-depth workflow, not recovered SDK code.
"""

try:
    from parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS
import numpy as np


class JointSurface:
    def __init__(self, vertices, triangles):
        self.vertices = np.asarray(vertices, dtype=float)
        self.faces = np.asarray(triangles, dtype=np.int64)
        v, f = self.vertices, self.faces
        if (
            v.ndim != 2
            or v.shape[1] != 3
            or not np.isfinite(v).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or not len(f)
            or f.min() < 0
            or f.max() >= len(v)
        ):
            raise ValueError(
                "Joint placement checks require finite vertices and valid triangles."
            )
        self.size = float(np.ptp(v, axis=0).max())
        if self.size <= DEFAULTS.absolute_geometry_tolerance:
            raise ValueError("Body has no spatial extent.")
        self.tolerance = max(
            self.size * DEFAULTS.surface_relative_tolerance,
            DEFAULTS.surface_absolute_tolerance,
        )
        _, inverse = np.unique(
            np.round(v / (self.size * DEFAULTS.topology_relative_tolerance)).astype(
                np.int64
            ),
            axis=0,
            return_inverse=True,
        )
        welded = inverse[f]
        edges = np.sort(
            np.vstack((welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]])), axis=1
        )
        vertex_count = int(inverse.max()) + 1
        codes, counts = np.unique(
            edges[:, 0] * vertex_count + edges[:, 1], return_counts=True
        )
        unique_edges = np.column_stack((codes // vertex_count, codes % vertex_count))
        parent = np.arange(int(inverse.max()) + 1)

        def root(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        try:
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
        except ImportError:
            # The standalone Blender adapter deliberately does not bundle SciPy.
            for a, b in unique_edges:
                a, b = root(int(a)), root(int(b))
                if a != b:
                    parent[b] = a
            roots = np.asarray([root(i) for i in range(len(parent))])
            _, components = np.unique(roots, return_inverse=True)
        else:
            _, components = connected_components(
                coo_matrix(
                    (
                        np.ones(len(unique_edges)),
                        (unique_edges[:, 0], unique_edges[:, 1]),
                    ),
                    shape=(vertex_count, vertex_count),
                ),
                directed=False,
            )
        self.components = components[welded[:, 0]]
        self.closed = np.ones(int(components.max()) + 1, dtype=bool)
        self.closed[components[unique_edges[counts != 2, 0]]] = False
        degenerate = (
            (welded[:, 0] == welded[:, 1])
            | (welded[:, 1] == welded[:, 2])
            | (welded[:, 2] == welded[:, 0])
        )
        self.closed[self.components[degenerate]] = False
        self.a = v[f[:, 0]]
        self.e1, self.e2 = v[f[:, 1]] - self.a, v[f[:, 2]] - self.a
        self.lower = np.minimum(np.minimum(self.a, self.a + self.e1), self.a + self.e2)
        self.upper = np.maximum(np.maximum(self.a, self.a + self.e1), self.a + self.e2)
        self.component_lower = np.full((len(self.closed), 3), np.inf)
        self.component_upper = np.full((len(self.closed), 3), -np.inf)
        np.minimum.at(self.component_lower, self.components, self.lower)
        np.maximum.at(self.component_upper, self.components, self.upper)
        # Reflected objects are handled on this analysis copy only.
        centred = v - (v.min(axis=0) + v.max(axis=0)) / 2
        volumes = np.bincount(
            self.components,
            weights=np.einsum(
                "ij,ij->i",
                centred[f[:, 0]],
                np.cross(centred[f[:, 1]], centred[f[:, 2]]),
            ),
        )
        self.orientation = np.where(volumes[self.components] < 0, -1.0, 1.0)

    def axis_intervals(self, point, axis):
        point = np.asarray(point, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all() or axis not in (0, 1, 2):
            raise ValueError("Provide finite world XYZ and an X, Y or Z axis.")
        direction = np.eye(3)[axis]
        # Exact projected triangle bounds reject impossible axis-ray hits.
        # Retain the barycentric tolerance at triangle edges and UV seams.
        transverse = [a for a in range(3) if a != axis]
        # Both barycentric coordinates may extend by the accepted tolerance.
        margin = 2 * self.size * DEFAULTS.surface_barycentric_tolerance
        candidates = np.flatnonzero(
            np.all(
                (self.lower[:, transverse] <= point[transverse] + margin)
                & (self.upper[:, transverse] >= point[transverse] - margin),
                axis=1,
            )
        )
        e1, e2 = self.e1[candidates], self.e2[candidates]
        h = np.cross(direction, e2)
        det = np.einsum("ij,ij->i", e1, h)
        valid = (
            np.abs(det)
            > self.size * self.size * DEFAULTS.surface_determinant_relative_tolerance
        )
        inverse = np.zeros(len(det))
        inverse[valid] = 1.0 / det[valid]
        offset = point - self.a[candidates]
        u = inverse * np.einsum("ij,ij->i", offset, h)
        q = np.cross(offset, e1)
        w = inverse * (q @ direction)
        distance = inverse * np.einsum("ij,ij->i", e2, q)
        valid &= (
            (u >= -DEFAULTS.surface_barycentric_tolerance)
            & (w >= -DEFAULTS.surface_barycentric_tolerance)
            & (u + w <= 1 + DEFAULTS.surface_barycentric_tolerance)
        )
        indices = np.flatnonzero(valid)
        layers, ambiguous = [], []
        for component in np.unique(self.components[candidates[indices]]):
            hits = indices[self.components[candidates[indices]] == component]
            hits = hits[np.argsort(distance[hits])]
            values = distance[hits] + point[axis]
            signs = -np.sign(det[hits]) * self.orientation[candidates[hits]]
            events = []
            begin = 0
            for end in range(1, len(hits) + 1):
                if end == len(hits) or values[end] - values[begin] > self.tolerance:
                    sign = int(np.sign(np.mean(signs[begin:end])))
                    if sign:
                        events.append((float(np.mean(values[begin:end])), sign))
                    begin = end
            winding, entry = 0, None
            reliable = bool(self.closed[component])
            for value, sign in events:
                before = winding
                winding -= sign
                if winding < 0:
                    reliable = False
                if before == 0 and winding > 0:
                    entry = value
                elif before > 0 and winding == 0 and entry is not None:
                    layers.append((entry, value))
                    entry = None
            if winding != 0 or not reliable:
                ambiguous.append(int(component))
        # A union of overlapping closed parts is still volume; disjoint parts
        # remain separate intervals rather than an envelope around empty space.
        # An open component may have no face on this ray at all. That missing
        # observation cannot establish that a point in its bounds is outside.
        # Bounds supply uncertainty only, never enclosure or a projection.
        unobserved_open = np.flatnonzero(
            (~self.closed)
            & np.all(point >= self.component_lower - self.tolerance, axis=1)
            & np.all(point <= self.component_upper + self.tolerance, axis=1)
        )
        observed = set(self.components[candidates[indices]].tolist())
        unobserved_open = [int(c) for c in unobserved_open if int(c) not in observed]
        ambiguous = sorted(set(ambiguous).union(unobserved_open))
        intervals = []
        for low, high in sorted(layers):
            if intervals and low <= intervals[-1][1] + self.tolerance:
                intervals[-1][1] = max(intervals[-1][1], high)
            else:
                intervals.append([low, high])
        return {
            "intervals": intervals,
            "layers": [list(x) for x in sorted(layers)],
            "ambiguous_components": ambiguous,
            "unobserved_open_components": unobserved_open,
        }

    def midpoint(self, point, axis=1, mode="NEAREST"):
        result = self.axis_intervals(point, axis)
        intervals = result["intervals"]
        if not intervals or result["ambiguous_components"]:
            raise ValueError(
                "No unambiguous enclosing surface interval on the selected axis."
            )
        if mode == "WHOLE":
            low, high = intervals[0][0], intervals[-1][1]
        elif mode == "FRONT":
            low, high = intervals[0]
        elif mode == "BACK":
            low, high = intervals[-1]
        elif mode == "NEAREST":
            coordinate = float(point[axis])
            low, high = min(
                intervals,
                key=lambda x: (
                    max(x[0] - coordinate, coordinate - x[1], 0.0),
                    x[1] - x[0],
                ),
            )
        else:
            raise ValueError("Unknown depth placement mode.")
        moved = np.asarray(point, dtype=float).copy()
        moved[axis] = (low + high) / 2
        return moved

    def audit(self, points):
        joints = {}
        for name, point in points.items():
            # Surface endpoints and orientation handles intentionally sit on or
            # outside the skin; they are not anatomical joint pivots.
            if name.endswith(("_normal", "_thumb_side", "_tip", "_top")) or any(
                name.endswith(digit + "4")
                for digit in ("thumb", "index", "middle", "ring", "little")
            ):
                continue
            axes = {}
            for axis, label in enumerate("XYZ"):
                result = self.axis_intervals(point, axis)
                enclosed = any(
                    low - self.tolerance <= point[axis] <= high + self.tolerance
                    for low, high in result["intervals"]
                )
                axes[label] = {
                    **result,
                    "enclosed": enclosed,
                    "status": (
                        "needs_review"
                        if result["ambiguous_components"]
                        else "inside"
                        if enclosed
                        else "outside"
                    ),
                }
            statuses = [axis["status"] for axis in axes.values()]
            status = (
                "outside"
                if "outside" in statuses
                else "needs_review"
                if "needs_review" in statuses
                else "inside"
            )
            joints[name] = {"position": list(point), "status": status, "axes": axes}
        return {
            "method": "per-component signed surface intervals on world X/Y/Z",
            "coordinate_system": "world X/Y/Z, Z up, character front -Y",
            "joints": joints,
            "outside": [n for n, j in joints.items() if j["status"] == "outside"],
            "needs_review": [
                n for n, j in joints.items() if j["status"] == "needs_review"
            ],
            "inside_count": sum(j["status"] == "inside" for j in joints.values()),
            "original_mesh_changed": False,
            "anatomical_position_accepted": False,
        }

    def project_automatic_pivots(self, points):
        """Correct an automatic draft against original surface intervals.

        Choose the shortest valid axis-section midpoint displacement. This
        constrains the draft to observed volume; it does not certify anatomy.
        Call only during automatic initialization, never when applying edits.
        """
        result = {name: list(point) for name, point in points.items()}
        before = self.audit(result)
        edits = {}
        for name in before["outside"]:
            point = np.asarray(result[name], dtype=float)
            candidates = []
            for axis in range(3):
                try:
                    candidate = self.midpoint(point, axis, "NEAREST")
                except ValueError:
                    continue
                check = self.audit({name: candidate})["joints"][name]
                # The chosen interval itself is unambiguous. An open seam
                # elsewhere in its connected component can still mark the
                # other views as needs_review despite three observed enclosing
                # intervals. Accept that measured enclosure, retaining the
                # topology warning in the final audit; never accept a missing
                # interval or a candidate outside any view.
                if check["status"] == "inside" or (
                    check["status"] == "needs_review"
                    and all(view["enclosed"] for view in check["axes"].values())
                ):
                    candidates.append(
                        (float(np.linalg.norm(candidate - point)), axis, candidate)
                    )
            if candidates:
                distance, axis, candidate = min(
                    candidates, key=lambda item: (item[0], item[1])
                )
                result[name] = candidate.tolist()
                edits[name] = {
                    "before": point.tolist(),
                    "after": candidate.tolist(),
                    "axis": "XYZ"[axis],
                    "distance": distance,
                }
        after = self.audit(result) if edits else before
        return result, {
            "method": "nearest_valid_original_surface_section_midpoint",
            "corrected_pivots": edits,
            "outside": after["outside"],
            "needs_review": after["needs_review"],
            "artist_edits_changed": False,
        }
