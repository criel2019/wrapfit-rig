# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Geometry observations for editable placement-surface recommendations.

This is a conservative part inventory, not semantic segmentation or anatomical
certification.  It never reads a source skeleton or skin weights.  Original
node provenance groups material primitives; source geometry is never welded or
changed.  Exact-position quotienting below is local to the observations.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _cycles(points, edges):
    if not len(edges):
        return []
    edges = np.asarray(edges, dtype=np.int64)
    _, labels = connected_components(
        coo_matrix((np.ones(len(edges)), edges.T), shape=(len(points), len(points))),
        directed=False,
    )
    result = []
    for label in np.unique(labels[np.unique(edges)]):
        selected = np.flatnonzero(labels == label)
        local = edges[labels[edges[:, 0]] == label]
        if len(selected) < 3 or len(local) != len(selected):
            continue
        counts = np.bincount(local.ravel(), minlength=len(points))
        if np.any(counts[selected] != 2):
            continue
        adjacency = {}
        for a, b in local:
            adjacency.setdefault(int(a), []).append(int(b))
            adjacency.setdefault(int(b), []).append(int(a))
        order = [int(selected[0])]
        previous = -1
        for _ in range(len(selected) - 1):
            current = order[-1]
            following = next(i for i in adjacency[current] if i != previous)
            order.append(following)
            previous = current
        result.append(points[order])
    return result


class _Surface:
    def __init__(self, parts):
        self.parts = parts
        offsets = np.cumsum([0] + [len(p["vertices"]) for p in parts])
        original = np.concatenate([p["vertices"] for p in parts])
        faces = np.concatenate(
            [p["triangles"] + offsets[i] for i, p in enumerate(parts)]
        )
        self.vertices, inverse = np.unique(original, axis=0, return_inverse=True)
        self.faces = inverse[faces]
        self.bounds = np.stack([original.min(0), original.max(0)])
        t = original[faces]
        area = (
            np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
        )
        total = float(area.sum())
        self.centroid = (
            (area[:, None] * t.mean(1)).sum(0) / total if total else original.mean(0)
        )
        second = (
            (
                np.einsum("t,tij,tik->jk", area, t, t)
                + np.einsum("t,tj,tk->jk", area, t.sum(1), t.sum(1))
            )
            / (12 * total)
            if total
            else np.zeros((3, 3))
        )
        covariance = second - np.outer(self.centroid, self.centroid)
        self.score = float(
            np.sqrt(max(0.0, np.linalg.det(covariance[np.ix_([0, 2], [0, 2])])))
        )
        self.area = total
        self.edges, face_edges, counts = np.unique(
            np.sort(self.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        self.face_edges = face_edges.reshape(-1, 3)
        self.ports = _cycles(self.vertices, self.edges[counts == 1])
        self._sections = {}

    def section(self, z):
        z = float(z)
        if z in self._sections:
            return self._sections[z]
        a, b = self.vertices[self.edges[:, 0]], self.vertices[self.edges[:, 1]]
        crossed = np.flatnonzero((a[:, 2] < z) != (b[:, 2] < z))
        if len(crossed) < 3:
            return []
        points = a[crossed] + ((z - a[crossed, 2]) / (b[crossed, 2] - a[crossed, 2]))[
            :, None
        ] * (b[crossed] - a[crossed])
        indices = np.full(len(self.edges), -1)
        indices[crossed] = np.arange(len(crossed))
        rows = indices[self.face_edges]
        rows = rows[(rows >= 0).sum(1) == 2]
        segments = rows[rows >= 0].reshape(-1, 2)
        loops = _cycles(points, segments)
        self._sections[z] = loops
        return loops

    def component_labels(self):
        if not hasattr(self, "_component_labels"):
            _, self._component_labels = connected_components(
                coo_matrix(
                    (np.ones(len(self.edges)), self.edges.T),
                    shape=(len(self.vertices), len(self.vertices)),
                ),
                directed=False,
            )
        return self._component_labels

    def section_plane(self, point, normal, *, component=None):
        """Original crossed-edge loops in a port's measured plane."""
        a, b = self.vertices[self.edges[:, 0]], self.vertices[self.edges[:, 1]]
        da, db = (a - point) @ normal, (b - point) @ normal
        crossed = np.flatnonzero((da < 0) != (db < 0))
        if len(crossed) < 3:
            return []
        points = a[crossed] + (da[crossed] / (da[crossed] - db[crossed]))[:, None] * (
            b[crossed] - a[crossed]
        )
        indices = np.full(len(self.edges), -1)
        indices[crossed] = np.arange(len(crossed))
        face_edges = self.face_edges
        if component is not None:
            face_edges = face_edges[
                self.component_labels()[self.faces[:, 0]] == component
            ]
        rows = indices[face_edges]
        rows = rows[(rows >= 0).sum(1) == 2]
        return _cycles(points, rows[rows >= 0].reshape(-1, 2))

    def witness(self):
        # Fixed observation resolution, not a physical skin-transition width.
        levels = np.linspace(self.bounds[0, 2], self.bounds[1, 2], 66)[1:-1]
        center = self.bounds[:, 0].mean()
        paired, central = [], []
        for z in levels:
            loops = self.section(z)
            if any(p[:, 0].max() < center for p in loops) and any(
                p[:, 0].min() > center for p in loops
            ):
                paired.append(float(z))
            if any(p[:, 0].min() < center < p[:, 0].max() for p in loops):
                central.append(float(z))
        return {
            "bilateral_lower_then_central": bool(
                paired and central and min(paired) < min(central)
            ),
            "bilateral_range": [min(paired), max(paired)] if paired else None,
            "central_range": [min(central), max(central)] if central else None,
            "section_samples": len(levels),
            "closed_boundary_ports": len(self.ports),
        }


def _inside(point, polygon):
    x, y = point
    a, b = polygon[:, :2], np.roll(polygon[:, :2], -1, axis=0)
    dy = b[:, 1] - a[:, 1]
    hit = (a[:, 1] > y) != (b[:, 1] > y)
    ids = np.flatnonzero(hit)
    return bool(
        np.count_nonzero(
            x < a[ids, 0] + (y - a[ids, 1]) * (b[ids, 0] - a[ids, 0]) / dy[ids]
        )
        % 2
    )


def _area(polygon):
    p = polygon[:, :2]
    return float(
        abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))) / 2
    )


def _port_frame(loop):
    center = loop.mean(0)
    _, _, basis = np.linalg.svd(loop - center, full_matrices=False)
    return center, basis[:2].T, basis[-1]


def _missing_port_covers(surfaces, chosen):
    """Observe a connected replacement between two still-open body ports.

    A single nearby contact cannot activate this rule. The candidate must have
    two actual boundary loops in one original component and provide a closed
    section across a gap where the selected originals provide none.
    """
    ports = [
        (key, i, loop, *_port_frame(loop))
        for key in chosen
        for i, loop in enumerate(surfaces[key].ports)
    ]
    observations = {}
    for key, surface in surfaces.items():
        if key in chosen:
            continue
        labels = surface.component_labels()
        matches = []
        for i, loop in enumerate(surface.ports):
            center, basis, normal = _port_frame(loop)
            compatible = []
            for other, j, target, tc, tb, tn in ports:
                if _inside((tc - center) @ basis, (loop - center) @ basis) and _inside(
                    (center - tc) @ tb, (target - tc) @ tb
                ):
                    compatible.append(
                        (
                            float(np.linalg.norm(center - tc)),
                            other,
                            j,
                            tc,
                            float(abs(normal @ tn)),
                        )
                    )
            if compatible:
                distance, other, j, tc, alignment = min(
                    compatible, key=lambda row: row[:3]
                )
                vertex = int(
                    np.argmin(np.linalg.norm(surface.vertices - loop[0], axis=1))
                )
                matches.append(
                    (i, int(labels[vertex]), distance, other, j, tc, alignment)
                )
        for ai, a in enumerate(matches):
            for b in matches[ai + 1 :]:
                if a[1] != b[1] or (a[3], a[4]) == (b[3], b[4]):
                    continue
                direction = b[5] - a[5]
                gap = float(np.linalg.norm(direction))
                if gap <= a[2] + b[2]:
                    continue
                direction /= gap
                midpoint = (a[5] + b[5]) / 2
                axis = np.eye(3)[np.argmin(abs(direction))]
                u = np.cross(direction, axis)
                u /= np.linalg.norm(u)
                basis = np.column_stack((u, np.cross(direction, u)))

                def encloses(candidate, component=None):
                    return any(
                        _inside(np.zeros(2), (loop - midpoint) @ basis)
                        for loop in candidate.section_plane(
                            midpoint, direction, component=component
                        )
                    )

                if not encloses(surface, a[1]) or any(
                    encloses(surfaces[k]) for k in chosen
                ):
                    continue
                pair = tuple(sorted(((a[3], a[4]), (b[3], b[4]))))
                receipt = {
                    "reason": "observed_two_port_replacement_coverage",
                    "confidence": "low",
                    "source_component": a[1],
                    "candidate_ports": [a[0], b[0]],
                    "selected_ports": [list(pair[0]), list(pair[1])],
                    "selected_port_centers": [a[5].tolist(), b[5].tolist()],
                    "endpoint_distances": [a[2], b[2]],
                    "port_normal_alignments": [a[6], b[6]],
                    "gap_length": gap,
                    "gap_midpoint": midpoint.tolist(),
                    "original_component_path": True,
                    "selected_gap_section_empty": True,
                }
                cost = a[2] + b[2]
                if pair not in observations or cost < observations[pair][0]:
                    observations[pair] = (cost, key, receipt)
    result = {}
    for _, key, receipt in observations.values():
        if key not in result or sum(receipt["endpoint_distances"]) < sum(
            result[key]["endpoint_distances"]
        ):
            result[key] = receipt
    return result


def _joint_socket_companions(surfaces, chosen, core, witnesses):
    """Observe a multi-joint shell that fills sockets in a plated body.

    This is a placement recommendation, not rigid attachment evidence.  Every
    accepted contact joins opposing pieces of the selected original surface;
    contacts must occur on both sides above and below its central section.
    """
    from joint_features import spherical_components

    base = surfaces[core]
    central = witnesses[core]["central_range"]
    if central is None:
        return {}
    labels = base.component_labels()
    xmid = float(base.bounds[:, 0].mean())
    result = {}
    for key, surface in surfaces.items():
        if key in chosen or not witnesses[key]["bilateral_lower_then_central"]:
            continue
        features = spherical_components(surface.vertices, surface.faces)
        gaps = []
        for feature in features:
            center = np.asarray(feature["center"])
            near = np.linalg.norm(base.vertices - center, axis=1) <= feature["radius"]
            contacts = [
                (int(label), base.vertices[near & (labels == label)].mean(0))
                for label in np.unique(labels[near])
            ]
            opposite = [
                (a[0], b[0])
                for i, a in enumerate(contacts)
                for b in contacts[i + 1 :]
                if (a[1] - center) @ (b[1] - center) < 0
            ]
            if opposite:
                gaps.append(
                    {
                        "center": center.tolist(),
                        "radius": feature["radius"],
                        "opposing_original_components": opposite,
                    }
                )
        regions = {
            (int(g["center"][0] > xmid), int(g["center"][2] > central[0]))
            for g in gaps
            if g["center"][0] != xmid and g["center"][2] != central[0]
        }
        if regions == {(0, 0), (0, 1), (1, 0), (1, 1)}:
            result[key] = {
                "reason": "observed_multijoint_socket_companion",
                "confidence": "low",
                "selected_core_node": core,
                "complete_spherical_components": len(features),
                "opposing_socket_components": len(gaps),
                "bilateral_upper_and_lower_contacts": True,
                "socket_contacts": gaps,
                "whole_part_single_bone_rigidity": False,
            }
    return result


def recommend_placement_parts(parts):
    """Return per-part evidence and a reversible geometry-based inclusion hint.

    Inputs use solver world coordinates (Z up).  ``selected`` is a recommendation,
    never permission to discard other parts or overwrite an explicit role.
    """
    grouped = {}
    for p in parts:
        grouped.setdefault(p["part_id"].split("/")[0], []).append(p)
    surfaces = {key: _Surface(value) for key, value in grouped.items()}
    if not surfaces:
        return {}
    witnesses = {key: surface.witness() for key, surface in surfaces.items()}
    ranked = sorted(surfaces, key=lambda key: (-surfaces[key].score, key))
    eligible = [key for key in ranked if witnesses[key]["bilateral_lower_then_central"]]
    core = eligible[0] if eligible else ranked[0]
    chosen = {
        core: {
            "reason": "geometry_core"
            if eligible
            else "geometry_core_needs_confirmation",
            "confidence": "medium" if eligible else "low",
        }
    }
    # Follow observed open ports toward missing upper geometry.  The centroid
    # condition asks for genuinely new coverage.  It is a recommendation
    # heuristic, not skull proof; closed or nonmatching ports remain uncertain.
    for key in ranked:
        if key not in chosen:
            continue
        surface = surfaces[key]
        center_x = surface.bounds[:, 0].mean()
        ports = [p for p in surface.ports if p[:, 0].min() <= center_x <= p[:, 0].max()]
        ports.sort(key=lambda p: -p[:, 2].mean())
        if not ports:
            continue
        port = ports[0]
        center = port.mean(0)
        candidates = []
        for other in ranked:
            candidate = surfaces[other]
            if other in chosen or candidate.bounds[1, 2] <= surface.bounds[1, 2]:
                continue
            for loop in candidate.section(center[2]):
                if _inside(center[:2], loop):
                    candidates.append((_area(loop), other))
        if candidates:
            candidates.sort()
            area, other = candidates[0]
            chosen[other] = {
                "reason": "observed_upper_port_coverage",
                "confidence": "low",
                "from_node": key,
                "port_center": center.tolist(),
                "enclosing_section_area": area,
                "alternative_nodes": sorted(set(k for _, k in candidates[1:])),
            }
    # A closed/detached face need not intersect an open neck port at exactly the
    # same height.  Keep the closest new, central upper coverage as an explicitly
    # low-confidence suggestion rather than silently dropping the face.
    top = max(surfaces[key].bounds[1, 2] for key in chosen)
    core_center = surfaces[core].bounds.mean(0)
    ports = [
        port
        for key in chosen
        for port in surfaces[key].ports
        if port[:, 0].min() <= core_center[0] <= port[:, 0].max()
    ]
    if ports:
        upper_port = max(ports, key=lambda p: p[:, 2].mean()).mean(0)
        upper_candidates = [
            key
            for key in ranked
            if key not in chosen
            and surfaces[key].centroid[2] > top
            and any(
                _inside(upper_port[:2], loop)
                for loop in surfaces[key].section(surfaces[key].centroid[2])
            )
        ]
        if upper_candidates:
            other = min(
                upper_candidates, key=lambda key: surfaces[key].centroid[2] - top
            )
            chosen[other] = {
                "reason": "detached_upper_coverage_needs_confirmation",
                "confidence": "low",
            }
    # If a body is absent, a trouser/boot shell can supply the missing bilateral
    # lower surface.  Require overlapping vertical coverage and the same actual
    # lower-to-central observation; names alone cannot activate this path.
    bottom = min(surfaces[key].bounds[0, 2] for key in chosen)
    core_witness = witnesses[core]
    paired_top = (core_witness["bilateral_range"] or [None, None])[1]
    lower_port_observed = paired_top is not None and any(
        p[:, 0].min() <= core_center[0] <= p[:, 0].max() and p[:, 2].mean() < paired_top
        for p in surfaces[core].ports
    )
    low_candidates = [
        key
        for key in eligible
        if lower_port_observed
        and key not in chosen
        and surfaces[key].bounds[0, 2] < bottom
        and surfaces[key].bounds[1, 2] > surfaces[core].bounds[0, 2]
    ]
    if low_candidates:
        other = max(low_candidates, key=lambda key: surfaces[key].score)
        chosen[other] = {
            "reason": "missing_bilateral_lower_coverage",
            "confidence": "low",
        }
    chosen.update(_missing_port_covers(surfaces, chosen))
    chosen.update(_joint_socket_companions(surfaces, chosen, core, witnesses))
    result = {}
    for key, surface in surfaces.items():
        observation = {
            "method": "source_surface_inventory_v1",
            "source_node": key,
            "xz_surface_covariance_area": surface.score,
            "surface_area": surface.area,
            "bounds": surface.bounds.tolist(),
            "witness": witnesses[key],
            "whole_humanoid_certified": False,
            "fused_decorations_separable": False,
            **chosen.get(key, {}),
        }
        for p in surface.parts:
            result[p["part_id"]] = {
                "selected": key in chosen,
                "confidence": chosen.get(key, {}).get("confidence", "unselected"),
                "reason": chosen.get(key, {}).get(
                    "reason", "outside_observed_placement_cover"
                ),
                "evidence": observation,
            }
    return result
