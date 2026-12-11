# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Locate the upper-arm pivots using the donor's offset from its underarm web."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra


def _slice(points, faces, normal, offset):
    """Return the joined edges of a plane/mesh intersection in arm-length units."""
    depth = points @ normal - offset
    values = depth[faces]
    tri = faces[(values.min(axis=1) < 0) & (values.max(axis=1) >= 0)]
    nxt = tri[:, [1, 2, 0]]
    crosses = (depth[tri] < 0) != (depth[nxt] < 0)
    a, b = tri[crosses], nxt[crosses]
    t = depth[a] / (depth[a] - depth[b])
    hit = points[a] + t[:, None] * (points[b] - points[a])
    # Weld UV/material seam duplicates only in the section, in normalized units.
    vertices, inverse = np.unique(hit.round(6), axis=0, return_inverse=True)
    edges = np.unique(np.sort(inverse.reshape(-1, 2), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    lengths = np.linalg.norm(vertices[edges[:, 1]] - vertices[edges[:, 0]], axis=1)
    graph = coo_matrix((lengths, edges.T), shape=(len(vertices), len(vertices))).tocsr()
    return vertices, edges, lengths, graph + graph.T


def _shaft(points, faces, axis):
    stations, centers, radii = [], [], []
    for station in np.linspace(0.22, 0.58, 7):
        v, e, lengths, graph = _slice(points, faces, axis, station)
        if not len(e):
            continue
        _, component = connected_components(graph, directed=False)
        edge_component = component[e[:, 0]]
        perimeters = np.bincount(edge_component, weights=lengths, minlength=len(v))
        rings = np.flatnonzero(perimeters)
        centers_xyz = (
            np.stack(
                [
                    np.bincount(
                        edge_component,
                        weights=lengths * v[e, i].mean(1),
                        minlength=len(v),
                    )[rings]
                    for i in range(3)
                ],
                axis=1,
            )
            / perimeters[rings, None]
        )
        j = np.argmin(np.linalg.norm(centers_xyz - station * axis, axis=1))
        # An open contour is ambiguous for a radius estimate.
        ring = e[edge_component == rings[j]]
        if np.any(np.unique(ring, return_counts=True)[1] != 2):
            continue
        stations.append(station)
        centers.append(centers_xyz[j])
        radii.append(perimeters[rings[j]] / (2 * np.pi))
    if len(stations) < 4:
        return None
    # Median slopes to reduce the effect of biceps relief and mesh boundaries.
    a, b = np.triu_indices(len(stations), 1)
    centers, stations = np.asarray(centers), np.asarray(stations)
    slope = np.median(
        (centers[b] - centers[a]) / (stations[b] - stations[a])[:, None], axis=0
    )
    center = np.median(centers - stations[:, None] * slope, axis=0)
    return center, float(np.median(radii)), slope


def _saddle(v, dist, parent, i, j, depth_axis, radius):
    """Find the inward bend on the sectional outline between shaft and torso."""
    if not np.isfinite(dist[j]) or dist[j] > 2.6:
        return None
    path = [j]
    while path[-1] != i:
        path.append(parent[path[-1]])
    vertices = v[path[::-1]]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    if arc[-1] < radius:
        return None
    t = np.linspace(0, arc[-1], 150)
    path = np.stack([np.interp(t, arc, vertices[:, i]) for i in range(3)], axis=1)
    normal = np.cross(path[-1] - path[0], depth_axis)
    if normal[2] < 0:
        normal *= -1
    width = np.clip(round(0.4 * radius / t[1]), 1, len(t))
    score = np.convolve((path - path[0]) @ normal, np.ones(width) / width, mode="same")
    k = np.argmax(score)
    return path[k] if 0.1 * len(t) < k < 0.9 * len(t) else None


def _measure(points, faces, marks, side):
    origin = np.asarray(marks[side + "_shoulder"])
    arm = np.asarray(marks[side + "_elbow"]) - origin
    scale = np.linalg.norm(arm)
    mirror = np.array([1 if side == "Left" else -1, 1, 1])
    if scale <= np.finfo(float).eps:
        return None
    axis = arm * mirror / scale
    # The torso and underside of the arm must enclose an observable axilla.
    if axis[0] < np.sqrt(0.5):
        return None
    points = (points - origin) * mirror / scale
    up = np.array([0.0, 0.0, 1.0]) - axis[2] * axis
    up /= np.linalg.norm(up)
    depth_axis = np.cross(up, axis)
    axes = np.stack([axis, depth_axis, up], axis=1)
    tube = _shaft(points, faces, axis)
    if tube is None:
        return None
    center, radius, slope = tube
    medial = 0.85 * (float(marks["neck"][0]) - origin[0]) * mirror[0] / scale
    samples = {}
    for depth in (-0.5, -0.25, 0.0, 0.25, 0.5):
        offset = center @ depth_axis + depth * radius
        v, _, _, graph = _slice(points, faces, depth_axis, offset)
        along, _, height = (v @ axes).T
        for reach in (0.4, 0.5, 0.6):
            arm_ids = np.flatnonzero(
                (abs(along - reach) < 0.4 * radius)
                & (height < 0)
                & (height > -2.8 * radius)
            )
            if not len(arm_ids):
                continue
            cost = (along[arm_ids] - reach) ** 2 + (
                0.45 * (height[arm_ids] + radius)
            ) ** 2
            start = arm_ids[cost.argmin()]
            dist, parent = dijkstra(graph, indices=start, return_predecessors=True)
            for drop in (0.45, 0.57, 0.69):
                body = np.flatnonzero(
                    (v[:, 0] > medial)
                    & (v[:, 0] < 0.12)
                    & (abs(v[:, 2] + drop) < 0.35 * radius)
                )
                if not len(body):
                    continue
                end = body[np.argmax(v[body, 0] - 0.5 * abs(v[body, 2] + drop))]
                point = _saddle(v, dist, parent, start, end, depth_axis, radius)
                if point is not None:
                    samples[(depth, reach, drop)] = point * scale * mirror + origin
    def offset(joint):
        """Express a joint by its station and offset from the shaft centre line."""
        local = (joint - origin) * mirror / scale
        station = local @ axis
        return station, (local - center - station * slope) @ axes / radius

    def place(station, shift):
        """Return the point at a station with a sectional offset in shaft radii."""
        local = center + station * slope
        local = local + (station - local @ axis) * axis
        across = axes[:, 1:] @ (shift[1:] * radius)
        return (local + across) * scale * mirror + origin

    return samples, axes * mirror[:, None], radius * scale, offset, place


def _inside(p, f, point):
    """Odd-even votes along independent oblique rays tolerate open body material seams."""
    a, b, c = np.moveaxis(p[f] - point, 1, 0)
    e1, e2 = b - a, c - a
    votes = 0
    for direction in ((1, 0.37, 0.19), (0.21, 1, 0.43), (0.31, 0.27, 1)):
        h = np.cross(direction, e2)
        det = np.einsum("ij,ij->i", e1, h)
        good = abs(det) > np.finfo(float).eps * np.linalg.norm(
            e1, axis=1
        ) * np.linalg.norm(e2, axis=1)
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=good)
        u = -np.einsum("ij,ij->i", a, h) * inv
        q = np.cross(-a, e1)
        v = (q @ direction) * inv
        t = np.einsum("ij,ij->i", e2, q) * inv
        votes += (
            np.count_nonzero(good & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)) % 2
        )
    return votes >= 2


def locate_shoulders(
    source_points,
    source_faces,
    target_points,
    target_faces,
    source_landmarks,
    target_landmarks,
    source_matrices,
    target_matrices,
    bone_names,
):
    """Infer world-space pivots from matched underarm sections on each side.

    Missing entries in positions retain their input pivot. Diagnostic positions,
    radii and dispersion use the world units of their respective meshes.
    """
    positions, diagnostics = {}, {}
    names = list(bone_names)
    for side, suffix in (("Left", ".L"), ("Right", ".R")):
        bone = "UpperArm" + suffix
        info = diagnostics[bone] = {"accepted": False}
        source = _measure(source_points, source_faces, source_landmarks, side)
        target = _measure(target_points, target_faces, target_landmarks, side)
        if source is None or target is None:
            info["reason"] = "insufficient horizontal arm or closed shaft sections"
            continue
        a, source_axes, sr, source_offset, _ = source
        b, target_axes, tr, target_offset, target_place = target
        keys = sorted(a.keys() & b.keys())
        info.update(samples=len(keys), source_radius=sr, target_radius=tr)
        if len(keys) < 23 or len({key[0] for key in keys}) < 3:
            info["reason"] = "insufficient matched underarm sections"
            continue
        src = np.array([a[key] for key in keys])
        tgt = np.array([b[key] for key in keys])
        idx = names.index(bone)
        prior = target_matrices[idx, :3, 3]
        material_offset = (source_matrices[idx, :3, 3] - src) @ source_axes / sr
        estimate = tgt + (material_offset @ target_axes.T) * tr
        pos = np.median(estimate, axis=0)
        deviation = float(np.quantile(np.linalg.norm(estimate - pos, axis=1), 0.8))
        # The underarm fixes the joint along the arm; across the section the joint
        # keeps the donor's offset from the centre line of the arm shaft.
        _, shift = source_offset(source_matrices[idx, :3, 3])
        station, drift = target_offset(pos)
        pos = target_place(station, shift)
        info.update(
            source_axilla=np.median(src, axis=0).tolist(),
            target_axilla=np.median(tgt, axis=0).tolist(),
            prior=prior.tolist(),
            estimated=pos.tolist(),
            dispersion=deviation,
            section_offset=shift.tolist(),
            underarm_section_offset=drift.tolist(),
        )
        if deviation > 0.35 * tr:
            info["reason"] = "underarm estimates disagree"
        elif np.linalg.norm(pos - prior) > 1.5 * tr:
            info["reason"] = "displacement exceeds local shoulder support"
        elif not _inside(target_points, target_faces, pos):
            info["reason"] = "estimated joint outside target body"
        else:
            info["accepted"] = True
            positions[bone] = pos
    return positions, diagnostics
