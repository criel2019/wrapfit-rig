# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Surface point pairs measured independently on the two outstretched shoulders."""

import numpy as np
from scipy.sparse import coo_matrix, vstack
from scipy.spatial.distance import cdist
from geometry import un


def _ray_hit(points, faces, center, ray, radius):
    """First triangle hit, with its original vertex indices and barycentric weights."""
    tri = points[faces]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(ray, e2)
    det = np.einsum("ij,ij->i", e1, h)
    good = np.abs(det) > 1.0e-12 * np.linalg.norm(e1, axis=1) * np.linalg.norm(
        e2, axis=1
    )
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=good)
    a = center - tri[:, 0]
    q = np.cross(a, e1)
    b = np.einsum("ij,ij->i", a, h) * inv
    c = (q @ ray) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hits = np.flatnonzero(
        good
        & (b >= -1.0e-9)
        & (c >= -1.0e-9)
        & (b + c <= 1.000000001)
        & (t > 0.15 * radius)
        & (t < 3.5 * radius)
    )
    if not hits.size:
        return None
    k = hits[np.argmin(t[hits])]
    return faces[k], np.array([1 - b[k] - c[k], b[k], c[k]]), center + ray * t[k]


def _neck_transition(sample, root, neck, outward, up, radius):
    """Locate the surface tangent halfway between medial and superior in this section."""
    span = np.dot(root - neck, outward)
    if span <= radius:
        return None
    # Express the smoothing length in local arm radii, independent of body size
    # and of the number of triangles in a particular model.
    step = min(0.025, 0.07 * radius / span)
    positions = np.arange(0.12, 0.96, step)
    points = np.full((len(positions), 3), np.nan)
    for i, amount in enumerate(positions):
        hit = sample(root + amount * (neck - root), up)
        if hit is not None:
            points[i] = hit[2]
    half = max(1, round(0.12 * radius / (span * step)))
    if 2 * half >= len(points):
        return None
    chord = points[2 * half :] - points[: -2 * half]
    slopes = chord @ up + chord @ outward
    crossings = np.flatnonzero((slopes[:-1] <= 0) & (slopes[1:] > 0))
    for k in crossings[::-1]:
        # Missing rays across an open collar cannot support a landmark. The
        # measured chords themselves already span both sides of the crossing.
        support = points[k : k + 2 * half + 2]
        if (
            not np.isfinite(support).all()
            or np.max(np.linalg.norm(np.diff(support, axis=0), axis=1)) > radius
        ):
            continue
        low, high = positions[k + half : k + half + 2]
        for _ in range(10):
            mid = (low + high) / 2
            width = 0.12 * radius / span
            ends = [
                sample(root + t * (neck - root), up) for t in (mid - width, mid + width)
            ]
            if any(hit is None for hit in ends):
                break
            tangent = ends[1][2] - ends[0][2]
            if np.dot(tangent, up + outward) < 0:
                low = mid
            else:
                high = mid
        else:
            return (low + high) / 2
    return None


def sections(points, faces, web, pivot, elbow, neck, radius, held_out=False):
    outward = un(elbow - pivot)
    forward = un(np.cross(outward, [0.0, 0.0, 1.0]))
    if forward[1] > 0:
        forward = -forward
    up = un(np.cross(outward, forward))
    if up[2] < 0:
        up = -up
    root = pivot + outward * np.dot(web - pivot, outward)
    plane_values = (points @ outward)[faces]
    lower, upper = plane_values.min(1), plane_values.max(1)

    def sample(center, ray):
        offset = np.dot(center, outward)
        return _ray_hit(
            points, faces[(lower <= offset) & (upper >= offset)], center, ray, radius
        )

    neck_amount = _neck_transition(sample, root, neck, outward, up, radius)
    stations = (-0.75, -0.25, 0.12, 0.38) if held_out else (-1.0, -0.5, 0.0, 0.24, 0.50)
    found = {}
    for station in stations:
        if station < 0 and neck_amount is None:
            continue
        center = (
            root - station * neck_amount * (neck - root)
            if station < 0
            else root + station * (elbow - root)
        )
        directions = (-0.5, 0.5) if held_out else (-0.75, 0.0, 0.75)
        if station > 0:
            directions += (-1.30, 1.30) if held_out else (-1.8, 1.8, np.pi)
        for angle in directions:
            hit = sample(center, up * np.cos(angle) + forward * np.sin(angle))
            if hit is not None:
                found[(station, angle)] = hit
    return found


def paired_sections(source, target, held_out=False):
    src = sections(*source, held_out=held_out)
    dst = sections(*target, held_out=held_out)
    return [(src[k], dst[k]) for k in src if k in dst]


def anchor_surface(initial, constraints, pairs, source, radii, center, size):
    """Add smoothly supported displacements and preserve the exact triangle handles."""
    n = len(source)
    face_rows = np.array([p[0][0] for p in pairs])
    bary = np.array([p[0][1] for p in pairs])
    src = np.array([p[0][2] for p in pairs])
    dst = (np.array([p[1][2] for p in pairs]) - center) / size
    h = coo_matrix(
        (bary.ravel(), (np.repeat(np.arange(len(src)), 3), face_rows.ravel())),
        shape=(len(src), n),
    ).tocsr()
    # Compact radial bases preserve the original whole-body registration outside
    # the shoulder. Interpolate residuals at the actual barycentric samples.
    support = 3 * np.asarray(radii)
    r = np.minimum(cdist(source, src) / support, 1.0)
    kernels = (1 - r) ** 4 * (4 * r + 1)
    coeff = np.linalg.lstsq(
        h @ kernels + np.eye(len(src)) * 0.025, dst - h @ initial, rcond=None
    )[0]
    initial = initial + kernels @ coeff
    # fit_surface's ordinary vertex prior has weight .012. The scaled rows
    # give independently observed surface pairs a unit point constraint.
    scale = np.sqrt(1.0 / 0.012)
    return (
        initial,
        vstack([constraints, scale * h]).tocsr(),
        np.vstack([initial, scale * dst]),
    )
