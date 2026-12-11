# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Constrain a raised shoulder cap with the native donor's rest surface profile."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from geometry import un
from shoulder_sections import _ray_hit, _neck_transition


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def section_rays(points, faces, web, pivot, elbow, neck, radius):
    axis = un(elbow - pivot)
    back = un(np.cross([0.0, 0.0, 1.0], axis))
    if back[1] < 0:
        back = -back
    up = un(np.cross(axis, back))
    if up[2] < 0:
        up = -up
    root = pivot + axis * np.dot(web - pivot, axis)
    projection = (points @ axis)[faces]
    lo, hi = projection.min(1), projection.max(1)

    def sample(c, ray):
        x = c @ axis
        return _ray_hit(points, faces[(lo <= x) & (hi >= x)], c, ray, radius)

    return root, axis, back, up, sample


def supported_reach(section, rays):
    """Walk toward the collar while three adjacent upper traces remain continuous."""
    neck, radius = section[-2:]
    root, axis, back, up, sample = rays
    span = np.dot(root - neck, axis)
    if span <= radius:
        return 0.0
    previous = None
    reach = 0.0
    spacing = 0.1  # in local upper-arm radii
    for distance in np.arange(0.0, span / radius, spacing):
        center = root + (distance * radius / span) * (neck - root)
        hits = [sample(center + y * radius * back, up) for y in (-0.2, 0.0, 0.2)]
        if any(hit is None for hit in hits):
            break
        heights = np.array([hit[2] @ up for hit in hits])
        if previous is not None and np.max(np.abs(heights - previous)) > spacing * radius:
            break
        previous, reach = heights, distance
    return reach


def sample_profile(section, rays, amount, depths, rows):
    elbow, neck, radius = section[-3:]
    root, axis, back, up, sample = rays
    inner = root + amount * (neck - root)
    outer = root + 0.64 * (elbow - root)
    height = np.full((len(rows), len(depths)), np.nan)
    for i, frac in enumerate(rows):
        center = inner + frac * (outer - inner)
        for j, depth in enumerate(depths):
            c = center + depth * radius * back
            hit = sample(c, up)
            if hit is not None:
                height[i, j] = np.dot(hit[2], up)
    return inner, outer, axis, back, up, height


def correct_raised_cap(target_section, source_section, swing_angle):
    points, faces = target_section[:2]
    rows = np.linspace(0, 1, 41)
    depths = np.linspace(-0.8, 0.8, 9)
    sections = (source_section, target_section)
    frames = [section_rays(*section) for section in sections]
    amounts = [
        _neck_transition(sample, root, section[-2], axis, up, section[-1])
        for section, (root, axis, _, up, sample) in zip(sections, frames)
    ]
    partial = any(amount is None for amount in amounts)
    if partial:
        # An open collar can have a measurable shoulder without a neck tangent.
        # Compare only the medial span supported on both bodies, in shaft radii.
        reach = min(supported_reach(section, frame) for section, frame in zip(sections, frames))
        if reach <= 0:
            return points.copy(), {"applied": False, "reason": "no common shoulder section"}
        amounts = [
            reach * section[-1] / np.dot(frame[0] - section[-2], frame[1])
            for section, frame in zip(sections, frames)
        ]
    source_profile, target_profile = [
        sample_profile(section, frame, amount, depths, rows)
        for section, frame, amount in zip(sections, frames, amounts)
    ]
    inner, outer, axis, back, up, target_height = target_profile
    source_height = source_profile[-1]
    columns = np.flatnonzero(
        np.isfinite(target_height).all(0) & np.isfinite(source_height).all(0)
    )
    if len(columns) < 3:
        return points.copy(), {
            "applied": False,
            "reason": "insufficient complete sections",
        }
    target_height, source_height = target_height[:, columns], source_height[:, columns]
    r = target_section[-1]

    # Retain native neck and distal arm heights at every sampled depth.
    # Transfer only the intervening shape relative to that local chord.
    def relief(heights):
        return heights - (
            (1 - rows[:, None]) * heights[:1] + rows[:, None] * heights[-1:]
        )

    delta = relief(source_height) * (r / source_section[-1]) - relief(target_height)
    if partial:
        # A partial profile describes relief, but supplies no absolute cap height.
        # Redistribute it with zero mean per section, keeping both endpoints fixed.
        taper = 4 * rows * (1 - rows)
        delta -= taper[:, None] * delta.sum(0) / taper.sum()
    delta = gaussian_filter(delta, sigma=(1.1, 0.7), mode="nearest")
    # An extreme difference indicates partial geometry or a non-shoulder ray.
    if np.max(np.abs(delta)) > 1.25 * r:
        return points.copy(), {
            "applied": False,
            "reason": "surface relief exceeds local support",
        }
    x = (points - inner) @ axis / np.dot(outer - inner, axis)
    c = inner + x[:, None] * (outer - inner)
    y = (points - c) @ back / r
    xy = np.column_stack(
        (np.clip(x, 0, 1), np.clip(y, depths[columns[0]], depths[columns[-1]]))
    )
    dz = RegularGridInterpolator((rows, depths[columns]), delta)(xy)
    top = RegularGridInterpolator((rows, depths[columns]), target_height)(xy)
    # The front and back walls of the section move with its top; the change only
    # fades beyond them, where the chest and back begin.
    fade = smooth(2.3 - np.abs(y)) * smooth(x / 0.09) * smooth((1 - x) / 0.10)
    under = (top - points @ up) / r
    # Spread the change through the whole section, about two radii deep, so the
    # side walls compress evenly instead of folding under a rigid top skin.
    fade *= np.clip(1 - under / 2.0, 0, 1) * smooth((under + 1.0) / 0.65)
    motion_limit = 2 * r * np.sin(np.deg2rad(swing_angle) / 2)
    shift = fade * np.clip(dz, -motion_limit, motion_limit)
    affected = np.any(np.abs(shift[faces]) > 1.0e-10, axis=1)
    tri = points[faces[affected]]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    strength = 1.0
    while strength >= 0.125:
        out = points + (strength * shift)[:, None] * up
        tri = out[faces[affected]]
        after = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        if np.all(np.sum(normals * after, axis=1) >= 0):
            break
        strength *= 0.5
    else:
        return points.copy(), {
            "applied": False,
            "reason": "shoulder surface orientation",
        }
    shift *= strength
    return out, dict(
        stations=len(rows),
        partial_profile=partial,
        applied=True,
        depths=depths[columns].tolist(),
        max_change_mm=float(np.max(np.abs(shift)) * 1000),
        max_relief_mm=float(np.max(np.abs(delta)) * 1000),
        modified=int(np.sum(np.abs(shift) > 1e-6)),
    )
