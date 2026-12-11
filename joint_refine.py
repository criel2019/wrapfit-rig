# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Geometry-only leg pivot recovery for upright, separated T/A stance meshes."""

from leg_sections import sections
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


def solve(v, f, seeds):
    # Do all calculations in the centered, normalized, Z up analysis frame.
    center = (seeds["Left_hip"][0] + seeds["Right_hip"][0]) / 2
    origin = np.array([center, 0, v[:, 2].min()])
    scale = np.mean([seeds[s + "_hip"][2] - origin[2] for s in ("Left", "Right")])
    v = (v - origin) / scale
    edges = np.unique(
        np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
    )
    a, b = v[edges].transpose(1, 0, 2)
    hit = (a[:, 0] * b[:, 0] <= 0) & (np.abs(a[:, 0] - b[:, 0]) > 1e-9)
    zmid = a[hit, 2] + a[hit, 0] / (a[hit, 0] - b[hit, 0]) * (b[hit, 2] - a[hit, 2])
    mid = zmid[(zmid > 0.70) & (zmid < 1.12)]
    if not len(mid):
        raise ValueError("missing inter-leg bridge")
    split = mid.min()
    result = {}
    diag = {}
    for s, sign in [("Left", 1), ("Right", -1)]:
        z, q = sections(v, f, (np.asarray(seeds[s + "_hip"]) - origin) / scale, sign)
        # Envelope curvature estimates on a common physical scale, independent of vertex density.
        x, y, X, Y = gaussian_filter1d(q[:, :4], 3, axis=0).T
        w = X - x
        depth = Y - y

        def domain(lo, hi):
            return np.flatnonzero((z >= lo) & (z <= hi))

        def at(z0):
            return np.abs(z - z0).argmin()

        def centerat(i):
            return np.array([sign * (x[i] + X[i]) / 2, (y[i] + Y[i]) / 2, z[i]])

        # Estimate femoral-head level from the upper thigh radius just below the first shared section.
        ring = at(split - 0.05)
        rad = w[ring] / 2
        hipZ = split + rad / np.sqrt(2)
        hip = centerat(at(hipZ))
        hip[2] = hipZ
        hip[0] = centerat(ring)[0]
        # At the hindfoot, the long instep narrows to the cross-section of the shank.
        # Use the first compact section, with a lower bound of one local transverse diameter above the sole.
        ia = domain(0.035, 0.20)
        eligible = ia[(depth[ia] <= np.sqrt(2) * w[ia]) & (z[ia] >= w[ia])]
        ai = eligible[0] if len(eligible) else ia[np.argmin(depth[ia] / w[ia])]
        # The narrowest part of a pointed foot can sit well up the shin.
        # Use the transverse span of a single forefoot as a scale for ankle height,
        # while taking the horizontal joint axis from the shank, clear of the instep.
        ankle = centerat(ai)
        foot = domain(0.01, 0.1)
        span_foot = np.max(w[foot])
        ankle[2] = span_foot
        # Detect the patellar crest by change of tangent on the front silhouette.
        # Restrict to the middle third of the limb, above the calf belly.
        span = hipZ - ankle[2]
        midK = ankle[2] + 0.5 * span
        ik = domain(midK - span / 6, midK + span / 6)
        angle = np.arctan(np.gradient(-y, z))
        curvature = -np.gradient(angle, z)
        peaks = find_peaks(curvature)[0]
        peaks = np.intersect1d(peaks, ik)
        if not len(peaks):
            raise ValueError("no knee contour")
        scores = curvature[peaks] * np.exp(
            -0.5 * ((z[peaks] - midK) / (span / 10)) ** 2
        )
        ki = peaks[np.argmax(scores)]
        knee = centerat(ki)
        for key, p in zip(("UpperLeg", "LowerLeg", "Foot"), (hip, knee, ankle)):
            result[key + "." + s[0]] = origin + p * scale
        diag[s] = dict(
            split=float(split * scale + origin[2]),
            thigh_radius=float(rad * scale),
            knee_candidates=(origin[2] + scale * z[peaks]).tolist(),
            curvature_score=scores.tolist(),
            compact_ankle=bool(len(eligible)),
            axis_section=float(origin[2] + scale * z[ai]),
            foot_breadth=float(scale * span_foot),
        )
    return result, diag
