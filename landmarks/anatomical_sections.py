# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Geometry refinements of an automatic articulated skeleton.

Starting topology: Baran & Popovic, Pinocchio (SIGGRAPH 2007),
https://people.csail.mit.edu/ibaran/papers/2007-SIGGRAPH-Pinocchio.pdf
The section constructions below are independent extensions, not that paper's
anatomical formulas. Planar Voronoi candidates are checked against the actual
closed contour. A section centre is not claimed to be a unique anatomical joint.
A straight knee is placed at the distal end of its popliteal hollow; other
unobserved straight-limb hinges retain the global kinematic template prior.
Original geometry, known spherical joints, posed limbs and artist edits survive.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Voronoi, QhullError, cKDTree

try:
    from .parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS


class SurfaceSections:
    """Bounded candidate generation; exact distances to original section edges."""

    def __init__(self, vertices, triangles):
        v = np.asarray(vertices, dtype=float)
        f = np.asarray(triangles, dtype=np.int64)
        self.tolerance = max(
            float(np.ptp(v, axis=0).max()) * DEFAULTS.guide_weld_relative_tolerance,
            DEFAULTS.absolute_length_floor,
        )
        _, ids, inverse = np.unique(
            np.round(v / self.tolerance).astype(np.int64),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        v = v[ids]
        f = inverse[f]
        edges, inverse = np.unique(
            np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1),
            axis=0,
            return_inverse=True,
        )
        self.face_edges = inverse.reshape(-1, 3)
        self.a, self.b = v[edges[:, 0]], v[edges[:, 1]]
        self.spacing = max(
            self.tolerance, float(np.median(np.linalg.norm(self.a - self.b, axis=1)))
        )

    @staticmethod
    def _contour_samples(points, segments, index):
        if len(index) <= DEFAULTS.anatomical_contour_samples:
            return points[index]
        adjacent = {}
        for a, b in segments:
            adjacent.setdefault(int(a), []).append(int(b))
            adjacent.setdefault(int(b), []).append(int(a))
        order = [int(index[0])]
        previous = -1
        for _ in range(len(index) - 1):
            next_id = next(i for i in adjacent[order[-1]] if i != previous)
            previous = order[-1]
            order.append(next_id)
        polygon = points[np.r_[order, order[0]]]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(polygon, axis=0), axis=1))]
        targets = np.linspace(
            0, arc[-1], DEFAULTS.anatomical_contour_samples, endpoint=False
        )
        return np.column_stack([np.interp(targets, arc, polygon[:, k]) for k in (0, 1)])

    @staticmethod
    def _inside_and_radius(centers, a, b):
        result = []
        ab = b - a
        length2 = np.einsum("ij,ij->i", ab, ab)
        for start in range(0, len(centers), DEFAULTS.anatomical_distance_batch):
            q = centers[start : start + DEFAULTS.anatomical_distance_batch]
            x, y = q[:, 0, None], q[:, 1, None]
            dy = b[:, 1] - a[:, 1]
            crossing_x = (
                np.divide(
                    (b[:, 0] - a[:, 0]) * (y - a[:, 1]),
                    dy,
                    out=np.zeros((len(q), len(a))),
                    where=dy != 0,
                )
                + a[:, 0]
            )
            inside = (
                np.count_nonzero(
                    ((a[:, 1] > y) != (b[:, 1] > y)) & (x < crossing_x), axis=1
                )
                % 2
                == 1
            )
            q = q[inside]
            if not len(q):
                continue
            delta = q[:, None, :] - a
            alpha = np.divide(
                np.einsum("csi,si->cs", delta, ab),
                length2,
                out=np.zeros(delta.shape[:2]),
                where=length2 > 0,
            )
            residual = delta - np.clip(alpha, 0, 1)[:, :, None] * ab
            radius = np.sqrt(
                np.min(np.einsum("csi,csi->cs", residual, residual), axis=1)
            )
            result.extend(zip(q, radius))
        return result

    def sample(self, start, end, count=None):
        start, end = np.asarray(start), np.asarray(end)
        axis = end - start
        length = float(np.linalg.norm(axis))
        if length <= self.tolerance:
            return []
        axis /= length
        u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        u /= np.linalg.norm(u)
        basis = np.column_stack((u, np.cross(axis, u)))
        az, bz = (self.a - start) @ axis, (self.b - start) @ axis
        output = []
        for t in np.linspace(0, 1, count or DEFAULTS.anatomical_section_samples):
            coordinate = t * length
            ids = np.flatnonzero((az < coordinate) != (bz < coordinate))
            if len(ids) < 4:
                continue
            edge_index = np.full(len(az), -1)
            edge_index[ids] = np.arange(len(ids))
            edges = edge_index[self.face_edges]
            edges = edges[(edges >= 0).sum(axis=1) == 2]
            segments = edges[edges >= 0].reshape(-1, 2)
            p3 = self.a[ids] + ((coordinate - az[ids]) / (bz[ids] - az[ids]))[
                :, None
            ] * (self.b[ids] - self.a[ids])
            origin = start + axis * coordinate
            p = (p3 - origin) @ basis
            n, labels = connected_components(
                coo_matrix(
                    (np.ones(len(segments)), (segments[:, 0], segments[:, 1])),
                    shape=(len(ids), len(ids)),
                ),
                directed=False,
            )
            candidates = []
            for label in range(n):
                index = np.flatnonzero(labels == label)
                seg = segments[labels[segments[:, 0]] == label]
                if len(index) < 4 or len(seg) != len(index):
                    continue
                if np.any(np.bincount(seg.ravel(), minlength=len(ids))[index] != 2):
                    continue
                samples = self._contour_samples(p, seg, index)
                try:
                    centers = Voronoi(samples).vertices
                except QhullError:
                    continue
                centers = centers[np.isfinite(centers).all(axis=1)]
                centers = centers[
                    (centers >= p[index].min(axis=0)).all(axis=1)
                    & (centers <= p[index].max(axis=0)).all(axis=1)
                ]
                discs = self._inside_and_radius(centers, p[seg[:, 0]], p[seg[:, 1]])
                if not discs:
                    continue
                center, radius = max(discs, key=lambda q: q[1] - np.linalg.norm(q[0]))
                distance = float(np.linalg.norm(center))
                candidates.append(
                    (
                        max(0, distance - radius),
                        distance - radius,
                        center,
                        float(radius),
                    )
                )
            if not candidates:
                continue
            outside, _, center, radius = min(candidates, key=lambda q: (q[0], q[1]))
            if outside > self.spacing:
                continue  # A nearby different limb is not an observed section.
            output.append(
                {
                    "t": float(t),
                    "center": (origin + basis @ center).tolist(),
                    "radius": radius,
                }
            )
        return output

    def profile(self, rows):
        centers = np.asarray([row["center"] for row in rows])
        radii = np.asarray([row["radius"] for row in rows])
        step = max(
            self.tolerance,
            float(np.median(np.linalg.norm(np.diff(centers, axis=0), axis=1))),
        )
        return (
            centers,
            gaussian_filter1d(radii, max(0.5, self.spacing / step)),
            min(self.spacing, step),
        )

    def extents(self, start, end, direction, count):
        """Extent along direction of the largest closed section loop around the axis.

        Sections are perpendicular to start->end. Returns axis coordinates and
        the extents; sections without an enclosing loop are left out.
        """
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        axis = end - start
        length = float(np.linalg.norm(axis))
        if length <= self.tolerance:
            return np.empty(0), np.empty(0)
        axis /= length
        towards = np.asarray(direction, dtype=float) - axis * float(axis @ direction)
        norm = float(np.linalg.norm(towards))
        if norm <= self.tolerance / length:
            return np.empty(0), np.empty(0)
        towards /= norm
        across = np.cross(towards, axis)
        az, bz = (self.a - start) @ axis, (self.b - start) @ axis
        coordinates, extents = [], []
        for coordinate in np.linspace(0, length, count):
            ids = np.flatnonzero((az < coordinate) != (bz < coordinate))
            if len(ids) < 4:
                continue
            edge_index = np.full(len(az), -1)
            edge_index[ids] = np.arange(len(ids))
            edges = edge_index[self.face_edges]
            edges = edges[(edges >= 0).sum(axis=1) == 2]
            segments = edges[edges >= 0].reshape(-1, 2)
            p3 = self.a[ids] + ((coordinate - az[ids]) / (bz[ids] - az[ids]))[
                :, None
            ] * (self.b[ids] - self.a[ids])
            local = p3 - (start + axis * coordinate)
            q = np.column_stack((local @ across, local @ towards))
            n, labels = connected_components(
                coo_matrix(
                    (np.ones(len(segments)), (segments[:, 0], segments[:, 1])),
                    shape=(len(ids), len(ids)),
                ),
                directed=False,
            )
            best = None
            for label in range(n):
                index = np.flatnonzero(labels == label)
                seg = segments[labels[segments[:, 0]] == label]
                if len(index) < 4 or len(seg) != len(index):
                    continue
                if np.any(np.bincount(seg.ravel(), minlength=len(ids))[index] != 2):
                    continue
                pa, pb = q[seg[:, 0]], q[seg[:, 1]]
                crossing = (pa[:, 1] > 0) != (pb[:, 1] > 0)
                x = pa[:, 0] + (pb[:, 0] - pa[:, 0]) * np.divide(
                    -pa[:, 1],
                    pb[:, 1] - pa[:, 1],
                    out=np.zeros(len(pa)),
                    where=crossing,
                )
                if np.count_nonzero(crossing & (x > 0)) % 2 == 0:
                    continue  # The loop does not enclose the axis.
                area = abs(
                    0.5 * float(np.sum(pa[:, 0] * pb[:, 1] - pb[:, 0] * pa[:, 1]))
                )
                if best is None or area > best[0]:
                    best = (area, float(q[index, 1].max()))
            if best is not None:
                coordinates.append(float(coordinate))
                extents.append(best[1])
        return np.asarray(coordinates), np.asarray(extents)


def posterior_knee_hollow(surface, rows, hip, ankle, prior, posterior):
    """Knee flexion level of a straight leg from its popliteal hollow.

    Behind an extended knee the posterior surface dips between the hamstring
    tendons and the calf, whose gastrocnemius heads arise on the posterior
    femoral condyles. The flexion axis lies within the condyles, posterior and
    distal to the epicondylar axis (https://pmc.ncbi.nlm.nih.gov/articles/PMC3676579/;
    https://pmc.ncbi.nlm.nih.gov/articles/PMC4037526/). What is measured is the
    posterior surface extent relative to the hip->ankle line: the hollow nearest
    the prior and the first calf crest distal to it. The knee is placed where
    the smoothed extent has risen by knee_hollow_rise_fraction of the
    hollow-to-calf depth; that fraction is a rig policy, not a value from those
    papers. The extremum belongs to the line, so it only locates the knee of a
    straight leg: every distal section must enclose the line, and the result
    must stay within the profile resolution when the ankle estimate moves
    posteriorly and anteriorly by knee_endpoint_perturbation of the leg radius.
    Only the position along the limb changes; the prior's transverse offset is
    kept. Otherwise the prior is kept and the reason returned.
    """
    hip, ankle, prior = (np.asarray(v, dtype=float) for v in (hip, ankle, prior))
    centers = np.asarray([row["center"] for row in rows])
    t = np.asarray([row["t"] for row in rows])
    radius = float(np.median([row["radius"] for row in rows]))
    axis = ankle - hip
    length = float(np.linalg.norm(axis))
    unit = axis / length
    prior_coordinate = float((prior - hip) @ unit)
    # Straightness from the surface itself: the section centres of the distal
    # thigh and the shank lie on one line within a limb radius. The proximal
    # thigh is left out because it merges into the trunk.
    distal = t >= 0.5 * prior_coordinate / length
    if distal.sum() < 3:
        return {"status": "unresolved", "reason": "too_few_leg_sections"}
    grid = np.linspace(0, 1, DEFAULTS.anatomical_section_samples)
    if np.count_nonzero(grid >= 0.5 * prior_coordinate / length) > distal.sum():
        return {
            "status": "unresolved",
            "reason": "limb_axis_leaves_surface",
            "distal_sections": int(distal.sum()),
        }
    c = centers[distal]
    mean = c.mean(axis=0)
    direction = np.linalg.svd(c - mean, full_matrices=False)[2][0]
    offset = c - mean - np.outer((c - mean) @ direction, direction)
    straightness = float(np.linalg.norm(offset, axis=1).max())
    details = {"straightness_residual": straightness, "median_radius": radius}
    if straightness > radius:
        return {
            "status": "bent",
            "reason": "section_centres_not_on_one_line",
            **details,
        }

    def locate(end):
        line = end - hip
        span = float(np.linalg.norm(line))
        along = line / span
        level = float((prior - hip) @ along)
        count = max(
            DEFAULTS.anatomical_section_samples,
            int(np.ceil(span * DEFAULTS.knee_profile_oversampling / surface.spacing))
            + 1,
        )
        s, back = surface.extents(hip, end, posterior, count)
        if len(s) < DEFAULTS.anatomical_section_samples:
            return "posterior_profile_closed_sections"
        step = max(surface.tolerance, float(np.median(np.diff(s))))
        back = gaussian_filter1d(back, max(0.5, surface.spacing / step))
        resolution = min(surface.spacing, step)
        hollows, properties = find_peaks(-back, prominence=resolution)
        if not len(hollows):
            return "no_posterior_hollow"
        pick = int(np.argmin(np.abs(s[hollows] - level)))
        h = int(hollows[pick])
        crests, _ = find_peaks(back, prominence=resolution)
        crests = crests[crests > h]
        if not len(crests):
            return "no_distal_calf_crest"
        k = int(crests[0])
        depth = float(back[k] - back[h])
        threshold = back[h] + DEFAULTS.knee_hollow_rise_fraction * depth
        j = h + 1 + int(np.argmax(back[h + 1 : k + 1] > threshold))
        coordinate = float(np.interp(threshold, back[j - 1 : j + 1], s[j - 1 : j + 1]))
        above = np.flatnonzero(back[:h] > threshold)
        proximal = None
        if len(above):
            i = int(above[-1])
            proximal = float(np.interp(threshold, back[[i + 1, i]], s[[i + 1, i]]))
        return {
            "coordinate": coordinate,
            "along": along,
            "s": s,
            "h": h,
            "k": k,
            "depth": depth,
            "prominence": float(properties["prominences"][pick]),
            "proximal": proximal,
            "resolution": resolution,
        }

    found = locate(ankle)
    if isinstance(found, str):
        return {"status": "unresolved", "reason": found, **details}
    coordinate, s, resolution = found["coordinate"], found["s"], found["resolution"]
    towards = np.asarray(posterior, dtype=float)
    towards = towards - unit * float(unit @ towards)
    towards /= np.linalg.norm(towards)
    move = DEFAULTS.knee_endpoint_perturbation * radius
    shift = 0.0
    for sign in (-1.0, 1.0):
        moved = locate(ankle + sign * move * towards)
        if isinstance(moved, str):
            return {
                "status": "unresolved",
                "reason": "hollow_lost_when_limb_axis_moves",
                "perturbed_reason": moved,
                "axis_perturbation": move,
                **details,
            }
        shift = max(
            shift, abs(moved["coordinate"] * float(moved["along"] @ unit) - coordinate)
        )
    details.update(axis_perturbation=move, axis_perturbation_shift=shift)
    if shift > resolution:
        return {
            "status": "unresolved",
            "reason": "hollow_moves_with_limb_axis",
            "profile_resolution": resolution,
            **details,
        }
    proximal = found["proximal"]
    point = prior + (coordinate - prior_coordinate) * unit
    return {
        "status": "resolved",
        "point": point,
        **details,
        "hollow": (hip + s[found["h"]] * unit).tolist(),
        "calf_crest": (hip + s[found["k"]] * unit).tolist(),
        "hollow_prominence": found["prominence"],
        "calf_depth": found["depth"],
        "rise_fraction": DEFAULTS.knee_hollow_rise_fraction,
        "band_proximal": None if proximal is None else (hip + proximal * unit).tolist(),
        "band_distal": (hip + coordinate * unit).tolist(),
        "shift_along_limb": coordinate - prior_coordinate,
        "profile_sections": len(s),
        "profile_resolution": resolution,
    }


def refine_anatomical_sections(
    vertices, triangles, points, cranial_center, *, protected=(), neck_fallback=None
):
    """Input coordinates: lateral X, posterior Y, up Z. No rig/reference input."""
    surface = SurfaceSections(vertices, triangles)
    p = {key: np.asarray(value, dtype=float).copy() for key, value in points.items()}
    receipt = {
        "method": "enclosed_sections_with_measured_anatomical_domains",
        "joints": {},
        "unresolved": [],
        "protected": sorted(protected),
        "sampling_spacing": surface.spacing,
    }
    tree = cKDTree(vertices)
    hips = (p["Left_hip"] + p["Right_hip"]) / 2
    shoulders = (p["Left_shoulder"] + p["Right_shoulder"]) / 2

    def record(key, q, method, **details):
        if key in protected:
            return
        before = p[key].copy()
        p[key] = np.asarray(q, dtype=float).copy()
        receipt["joints"][key] = {
            "method": method,
            "before": before.tolist(),
            "after": p[key].tolist(),
            **details,
        }

    upper = shoulders.copy()
    upper[1:] = np.asarray(cranial_center)[1:]
    rows = surface.sample(shoulders, upper, DEFAULTS.anatomical_neck_samples)
    neck_radius = float(tree.query(p["neck"])[0])
    neck_shape_observed = False
    if len(rows) >= DEFAULTS.anatomical_neck_samples // 2:
        centers, radii, resolution = surface.profile(rows)
        minima, _ = find_peaks(-radii, prominence=resolution)
        if len(minima):
            j = int(minima[0])
            lower = upper_index = j
            expansion = min(
                surface.spacing, radii[j] * DEFAULTS.neck_radius_expansion_fraction
            )
            while lower > 0 and radii[lower - 1] <= radii[j] + expansion:
                lower -= 1
            while (
                upper_index < len(radii) - 1
                and radii[upper_index + 1] <= radii[j] + expansion
            ):
                upper_index += 1
            neck_radius = float(radii[j])
            # Skin constriction describes throat/skull morphology, not the
            # cervical root articulation. Keep the globally fitted Neck prior.
            neck_shape_observed = True
            receipt["neck_morphology"] = {
                "method": "first_neck_constriction",
                "lower_transition": centers[lower].tolist(),
                "upper_transition": centers[upper_index].tolist(),
                "radius": neck_radius,
                "samples": len(rows),
                "transition_growth": expansion,
                "articulation_pivot_changed": False,
                "anatomical_joint_certified": False,
            }
            record(
                "head", centers[upper_index], "first_neck_constriction_upper_transition"
            )
        else:
            receipt["unresolved"].append("neck_constriction")
    else:
        receipt["unresolved"].append("neck_closed_sections")
    if (
        not neck_shape_observed
        and "neck" not in protected
        and neck_fallback is not None
    ):
        neck, head, neck_radius, fallback_receipt = neck_fallback(p, cranial_center)
        receipt["neck_morphology"] = {
            "method": "embedding_section_fallback",
            "lower_transition": np.asarray(neck).tolist(),
            "upper_transition": np.asarray(head).tolist(),
            "radius": float(neck_radius),
            "details": fallback_receipt,
            "articulation_pivot_changed": False,
            "anatomical_joint_certified": False,
        }
        record("head", head, "embedding_section_fallback")
    if "neck" not in protected:
        receipt["joints"]["neck"] = {
            "method": "global_articulation_prior_preserved",
            "before": p["neck"].tolist(),
            "after": p["neck"].tolist(),
            "anatomical_feature_resolved": False,
            "shape_observation": receipt.get("neck_morphology", {}).get(
                "method", "unavailable"
            ),
        }

    # The global endpoint is only a seed. Keep the cranial endpoint on the
    # measured head column after the skull base has been refined; reusing the
    # old seed's lateral position leaves a bent Head bone even on a straight
    # skull. Fit the enclosed cranial sections, rather than a world midline or
    # the extrema of hair/accessories. A tilted head retains its measured axis.
    cranial_end = p["head"].copy()
    cranial_end[2] = np.asarray(cranial_center)[2]
    rows = surface.sample(p["head"], cranial_end)
    if len(rows) >= DEFAULTS.anatomical_section_samples // 2:
        cc = np.asarray([row["center"] for row in rows])
        rr = np.asarray([row["radius"] for row in rows])
        skull = cc[rr >= np.median(rr)]
        if len(skull) >= 3 and np.ptp(skull[:, 2]) > surface.tolerance:
            z = skull[:, 2] - skull[:, 2].mean()
            slope = (z[:, None] * (skull[:, :2] - skull[:, :2].mean(0))).sum(0) / (
                z @ z
            )
            # Start the exit ray at an observed enclosed section. A global
            # seed can lie above the last cranial section (e.g. by a raised
            # arm); extrapolating the fitted line back to that height can put
            # its origin outside the head and make the exit undefined.
            centre = skull[-1]
            axis = np.r_[slope, 1.0]
            axis /= np.linalg.norm(axis)
            receipt["cranial_column"] = {
                "method": "enclosed_cranial_section_axis",
                "before": np.asarray(cranial_center).tolist(),
                "center": centre.tolist(),
                "axis": axis.tolist(),
                "samples": len(skull),
            }

    rows = surface.sample(hips, shoulders, DEFAULTS.anatomical_trunk_samples)
    if len(rows) >= DEFAULTS.anatomical_trunk_samples // 2:
        centers, radii, resolution = surface.profile(rows)
        minima, properties = find_peaks(-radii, prominence=resolution)
        # A waist constriction and a large pelvic clearance sphere describe
        # the surface volume, not an observed articulation centre. Keep the
        # globally fitted public skeleton's trunk pivots and the independent
        # limb-joint observations. Moving the root to a larger abdominal
        # volume also translated both hip sockets and changed the Hips heat
        # source before binding. Record morphology without replacing pivots.
        receipt["trunk_morphology"] = {
            "method": "enclosed_trunk_sections",
            "articulation_pivots_changed": False,
            "articulation_source": "global_public_skeleton_embedding",
            "centers": centers.tolist(),
            "radii": radii.tolist(),
            "resolution": float(resolution),
        }
        if len(minima):
            waist = int(minima[np.argmax(properties["prominences"])])
            receipt["trunk_morphology"]["waist_constriction"] = {
                "center": centers[waist].tolist(),
                "radius": float(radii[waist]),
                "prominence": float(np.max(properties["prominences"])),
                "anatomical_joint_certified": False,
            }
        else:
            receipt["unresolved"].append("waist_constriction")
    else:
        receipt["unresolved"].append("trunk_closed_sections")

    for side, sign in (("Left", 1), ("Right", -1)):
        hip = side + "_hip"
        for key, distal in (
            (hip, side + "_knee"),
            (side + "_shoulder", side + "_elbow"),
        ):
            if key in protected:
                continue
            rows = surface.sample(p[key], p[distal], DEFAULTS.anatomical_axis_samples)
            if len(rows) < DEFAULTS.anatomical_axis_samples // 2:
                receipt["unresolved"].append(key + "_axis")
                continue
            cc = np.asarray([r["center"] for r in rows])
            tt = np.asarray([r["t"] for r in rows])
            valid = (tt >= 0.5) & (tt < 1)
            if valid.sum() < 3:
                continue
            coefficients = np.linalg.lstsq(
                np.column_stack((np.ones(valid.sum()), tt[valid])),
                cc[valid],
                rcond=None,
            )[0]
            length = np.linalg.norm(coefficients[1])
            if length <= surface.tolerance:
                continue
            axis = coefficients[1] / length
            origin = coefficients[0]
            q = origin + axis * np.dot(p[key] - origin, axis)
            if np.linalg.norm(q - p[key]) <= np.median([r["radius"] for r in rows]):
                record(key, q, "observed_proximal_limb_axis")
        ankle = side + "_ankle"
        if ankle not in protected:
            rows = surface.sample(p[ankle], (p[ankle] + p[side + "_knee"]) / 2)
            if len(rows) >= DEFAULTS.anatomical_section_samples // 2:
                cc, rr, resolution = surface.profile(rows)
                minima, properties = find_peaks(-rr, prominence=resolution)
                if len(minima):
                    pick = int(np.argmax(properties["prominences"]))
                    j = int(minima[pick])
                    low = high = j
                    noise = max(
                        surface.tolerance, float(np.median(abs(np.diff(rr, n=2)))) * 2
                    )
                    while low > 0 and rr[low - 1] <= rr[j] + noise:
                        low -= 1
                    while high < len(rr) - 1 and rr[high + 1] <= rr[j] + noise:
                        high += 1
                    if low > 0 and high < len(rr) - 1:
                        prominence = float(properties["prominences"][pick])
                        confidence = prominence / (prominence + rr[j])
                        candidate = np.mean(cc[low : high + 1], axis=0)
                        record(
                            ankle,
                            p[ankle] + confidence * (candidate - p[ankle]),
                            "constriction_supported_ankle_update",
                            confidence=confidence,
                            candidate=candidate.tolist(),
                        )
        for name, first, last in (
            ("knee", "hip", "ankle"),
            ("elbow", "shoulder", "wrist"),
        ):
            key = side + "_" + name
            if key in protected:
                continue
            a, b = p[side + "_" + first], p[side + "_" + last]
            rows = surface.sample(a, b)
            if len(rows) < DEFAULTS.anatomical_section_samples // 2:
                receipt["unresolved"].append(key + "_closed_sections")
                continue
            axis = b - a
            length2 = float(axis @ axis)
            if length2 <= surface.tolerance**2:
                continue
            hollow = {}
            if name == "knee":
                # Posterior is +Y in this local frame. The surface decides
                # straightness here: a skewed hip prior moves the hip->ankle
                # chord, not the leg.
                hollow = posterior_knee_hollow(
                    surface, rows, a, b, p[key], (0.0, 1.0, 0.0)
                )
                status = hollow.pop("status")
                if status == "resolved":
                    record(
                        key,
                        hollow.pop("point"),
                        "posterior_knee_hollow",
                        anatomical_feature_resolved=True,
                        **hollow,
                    )
                    continue
                if status == "bent":
                    receipt["joints"][key] = {
                        "method": "observed_bend_preserved",
                        "after": p[key].tolist(),
                        **hollow,
                    }
                    continue
            else:
                closest = a + np.clip((p[key] - a) @ axis / length2, 0, 1) * axis
                if np.linalg.norm(p[key] - closest) > np.median(
                    [row["radius"] for row in rows]
                ):
                    receipt["joints"][key] = {
                        "method": "observed_bend_preserved",
                        "after": p[key].tolist(),
                    }
                    continue
            row = min(rows, key=lambda r: abs(r["t"] - 0.5))
            # A medial section locates the interior of the surface, but its
            # halfway position does not observe an elbow or knee articulation.
            # Retain the globally fitted kinematic joint when no source joint
            # feature or resolvable bend was observed. In particular, do not
            # replace unequal limb segment lengths by an implicit 1:1 prior.
            receipt["joints"][key] = {
                "method": "global_articulation_prior_preserved",
                "before": p[key].tolist(),
                "after": p[key].tolist(),
                "midpoint_section_candidate": list(row["center"]),
                "anatomical_feature_resolved": False,
                **hollow,
            }
        shoulder = p[side + "_shoulder"]
        q = p["neck"].copy()
        q[0] += sign * neck_radius
        q[1:] = (p["neck"][1:] + shoulder[1:]) / 2
        q[2] = min(q[2], p["neck"][2] - neck_radius)
        record(
            side + "_clavicle",
            q,
            "neck_shoulder_connection_seed",
            anatomical_feature_resolved=False,
        )
    return {key: value.tolist() for key, value in p.items()}, receipt


def refine_observed_bends(vertices, triangles, points, *, surface, protected=()):
    """Locate observable hinges from the two measured limb axes.

    A straight, featureless limb cannot locate a hinge this way. Keep its
    existing draft. Require a bend larger than the measured limb thickness,
    intersecting axes, and original-surface containment before changing it.
    """
    sections = SurfaceSections(vertices, triangles)
    try:
        from .joint_surface import JointSurface
    except ImportError:
        from joint_surface import JointSurface
    volume = JointSurface(vertices, triangles)
    result = {key: list(value) for key, value in points.items()}
    receipt = {"method": "intersection_of_observed_proximal_distal_axes", "joints": {}}

    def fit(rows):
        cc = np.asarray([row["center"] for row in rows])
        center = cc.mean(axis=0)
        _, _, axes = np.linalg.svd(cc - center, full_matrices=False)
        axis = axes[0]
        if axis @ (cc[-1] - cc[0]) < 0:
            axis = -axis
        residual = cc - center - np.outer((cc - center) @ axis, axis)
        return center, axis, float(np.linalg.norm(residual, axis=1).max())

    for side in ("Left", "Right"):
        for first, hinge, last in (
            ("shoulder", "elbow", "wrist"),
            ("hip", "knee", "ankle"),
        ):
            key = side + "_" + hinge
            row = receipt["joints"][key] = {}
            if key in protected:
                row["status"] = "explicit_joint_preserved"
                continue
            a, h, b = (
                np.asarray(result[side + "_" + name]) for name in (first, hinge, last)
            )
            if (
                min(np.linalg.norm(h - a), np.linalg.norm(b - h), np.linalg.norm(b - a))
                <= sections.tolerance
            ):
                row["status"] = "degenerate_limb"
                continue
            proximal = [r for r in sections.sample(a, h) if r["t"] <= 0.5]
            distal = [r for r in sections.sample(h, b) if r["t"] >= 0.5]
            row["samples"] = [len(proximal), len(distal)]
            if min(len(proximal), len(distal)) < 3:
                row["status"] = "insufficient_enclosed_sections"
                continue
            c, u, e1 = fit(proximal)
            d, v, e2 = fit(distal)
            radius = float(np.median([r["radius"] for r in proximal + distal]))
            if (
                abs(float(u @ v)) >= 1 - DEFAULTS.matrix_tolerance
                or max(e1, e2) > radius
            ):
                row["status"] = "unresolved_limb_axes"
                continue
            lengths = np.linalg.lstsq(np.column_stack((u, -v)), d - c, rcond=None)[0]
            q1, q2 = c + u * lengths[0], d + v * lengths[1]
            candidate = (q1 + q2) / 2
            axis = b - a
            fraction = float((candidate - a) @ axis / (axis @ axis))
            bend = float(np.linalg.norm(candidate - (a + fraction * axis)))
            gap = float(np.linalg.norm(q1 - q2))
            row.update(
                radius=radius, bend=bend, axis_gap=gap, candidate=candidate.tolist()
            )
            if not 0 < fraction < 1 or gap > radius or bend <= radius:
                row["status"] = "no_resolved_bend"
                continue
            audit = surface.audit({key: candidate})
            support = volume.audit({key: candidate})
            if audit["outside"] or support["joints"][key]["status"] != "inside":
                row["status"] = "rejected_original_surface"
                continue
            result[key] = candidate.tolist()
            row.update(status="applied", before=h.tolist(), after=result[key])
    return result, receipt
