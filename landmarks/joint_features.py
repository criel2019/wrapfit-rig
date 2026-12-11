# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Recover explicit ball-joint centres from immutable multipart geometry.

Soft or featureless hands retain an uncertified editable anatomical draft.
This independent feature fit reads no authored skeleton or skin weights.
"""

try:
    from parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

_SPHERE_FIT_TOLERANCE = DEFAULTS.sphere_fit_relative_tolerance


def distal_segment_joint(features, start, endpoint):
    """Largest complete ball on the distal half of an embedded limb segment.

    The midpoint partitions the segment by nearest endpoint. A candidate's
    fitted sphere must intersect the segment axis. Radius, not a character's
    joint ratio, separates a wrist ball from smaller finger balls. Ties remain
    unresolved. This optional feature fit is only applicable to explicit balls.
    """
    start = np.asarray(start, float)
    axis = np.asarray(endpoint, float) - start
    squared = float(axis @ axis)
    if squared <= 0:
        return None, {"status": "degenerate_segment"}
    candidates = []
    for feature in features:
        offset = np.asarray(feature["center"]) - start
        fraction = float(offset @ axis / squared)
        transverse = float(np.linalg.norm(offset - fraction * axis))
        if 1 / 2 <= fraction <= 1 and transverse <= feature["radius"]:
            candidates.append(
                {**feature, "segment_fraction": fraction, "axis_distance": transverse}
            )
    candidates.sort(key=lambda row: row["radius"], reverse=True)
    receipt = {
        "candidates": [
            {k: v for k, v in f.items() if k != "source_vertices"} for f in candidates
        ]
    }
    if not candidates or (
        len(candidates) > 1
        and candidates[0]["radius"] - candidates[1]["radius"]
        <= _SPHERE_FIT_TOLERANCE * candidates[0]["radius"]
    ):
        return None, {**receipt, "status": "no_unique_complete_ball"}
    return np.asarray(candidates[0]["center"]), {
        **receipt,
        "status": "measured_complete_ball",
    }


def spherical_components(vertices, triangles, *, return_topology=False):
    v = np.asarray(vertices, float)
    f = np.asarray(triangles, int)
    tolerance = float(np.ptp(v, axis=0).max()) * DEFAULTS.topology_relative_tolerance
    _, first, inverse = np.unique(
        np.round(v / tolerance).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    p, t = v[first], inverse[f]
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    codes, counts = np.unique(edges[:, 0] * len(p) + edges[:, 1], return_counts=True)
    edges = np.column_stack((codes // len(p), codes % len(p)))
    _, labels = connected_components(
        coo_matrix(
            (np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])),
            shape=(len(p), len(p)),
        ),
        directed=False,
    )
    result = []
    for component in np.unique(labels):
        ids = np.flatnonzero(labels == component)
        cloud = p[ids]
        if len(ids) < 6 or np.any(counts[labels[edges[:, 0]] == component] != 2):
            continue
        origin = cloud.mean(0)
        relative = cloud - origin
        solution, _, rank, _ = np.linalg.lstsq(
            np.column_stack((2 * relative, np.ones(len(cloud)))),
            np.sum(relative**2, axis=1),
            rcond=None,
        )
        radius_squared = solution[3] + solution[:3] @ solution[:3]
        if rank != 4 or radius_squared <= 0:
            continue
        center = origin + solution[:3]
        radius = float(np.sqrt(radius_squared))
        residual = float(
            np.sqrt(np.mean((np.linalg.norm(cloud - center, axis=1) - radius) ** 2))
            / radius
        )
        # Require a closed surface with complete angular coverage, not a cap,
        # cylinder, or a partial patch approximated by a large-radius sphere.
        if (
            residual > _SPHERE_FIT_TOLERANCE
            or np.any(
                np.min(cloud - center, axis=0) > -DEFAULTS.sphere_axis_coverage * radius
            )
            or np.any(
                np.max(cloud - center, axis=0) < DEFAULTS.sphere_axis_coverage * radius
            )
        ):
            continue
        result.append(
            {
                "center": center.tolist(),
                "radius": radius,
                "fit_rms_relative": residual,
                "source_vertices": np.flatnonzero(np.isin(inverse, ids)).tolist(),
            }
        )
    # Overlapping copies of the same joint are one geometric feature. Prefer
    # the fit with the smaller residual within the same model tolerance.
    distinct = []
    for item in sorted(result, key=lambda feature: feature["fit_rms_relative"]):
        duplicate = next(
            (
                previous
                for previous in distinct
                if np.linalg.norm(
                    np.array(item["center"]) - np.array(previous["center"])
                )
                <= _SPHERE_FIT_TOLERANCE * min(item["radius"], previous["radius"])
            ),
            None,
        )
        if duplicate is None:
            distinct.append(item)
        else:
            duplicate["source_vertices"] = sorted(
                set(duplicate["source_vertices"]) | set(item["source_vertices"])
            )
    return (distinct, (p, t, labels)) if return_topology else distinct


def refine_body_joints(vertices, triangles, points, *, features=None):
    """Refine an automatic draft against explicit source ball joints.

    Each capture region is the adjacent-joint Voronoi cell, bounded by half the
    longest adjacent seed segment. This admits a proximal correction when the
    distal segment is short, without crossing the neighbouring seed's midplane.
    Radius-normalized proximity distinguishes a
    wrist ball from smaller digit balls. Shared or tied features stay unresolved.
    This runs before artist editing; it never adjusts an edited build input.
    Soft geometry without explicit complete spheres retains the native draft.
    """
    if features is None:
        features = spherical_components(vertices, triangles)
    result = {key: list(value) for key, value in points.items()}
    receipt = {
        "method": "explicit_source_spherical_body_joint_centers",
        "joints": {},
        "unresolved": [],
        "artist_edits_changed": False,
    }
    plans, usage = {}, {}
    for side in ("Left", "Right"):
        for labels in (("hip", "knee", "ankle", "toe"), ("shoulder", "elbow", "wrist")):
            chain = [side + "_" + label for label in labels]
            for j, key in enumerate(chain):
                adjacent = [
                    np.linalg.norm(np.array(points[key]) - points[chain[k]])
                    for k in (j - 1, j + 1)
                    if 0 <= k < len(chain)
                ]
                capture = max(adjacent) / 2
                neighbours = [
                    np.asarray(points[chain[k]])
                    for k in (j - 1, j + 1)
                    if 0 <= k < len(chain)
                ]
                candidates = []
                for i, feature in enumerate(features):
                    distance = float(
                        np.linalg.norm(np.array(feature["center"]) - points[key])
                    )
                    centre = np.asarray(feature["center"])
                    if distance <= capture and all(
                        distance <= np.linalg.norm(centre - other)
                        for other in neighbours
                    ):
                        candidates.append((distance / feature["radius"], i, distance))
                candidates.sort()
                if candidates and (
                    len(candidates) == 1 or candidates[0][0] < candidates[1][0]
                ):
                    plans[key] = (candidates[0], capture, candidates)
                    index = candidates[0][1]
                    usage[index] = usage.get(index, 0) + 1
                else:
                    receipt["unresolved"].append(key)
    for key, (best, capture, candidates) in plans.items():
        score, index, distance = best
        if usage[index] != 1:
            receipt["unresolved"].append(key)
            continue
        feature = features[index]
        result[key] = feature["center"][:]
        receipt["joints"][key] = {
            "old": np.asarray(points[key]).tolist(),
            "new": result[key],
            "distance": distance,
            "capture_radius": capture,
            "radius": feature["radius"],
            "score": score,
            "next_score": candidates[1][0] if len(candidates) > 1 else None,
        }
    # Hip sockets and the central pelvic pivot are different geometric roles.
    # Only the observed joints are replaced here; trunk sections refine the root.
    return result, receipt


def refine_explicit_joints(digits, receipt, analysis_vertices, features, wrist, palm):
    wrist, palm = np.asarray(wrist), np.asarray(palm)
    direction = palm - wrist
    direction /= np.linalg.norm(direction)
    axes = {}
    owned = {digit: [] for digit in digits}
    for digit, joints in digits.items():
        ids = next(
            row["source_vertex_domain"]
            for row in receipt["branches"]
            if row["digit"] == digit
        )
        cloud = np.asarray(analysis_vertices)[ids]
        origin = cloud.mean(0)
        _, _, basis = np.linalg.svd(cloud - origin, full_matrices=False)
        axis = basis[0]
        if axis @ (np.array(joints[-1]) - np.array(joints[0])) < 0:
            axis = -axis
        axes[digit] = origin, axis
    for feature in features:
        center, radius = np.asarray(feature["center"]), feature["radius"]
        # The ball containing the wrist belongs to the hand root. A thumb CMC
        # may straddle the wrist plane when the initial body proposal is offset.
        if (
            np.linalg.norm(center - wrist) < radius
            or (center - wrist) @ direction <= -radius
        ):
            continue
        scores = []
        for digit, joints in digits.items():
            origin, axis = axes[digit]
            offset = center - origin
            along = offset @ axis
            distance = float(np.linalg.norm(offset - axis * along))
            if (wrist - origin) @ axis - radius <= along <= (
                np.array(joints[-1]) - origin
            ) @ axis and distance < radius:
                scores.append((distance / radius, digit))
        if scores:
            scores.sort()
            owned[scores[0][1]].append(
                {**feature, "axis_distance_relative": scores[0][0]}
            )
    details = {}
    refined = {name: [list(p) for p in points] for name, points in digits.items()}
    for digit, items in owned.items():
        _, axis = axes[digit]
        items.sort(key=lambda feature: np.asarray(feature["center"]) @ axis)
        row = {
            "method": "proportional_initialization",
            "explicit_features": len(items),
            "automatic_anatomical_certification": False,
        }
        # No forced top-three selection: every supported feature must form
        # exactly one ordered three-pivot chain before replacing draft points.
        if len(items) == 3:
            joints = np.array(
                [feature["center"] for feature in items] + [digits[digit][-1]]
            )
            if np.min(np.diff(joints @ axis)) > 0:
                refined[digit] = joints.tolist()
                row.update(method="source_spherical_joint_centers", features=items)
        details[digit] = row
    return refined, details


def rigid_finger_joint_attachments(
    vertices, triangles, heads, names, attachments, allowed=None
):
    """Constrain complete balls matching body pivots or three finger pivots.

    Existing artist attachments or conflicting allowed regions disable the
    inferred constraint for that whole part. Edited bone positions are kept.
    """
    output = np.asarray(attachments).copy()
    receipt = {
        "method": "source_spherical_joint_constraints",
        "parts": [],
        "artist_parts_preserved": 0,
        "restricted_parts_preserved": 0,
        "vertices": 0,
    }
    if names is None:
        return output, receipt
    columns = {name: i for i, name in enumerate(names)}
    chains = [
        [side + digit + str(i) for i in (1, 2, 3)]
        for side in ("Left", "Right")
        for digit in ("Thumb", "Index", "Middle", "Ring", "Little")
    ]
    chains = [chain for chain in chains if all(name in columns for name in chain)]
    body_bones = [
        side + suffix
        for side in ("Left", "Right")
        for suffix in (
            "UpperLeg",
            "LowerLeg",
            "Foot",
            "Toes",
            "UpperArm",
            "LowerArm",
            "Hand",
        )
        if side + suffix in columns
    ]
    if not chains and not body_bones:
        return output, receipt
    features = spherical_components(vertices, triangles)
    planned, usage = [], {}
    for chain in chains:
        matches = []
        for bone in chain:
            head = heads[columns[bone]]
            candidates = [
                i
                for i, feature in enumerate(features)
                if np.linalg.norm(head - np.array(feature["center"]))
                <= _SPHERE_FIT_TOLERANCE * feature["radius"]
            ]
            if len(candidates) != 1:
                break
            matches.append(candidates[0])
        if len(matches) != 3 or len(set(matches)) != 3:
            continue
        planned.append((chain, matches))
        for feature in matches:
            usage[feature] = usage.get(feature, 0) + 1
    for bone in body_bones:
        candidates = [
            i
            for i, feature in enumerate(features)
            if np.linalg.norm(heads[columns[bone]] - np.array(feature["center"]))
            <= _SPHERE_FIT_TOLERANCE * feature["radius"]
        ]
        if len(candidates) == 1:
            index = candidates[0]
            planned.append(([bone], [index]))
            usage[index] = usage.get(index, 0) + 1
    for chain, matches in planned:
        if any(usage[i] != 1 for i in matches):
            continue
        for bone, i in zip(chain, matches):
            feature = features[i]
            ids = np.asarray(feature["source_vertices"], dtype=int)
            column = columns[bone]
            if np.any(output[ids] >= 0):
                receipt["artist_parts_preserved"] += 1
                continue
            if allowed is not None and not np.all(allowed[ids, column]):
                receipt["restricted_parts_preserved"] += 1
                continue
            output[ids] = column
            receipt["vertices"] += len(ids)
            receipt["parts"].append(
                {
                    "bone": bone,
                    "vertices": len(ids),
                    "center": feature["center"],
                    "radius": feature["radius"],
                    "fit_rms_relative": feature["fit_rms_relative"],
                }
            )
    return output, receipt
