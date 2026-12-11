# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Reflection constraints supported by the input surface, for automatic drafts.

Reflection about n.x = c is x' = x - 2(n.x-c)n. Pair averaging is the
least-squares projection onto that reflection constraint. These are independent
Euclidean constructions, not a claim of anatomical inference from a T pose.
No authored skeleton, model name or pose normalization is used.
"""

import numpy as np
from scipy.spatial import cKDTree

try:
    from .parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS


def measure_surface_symmetry(
    vertices, triangles, left_axis=(1.0, 0.0, 0.0), *, points=None
):
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(triangles, dtype=np.int64)
    n = np.asarray(left_axis, dtype=float)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not len(v)
        or not np.isfinite(v).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.min() < 0
        or f.max() >= len(v)
        or n.shape != (3,)
        or not np.isfinite(n).all()
        or np.linalg.norm(n) <= DEFAULTS.absolute_length_floor
    ):
        raise ValueError(
            "Body symmetry needs finite source triangles and a nonzero lateral direction."
        )
    n = n / np.linalg.norm(n)
    x = v @ n
    bounds_offset = float((x.min() + x.max()) / 2)
    measurement = _measure_at_plane(v, f, n, bounds_offset, points=None)
    plane = {
        "method": "verified_whole_surface_bounds",
        "supported": measurement["supported"],
        "bounds_offset": bounds_offset,
        "source_origin_used": False,
        "confidence": {"whole_surface_support": measurement["supported"]},
    }
    if not measurement["supported"] and points is not None:
        plane = _estimate_torso_plane(v, f, n, points, measurement)
        plane["bounds_offset"] = bounds_offset
        c = plane.pop("candidate_offset", bounds_offset)
        measurement = _measure_at_plane(v, f, n, c, points=points)
        regions = measurement.get("regions", {})
        central = [
            name
            for name in ("pelvis", "spine", "chest", "neck")
            if regions.get("central:" + name, {}).get("supported", False)
        ]
        body_support = bool(
            regions.get("trunk", {}).get("supported", False) or len(central) >= 2
        )
        plane["confidence"].update(
            regional_body_support=body_support,
            supported_central_regions=central,
            whole_surface_support=measurement["supported"],
        )
        plane["supported"] = bool(
            measurement["supported"] or (plane["supported"] and body_support)
        )
    plane["status"] = "supported" if plane["supported"] else "unresolved"
    measurement.update(
        coordinate_system="solver_world_xyz_z_up", plane_estimation=plane
    )
    return measurement


def _estimate_torso_plane(v, f, n, points, measurement):
    """Fit lateral section midplanes, without moving or centering the source.

    Ray/triangle intersections and per-component layers avoid vertex-density and
    whole-model bounds biases. A smaller enclosing layer wins over a surrounding
    garment or prop. The robust section fit is only a candidate: independent
    bilateral triangle correspondences must also support the body's plane.
    """
    receipt = {
        "method": "original_torso_enclosing_sections",
        "supported": False,
        "source_origin_used": False,
        "confidence": {},
        "samples": [],
    }
    if any(name not in points for name in ("pelvis", "neck")):
        receipt["reason"] = "torso_anchors_unavailable"
        return receipt
    start = np.asarray(points["pelvis"], dtype=float)
    end = np.asarray(points["neck"], dtype=float)
    up = end - start
    up = up - (up @ n) * n
    if (
        not np.isfinite(up).all()
        or np.linalg.norm(up) <= DEFAULTS.minimum_segment_length
    ):
        receipt["reason"] = "torso_axis_unresolved"
        return receipt
    up /= np.linalg.norm(up)
    frame = np.column_stack((n, np.cross(up, n), up))
    try:
        from .joint_surface import JointSurface
    except ImportError:
        from joint_surface import JointSurface
    surface = JointSurface(v @ frame, f)
    start = start @ frame
    end = end @ frame

    def enclosing_layer(section, coordinate):
        # Keep component layers, rather than unioning an outer garment with the
        # body. A nearby disconnected accessory cannot form the body's envelope.
        layers = section["layers"]
        if not layers:
            return None
        layer = min(
            layers,
            key=lambda row: (
                max(row[0] - coordinate, coordinate - row[1], 0.0),
                row[1] - row[0],
            ),
        )
        gap = max(layer[0] - coordinate, coordinate - layer[1], 0.0)
        return layer if gap <= (layer[1] - layer[0]) / 2 else None

    inner = DEFAULTS.symmetry_plane_inner_fraction
    ambiguous = 0
    multiple = 0
    section_ids = set()
    for section_id, t in enumerate(
        np.linspace(inner, 1 - inner, DEFAULTS.symmetry_plane_sections)
    ):
        origin = start * (1 - t) + end * t
        posterior = surface.axis_intervals(origin, 1)
        interval = enclosing_layer(posterior, float(origin[1]))
        if interval is None:
            continue
        for fraction in np.linspace(inner, 1 - inner, DEFAULTS.symmetry_plane_rays):
            q = origin.copy()
            q[1] = interval[0] * (1 - fraction) + interval[1] * fraction
            lateral = surface.axis_intervals(q, 0)
            layer = enclosing_layer(lateral, float(q[0]))
            if layer is None:
                continue
            section_ids.add(section_id)
            ambiguous += bool(
                posterior["ambiguous_components"] or lateral["ambiguous_components"]
            )
            multiple += len(lateral["layers"]) > 1
            receipt["samples"].append(
                {
                    "section": section_id,
                    "height_fraction": float(t),
                    "posterior_fraction": float(fraction),
                    "offset": float(sum(layer) / 2),
                    "width": float(layer[1] - layer[0]),
                }
            )
    samples = receipt["samples"]
    confidence = receipt["confidence"]
    confidence.update(
        sample_count=len(samples),
        section_count=len(section_ids),
        ambiguous_topology_rays=ambiguous,
        multiple_layer_rays=multiple,
    )
    if not samples:
        receipt["reason"] = "no_original_enclosing_torso_sections"
        return receipt
    centers = np.asarray([row["offset"] for row in samples])
    c = float(np.median(centers))
    widths = np.asarray([row["width"] for row in samples])
    residual = np.abs(centers - c)
    spread = float(np.quantile(residual, 0.9))
    limit = max(
        measurement["mean_displacement_limit"],
        min(
            measurement["median_edge_length"] * DEFAULTS.symmetry_edge_fraction,
            float(np.median(widths)) * DEFAULTS.symmetry_plane_spread_width_fraction,
        ),
    )
    inliers = residual <= limit
    inlier_sections = {row["section"] for row, keep in zip(samples, inliers) if keep}
    confidence.update(
        spread_p90=spread,
        spread_limit=limit,
        median_section_width=float(np.median(widths)),
        inlier_count=int(inliers.sum()),
        inlier_section_count=len(inlier_sections),
    )
    receipt.update(candidate_offset=c, frame_to_world=frame.tolist())
    receipt["supported"] = bool(
        int(inliers.sum()) >= DEFAULTS.symmetry_region_min_samples
        and len(inlier_sections) >= max(3, DEFAULTS.symmetry_plane_sections // 2)
    )
    if not receipt["supported"]:
        receipt["reason"] = "insufficient_or_inconsistent_original_torso_sections"
    return receipt


def _measure_at_plane(v, f, n, c, points):
    x = v @ n
    reflected = v - 2 * (x - c)[:, None] * n
    distances, indices = cKDTree(v).query(reflected)
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    span = float(np.ptp(v, axis=0).max())
    lengths = lengths[lengths > span * DEFAULTS.topology_relative_tolerance]
    spacing = float(np.median(lengths)) if len(lengths) else 0.0
    numerical_floor = span * DEFAULTS.symmetry_relative_tolerance
    quantile_limit = max(numerical_floor, spacing * DEFAULTS.symmetry_edge_fraction)
    maximum_limit = max(numerical_floor, spacing * DEFAULTS.symmetry_max_edge_samples)
    quantile = float(np.quantile(distances, DEFAULTS.symmetry_quantile))
    maximum = float(distances.max())
    # Sampling noise may be as large as an edge interval, but a consistently
    # displaced reflected half is evidence of a different shape or pose. Do
    # not let coarse triangles turn that displacement into a symmetry match.
    residual = v[indices] - reflected
    half_errors = [
        float(np.linalg.norm(residual[mask].mean(axis=0)))
        if np.any(mask)
        else float("inf")
        for mask in (x < c, x > c)
    ]
    coherent_error = max(half_errors)
    measurement = {
        "method": "reflected_source_vertices_at_measured_mesh_spacing",
        "supported": bool(
            quantile <= quantile_limit
            and maximum <= maximum_limit
            and coherent_error <= numerical_floor
        ),
        "normal": n.tolist(),
        "offset": c,
        "median_edge_length": spacing,
        "distance_quantile": quantile,
        "distance_max": maximum,
        "quantile_limit": quantile_limit,
        "maximum_limit": maximum_limit,
        "mean_match_displacement_max": coherent_error,
        "mean_displacement_limit": numerical_floor,
        "pose_normalized": False,
        "source_rig_used": False,
    }
    if not measurement["supported"] and points is not None:
        measurement["regions"] = _measure_regions(v, f, n, c, points)
    return measurement


def _joint_region(name):
    if name in ("pelvis", "spine", "chest", "neck"):
        return "trunk"
    if name in ("head", "head_top"):
        return "head"
    role = name.split("_", 1)[-1]
    if role in ("clavicle", "shoulder", "elbow"):
        return "arms"
    if role in ("hip", "knee"):
        return "legs"
    if role in ("ankle", "toe", "toe_tip"):
        return "feet"
    return "hands"


def _measure_regions(v, f, n, c, points):
    """Measure each anatomical neighbourhood, without requiring a symmetric pose.

    Use source triangles for correspondences, not matching vertex indices or a
    closed voxel proxy. A bounded percentile tolerates isolated surface details;
    a much smaller coherent-displacement budget rejects a displaced/scaled limb.
    The maximum distance is retained as evidence, not an all-or-nothing veto.
    """
    try:
        from .weight_transfer import DonorSurface
    except ImportError:
        from weight_transfer import DonorSurface
    chains = [
        ("pelvis", "spine", "trunk"),
        ("spine", "chest", "trunk"),
        ("chest", "neck", "trunk"),
        ("neck", "head", "head"),
        ("head", "head_top", "head"),
    ]
    for side in ("Left", "Right"):
        chains += [
            (side + "_" + a, side + "_" + b, region)
            for a, b, region in (
                ("clavicle", "shoulder", "arms"),
                ("shoulder", "elbow", "arms"),
                ("elbow", "wrist", "arms"),
                ("wrist", "palm", "hands"),
                ("hip", "knee", "legs"),
                ("knee", "ankle", "legs"),
                ("ankle", "toe", "feet"),
                ("toe", "toe_tip", "feet"),
            )
        ]
    chains = [
        (a, b, region)
        for a, b, region in chains
        if a in points
        and b in points
        and np.linalg.norm(np.asarray(points[b]) - points[a])
        > DEFAULTS.absolute_length_floor
    ]
    if not chains:
        return {}
    heads = np.array([points[a] for a, _, _ in chains])
    vectors = np.array([points[b] for _, b, _ in chains]) - heads
    length2 = np.einsum("bi,bi->b", vectors, vectors)
    labels = np.empty(len(v), dtype=int)
    for start in range(0, len(v), 2048):
        delta = v[start : start + 2048, None, :] - heads
        fraction = np.clip(np.einsum("nbi,bi->nb", delta, vectors) / length2, 0, 1)
        labels[start : start + len(delta)] = np.linalg.norm(
            delta - fraction[:, :, None] * vectors, axis=2
        ).argmin(axis=1)
    groups = np.array([region for _, _, region in chains])[labels]
    masks = {region: groups == region for region in set(groups)}
    surface = DonorSurface(v, f, np.ones((len(v), 1)))
    tree = cKDTree(v)
    edges = np.unique(
        np.sort(np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1),
        axis=0,
    )
    edge_length = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    span = float(np.ptp(v, axis=0).max())
    floor = span * DEFAULTS.symmetry_relative_tolerance
    domains = {}
    for name in ("pelvis", "spine", "chest", "neck", "head"):
        if name not in points:
            continue
        center = np.asarray(points[name])
        center = center - (center @ n - c) * n
        adjacent = [
            float(np.sqrt(length2[i]))
            for i, (a, b, _) in enumerate(chains)
            if name in (a, b)
        ]
        if not adjacent:
            continue
        _, _, distance = surface.nearest(center[None, :])
        radius = max(
            float(distance[0]) * DEFAULTS.symmetry_center_surface_radius,
            min(adjacent) * DEFAULTS.symmetry_center_chain_fraction,
        )
        mask = np.linalg.norm(v - center, axis=1) <= radius
        chain = ("pelvis", "spine", "chest", "neck", "head", "head_top")
        joint = chain.index(name)
        neighbours = [
            np.asarray(points[chain[j]])
            for j in (joint - 1, joint + 1)
            if 0 <= j < len(chain) and chain[j] in points
        ]
        if len(neighbours) == 2:
            # A torso-radius sphere also reaches the jaw, hair or shoulders.
            # Compare this joint's section, bounded by its adjacent pivots,
            # rather than letting an asymmetric neighbouring part veto it.
            # Keep the bounds invariant under the measured reflection: a
            # misplaced draft pivot must not tilt the sampling domain sideways.
            axis = neighbours[1] - neighbours[0]
            axis = axis - (axis @ n) * n
            if np.linalg.norm(axis) > DEFAULTS.absolute_length_floor:
                axis /= np.linalg.norm(axis)
                along = (v - center) @ axis
                bounds = sorted(float((q - center) @ axis) / 2 for q in neighbours)
                mask &= (along >= bounds[0]) & (along <= bounds[1])
                domains["central:" + name] = {
                    "domain": "adjacent_joint_midplanes",
                    "axis": axis.tolist(),
                    "bounds": bounds,
                }
        masks["central:" + name] = mask
    result = {}
    for region, mask in sorted(masks.items()):
        ids = np.flatnonzero(mask)
        if len(ids) < DEFAULTS.symmetry_region_min_samples:
            result[region] = {
                "supported": False,
                "reason": "insufficient_source_surface_samples",
            }
            continue
        ids = ids[
            np.linspace(
                0,
                len(ids) - 1,
                min(DEFAULTS.symmetry_region_samples, len(ids)),
                dtype=int,
            )
        ]
        original = v[ids]
        x = original @ n - c
        halves = (x < 0, x > 0)
        if (
            min(int(side.sum()) for side in halves)
            < DEFAULTS.symmetry_region_min_samples // 4
        ):
            result[region] = {
                "supported": False,
                "reason": "insufficient_bilateral_surface_coverage",
            }
            continue
        reflected = original - 2 * x[:, None] * n
        distance, nearest = tree.query(reflected)
        residual = v[nearest] - reflected
        unresolved = np.flatnonzero(distance > floor)
        if len(unresolved):
            face, bary, exact = surface.nearest(reflected[unresolved])
            distance[unresolved] = exact
            residual[unresolved] = (
                np.einsum("ni,nij->nj", bary, surface.vertices[surface.faces[face]])
                - reflected[unresolved]
            )
        local = (
            mask[edges[:, 0]]
            & mask[edges[:, 1]]
            & (edge_length > span * DEFAULTS.topology_relative_tolerance)
        )
        if not local.any():
            result[region] = {
                "supported": False,
                "reason": "no_measured_surface_spacing",
            }
            continue
        spacing = float(np.median(edge_length[local]))
        limit = max(floor, spacing * DEFAULTS.symmetry_edge_fraction)
        bias = max(
            float(np.linalg.norm(residual[side].mean(axis=0))) for side in halves
        )
        bias_limit = max(floor, spacing * DEFAULTS.symmetry_coherent_edge_fraction)
        quantile = float(np.quantile(distance, DEFAULTS.symmetry_quantile))
        result[region] = {
            "supported": bool(quantile <= limit and bias <= bias_limit),
            "method": "regional_source_triangle_reflection",
            "samples": len(ids),
            "median_edge_length": spacing,
            "distance_quantile": quantile,
            "distance_max": float(distance.max()),
            "quantile_limit": limit,
            "mean_match_displacement_max": bias,
            "mean_displacement_limit": bias_limit,
        }
        result[region].update(domains.get(region, {}))
    return result


def constrain_automatic_landmarks(
    points, measurement, *, surface, protected=(), support_surface=None
):
    """Preserve asymmetric inputs and explicit edits; constrain supported pairs.

    Original-volume checks prevent a reflection average from moving a pivot
    outside a concave or locally asymmetric part. Missing digit counterparts
    remain missing; a resolved hand never invents joints on its opposite side.
    """
    result = {name: list(p) for name, p in points.items()}
    receipt = {
        "applied": False,
        "pairs": [],
        "central": [],
        "excluded": {},
        "open_surface_support": {},
        "projection_path_rejections": {},
        "artist_edits_changed": False,
    }
    regions = measurement.get("regions", {})
    if not measurement.get("plane_estimation", {}).get("supported", True):
        receipt["reason"] = "body_symmetry_plane_not_supported"
        return result, receipt
    if not measurement["supported"] and not any(
        row["supported"] for row in regions.values()
    ):
        receipt["reason"] = "input_surface_is_not_bilaterally_corresponding"
        return result, receipt
    n = np.asarray(measurement["normal"])
    c = measurement["offset"]

    def reflect(p):
        p = np.asarray(p)
        return p - 2 * (p @ n - c) * n

    protected = set(protected)
    candidates = {}
    groups = []

    def supported(name):
        if measurement["supported"]:
            return True
        local = (
            regions.get("central:" + name)
            if name in ("pelvis", "spine", "chest", "neck", "head")
            else None
        )
        return bool(
            (local or regions.get(_joint_region(name), {})).get("supported", False)
        )

    for name, p in points.items():
        if not name.startswith("Left_"):
            continue
        other = "Right_" + name[5:]
        if other not in points:
            continue
        if name in protected or other in protected:
            continue
        if not supported(name):
            receipt["excluded"][name] = receipt["excluded"][other] = (
                "regional_source_geometry_is_asymmetric"
            )
            continue
        mean = (np.asarray(p) + reflect(points[other])) / 2
        candidates[name] = mean
        candidates[other] = reflect(mean)
        groups.append((name, other))
    for name in ("pelvis", "spine", "chest", "neck", "head", "head_top"):
        if name in points and name not in protected:
            if not supported(name):
                receipt["excluded"][name] = "regional_source_geometry_is_asymmetric"
                continue
            p = np.asarray(points[name])
            candidates[name] = p - (p @ n - c) * n
            groups.append((name,))
    audit = surface.audit(candidates)
    invalid = set(audit["outside"]) | set(audit["needs_review"])
    if support_surface is not None:
        support = support_surface.audit(candidates)
        lateral_surface = None
        for name in audit["needs_review"]:
            views = audit["joints"][name]["axes"]
            enclosed = sum(view["enclosed"] for view in views.values())
            reliable_outside = any(
                not view["enclosed"] and not view["ambiguous_components"]
                for view in views.values()
            )
            # An open seam invalidates a whole connected component's winding,
            # including distant joints. Retain that warning, but allow a
            # measured reflection only with two original enclosing sections
            # AND containment in the existing closed analysis volume. A closed
            # original view contradicting containment still rejects it.
            if (
                enclosed >= 2
                and not reliable_outside
                and support["joints"][name]["status"] == "inside"
            ):
                invalid.discard(name)
                receipt["open_surface_support"][name] = {
                    "original_enclosed_axes": enclosed,
                    "closed_analysis_inside": True,
                    "original_topology_warning_retained": True,
                }
            elif (
                name in ("pelvis", "spine", "chest", "neck", "head")
                and not reliable_outside
                and support["joints"][name]["status"] == "inside"
            ):
                # A central projection changes only the lateral coordinate.
                # Even with open transverse seams, its entire movement can be
                # observed inside one original component's ray interval. Do
                # not use a union spanning separate limbs or accessory layers.
                if lateral_surface is None:
                    try:
                        from .joint_surface import JointSurface
                    except ImportError:
                        from joint_surface import JointSurface
                    axis = n / np.linalg.norm(n)
                    reference = np.eye(3)[np.argmin(np.abs(axis))]
                    transverse = np.cross(axis, reference)
                    transverse /= np.linalg.norm(transverse)
                    frame = np.column_stack(
                        (axis, transverse, np.cross(axis, transverse))
                    )
                    lateral_surface = JointSurface(
                        surface.vertices @ frame, surface.faces
                    )
                start = np.asarray(points[name]) @ frame
                end = np.asarray(candidates[name]) @ frame
                section = lateral_surface.axis_intervals(start, 0)
                low, high = sorted((float(start[0]), float(end[0])))
                tolerance = lateral_surface.tolerance
                # Fix the original point's innermost observed layer before
                # testing the movement. Filtering by the whole path first
                # could discard the body and accept a large outer accessory
                # which spans an otherwise empty gap between separate limbs.
                layers = [
                    layer
                    for layer in section["layers"]
                    if layer[0] - tolerance <= start[0] <= layer[1] + tolerance
                ]
                layer = min(layers, key=lambda row: row[1] - row[0]) if layers else None
                if (
                    layer is not None
                    and layer[0] - tolerance <= low
                    and high <= layer[1] + tolerance
                    and np.max(np.abs(start[1:] - end[1:])) <= tolerance
                ):
                    invalid.discard(name)
                    receipt["open_surface_support"][name] = {
                        "method": "central_projection_within_one_original_layer",
                        "original_enclosed_axes": enclosed,
                        "closed_analysis_inside": True,
                        "original_topology_warning_retained": True,
                        "normal": axis.tolist(),
                        "path_interval": [low, high],
                        "original_layer_interval": layer,
                        "layer_selection": "smallest_original_layer_containing_original_point",
                    }
                else:
                    receipt["projection_path_rejections"][name] = (
                        "projection_not_within_one_original_layer"
                    )
    rejected = {name: "original_surface_not_confirmed_inside" for name in invalid}

    def pivot_dependency(name):
        if name.endswith("_normal"):
            return name[:-7]
        if name.endswith("_thumb_side"):
            return name[:-11] + "_palm"
        if name.endswith("_toe_tip"):
            return name[:-4]
        if name == "head_top":
            return "head"
        if any(
            name.endswith(digit + "4")
            for digit in ("thumb", "index", "middle", "ring", "little")
        ):
            return name[:-1] + "3"
        return None

    # Endpoints and orientation handles are deliberately outside the volume
    # audit. They may follow a corrected pivot, never move independently of a
    # rejected or artist-protected pivot. Propagate rejection across pairs.
    changed = True
    while changed:
        changed = False
        for group in groups:
            reason = next((rejected[name] for name in group if name in rejected), None)
            if reason is None:
                for name in group:
                    pivot = pivot_dependency(name)
                    if pivot and (pivot not in candidates or pivot in rejected):
                        reason = "associated_pivot_not_constrained"
                        break
            if reason is not None:
                for name in group:
                    if name not in rejected:
                        rejected[name] = reason
                        changed = True
    for group in groups:
        if any(name in rejected for name in group):
            for name in group:
                receipt["excluded"][name] = rejected[name]
            continue
        for name in group:
            result[name] = candidates[name].tolist()
        receipt["pairs" if len(group) == 2 else "central"].append(
            list(group) if len(group) == 2 else group[0]
        )
    receipt["applied"] = bool(receipt["pairs"] or receipt["central"])
    receipt["pair_residual_max"] = max(
        (
            float(np.linalg.norm(np.asarray(result[a]) - reflect(result[b])))
            for a, b in receipt["pairs"]
        ),
        default=0.0,
    )
    receipt["central_residual_max"] = max(
        (abs(float(np.asarray(result[name]) @ n - c)) for name in receipt["central"]),
        default=0.0,
    )
    return result, receipt
