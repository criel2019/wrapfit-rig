# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Initialize complete editable hands from globally embedded body joints."""

try:
    from parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

try:
    from .finger_guides import extract
    from .joint_features import (
        spherical_components,
        refine_explicit_joints,
        distal_segment_joint,
    )
except ImportError:
    from finger_guides import extract
    from joint_features import (
        spherical_components,
        refine_explicit_joints,
        distal_segment_joint,
    )


def _hand_geometry(
    vertices, triangles, prepared, wrist, palm, reach, *, original_roi=False
):
    primary = (vertices, triangles) if prepared is None else prepared
    attempts = []
    try:
        digits, receipt = extract(*primary, wrist, palm, reach=reach)
        return np.asarray(primary[0]), digits, receipt
    except ValueError as error:
        attempts.append({"mode": "strict_source_union", "error": str(error)[:600]})
    candidates = []
    # An exact crop of one closed source has no alternate topology to recover.
    # Do not weld/traverse the entire body again after the same ROI failed.
    surfaces = (
        [("original_topology_roi", primary)]
        if original_roi
        else [
            ("original_topology", (vertices, triangles)),
            ("analysis_volume", primary),
        ]
    )
    for label, pair in surfaces:
        try:
            digits, receipt = extract(*pair, wrist, palm, reach=reach, adaptive=True)
            attempts.append({"mode": label, "resolved_digits": list(digits)})
            candidates.append(
                (len(digits), label, np.asarray(pair[0]), digits, receipt)
            )
        except ValueError as error:
            attempts.append({"mode": label, "error": str(error)[:600]})
    if not candidates:
        # Classification failure is local to this hand. Validate its connected
        # wrist-to-front envelope before accepting ordinary Hand articulation;
        # invalid input or a truncated/misplaced hand must still fail.
        for label, pair in surfaces:
            try:
                digits, receipt = extract(
                    *pair, wrist, palm, reach=reach, adaptive=True, hand_only=True
                )
                candidates.append((0, label, np.asarray(pair[0]), digits, receipt))
                break
            except ValueError as error:
                attempts.append(
                    {"mode": label + "_hand_envelope", "error": str(error)[:600]}
                )
    if not candidates:
        raise ValueError("No usable wrist-to-front hand surface: " + str(attempts))
    # Prefer the original topology when both resolve the same digits. A repaired
    # analysis volume may connect split shells, but never replaces export skin.
    _, label, v, digits, receipt = max(
        candidates, key=lambda item: (item[0], item[1] == "original_topology")
    )
    receipt.update(
        {
            "surface_method": label,
            "surface_candidates": attempts,
            "resolved_digits": list(digits),
        }
    )
    return v, digits, receipt


def _detached_source_hand(topology, elbow, palm):
    """Use a distal skin component's actual wrist opening when it is detached.

    This independent boundary measurement does not read authored bones. It is
    limited to components wholly distal to the elbow with closed boundary loops;
    connected full-body skin continues through the existing intrinsic solver.
    """
    v, f, labels = topology
    component = labels[int(np.argmin(np.linalg.norm(v - palm, axis=1)))]
    ids = np.flatnonzero(labels == component)
    cloud = v[ids]
    axis = palm - elbow
    length = np.linalg.norm(axis)
    if length <= DEFAULTS.minimum_segment_length:
        return None
    axis /= length
    if np.min((cloud - elbow) @ axis) <= 0:
        return None
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[ids] = np.arange(len(ids))
    faces = remap[f[np.all(labels[f] == component, axis=1)]]
    edges, counts = np.unique(
        np.sort(
            np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]),
            axis=1,
        ),
        axis=0,
        return_counts=True,
    )
    boundary = edges[counts == 1]
    if len(boundary) < 3:
        return None
    degree = np.bincount(boundary.ravel(), minlength=len(cloud))
    if np.any(degree[degree > 0] != 2):
        return None
    _, loops = connected_components(
        coo_matrix(
            (np.ones(len(boundary)), (boundary[:, 0], boundary[:, 1])),
            shape=(len(cloud), len(cloud)),
        ),
        directed=False,
    )
    candidates = []
    for label in np.unique(loops[boundary[:, 0]]):
        ring = cloud[boundary[loops[boundary[:, 0]] == label]]
        lengths = np.linalg.norm(ring[:, 1] - ring[:, 0], axis=1)
        if lengths.sum() <= DEFAULTS.minimum_segment_length:
            continue
        centre = np.average(ring.mean(1), axis=0, weights=lengths)
        projection = float((centre - elbow) @ axis)
        if 0 < projection < length:
            candidates.append((projection, centre))
    if not candidates:
        return None
    wrist = min(candidates, key=lambda item: item[0])[1]
    palm_seed = (wrist + cloud.mean(0)) / 2
    reach = float(
        np.linalg.norm(cloud - wrist, axis=1).max()
        + np.median(np.linalg.norm(cloud[edges[:, 0]] - cloud[edges[:, 1]], axis=1))
    )
    try:
        digits, receipt = extract(
            cloud, faces, wrist, palm_seed, reach=reach, adaptive=True
        )
    except ValueError:
        return None
    if len(digits) < 2:
        return None
    receipt.update(
        surface_method="detached_original_skin",
        wrist_source="length_weighted_proximal_boundary",
        wrist_position=wrist.tolist(),
        vertex_index_domain="selected welded original hand component",
        original_body_component_vertices=ids.tolist(),
    )
    return cloud, digits, receipt, wrist, palm_seed, reach


def add_hand_landmarks(
    vertices,
    triangles,
    body_points,
    *,
    side_surfaces=None,
    original_roi_sides=(),
    analysis_surface=None,
):
    points = {name: list(value) for name, value in body_points.items()}
    receipts = {}
    # Geometry-only features: authored bones and weights are never read here.
    features, topology = spherical_components(vertices, triangles, return_topology=True)
    try:
        from .global_landmarks import _bottleneck
        from .joint_surface import JointSurface
    except ImportError:
        from global_landmarks import _bottleneck
        from joint_surface import JointSurface
    volume_vertices, volume_faces = (
        analysis_surface if analysis_surface is not None else (vertices, triangles)
    )
    original_surface = JointSurface(vertices, triangles)
    for side in ("Left", "Right"):
        wrist = np.asarray(points[side + "_wrist"])
        palm = np.asarray(points[side + "_palm"])
        forearm = np.linalg.norm(wrist - np.asarray(points[side + "_elbow"]))
        reach = max(
            np.linalg.norm(palm - wrist) * 4,
            forearm * DEFAULTS.hand_branch_forearm_reach_ratio,
        )
        detached = _detached_source_hand(
            topology, np.asarray(points[side + "_elbow"]), palm
        )
        if detached is not None:
            v, digits, receipt, wrist, palm, reach = detached
            points[side + "_wrist"] = wrist.tolist()
        else:
            v, digits, receipt = _hand_geometry(
                vertices,
                triangles,
                side_surfaces[side] if side_surfaces is not None else None,
                wrist,
                palm,
                reach,
                original_roi=side in original_roi_sides,
            )
        # The embedded hand endpoint may stop in a bent forearm. Once the
        # actual metacarpal fan is observed, it supplies the distal extent for
        # the same enclosed-section wrist measurement used by the body stage.
        # Preserve detached wrist openings and independently measured balls;
        # neither a model name nor a pose classification selects this path.
        bases = np.asarray(
            [digits[d][0] for d in ("index", "middle", "ring", "little") if d in digits]
        )
        if detached is None and len(bases) >= 2:
            before = wrist.copy()
            elbow = np.asarray(points[side + "_elbow"])
            candidate, wrist_report = distal_segment_joint(
                features, elbow, bases.mean(axis=0)
            )
            if candidate is None:
                try:
                    candidate, section_report = _bottleneck(
                        volume_vertices,
                        volume_faces,
                        elbow,
                        bases.mean(axis=0),
                        (1 / 2, 1),
                    )
                    wrist_report.update(
                        method="metacarpal_supported_enclosed_wrist_sections",
                        **section_report,
                    )
                    if section_report["at_search_boundary"]:
                        candidate = None
                except ValueError as error:
                    wrist_report.update(
                        method="unresolved_wrist_sections", error=str(error)
                    )
            else:
                wrist_report["method"] = "source_spherical_wrist_center"
            if candidate is not None:
                check = original_surface.audit({side + "_wrist": candidate})
                if not check["outside"]:
                    wrist = candidate
                    points[side + "_wrist"] = wrist.tolist()
                    # The CMC draft is explicitly inferred from wrist/MCP.
                    # Recompute it before independent joint-feature fitting.
                    if "thumb" in digits:
                        digits["thumb"][0] = (
                            (wrist + np.asarray(digits["thumb"][1])) / 2
                        ).tolist()
                else:
                    wrist_report["rejected_original_surface"] = check["outside"]
            receipt["wrist_refinement"] = {
                **wrist_report,
                "before": before.tolist(),
                "after": wrist.tolist(),
            }
        digits, placements = (
            refine_explicit_joints(digits, receipt, v, features, wrist, palm)
            if digits
            else ({}, {})
        )
        receipt["joint_placement"] = placements
        bases = np.asarray(
            [digits[d][0] for d in ("index", "middle", "ring", "little") if d in digits]
        )
        # Fit the palm plane to its metacarpal fan, rather than assuming a
        # fixed world roll. A refined palm centre also removes short native
        # endpoint offsets from the Hand source segment.
        cloud = (
            np.vstack((bases, wrist))
            if len(bases) >= 2
            else v[receipt["hand_surface_vertex_domain"]]
            if "hand_surface_vertex_domain" in receipt
            else v[
                (np.linalg.norm(v - wrist, axis=1) < reach)
                & ((v - wrist) @ (palm - wrist) >= 0)
            ]
        )
        _, _, axes = np.linalg.svd(cloud - cloud.mean(axis=0), full_matrices=False)
        normal = axes[-1]
        # PCA defines an unoriented plane, not its palmar side. The ordered
        # radial-to-ulnar metacarpals and anatomical handedness resolve its
        # sign under arbitrary rigid hand rotations. Camera/body forward does
        # not: it can make positive finger flexion bend toward the dorsum.
        if len(bases) >= 2:
            longitudinal = bases.mean(axis=0) - wrist
            radial = bases[0] - bases[-1]
            palmar = np.cross(longitudinal, radial) * (1 if side == "Left" else -1)
            if np.linalg.norm(palmar) < DEFAULTS.matrix_tolerance:
                raise ValueError(
                    "Degenerate metacarpal fan; edit " + side + " palm orientation."
                )
            if normal @ palmar < 0:
                normal = -normal
            receipt["palm_orientation_source"] = (
                "ordered metacarpal fan and anatomical handedness"
            )
        else:
            # No individual finger hinges are created for an unresolved hand.
            if normal @ np.array((0, -1, 0)) < 0:
                normal = -normal
            receipt["palm_orientation_source"] = (
                "unoriented whole-hand plane; no finger hinges"
            )
        if len(bases):
            palm = wrist + 0.5 * (bases.mean(axis=0) - wrist)
        elif "hand_front_center" in receipt:
            palm = np.asarray(receipt["hand_front_center"])
        points[side + "_palm"] = palm.tolist()
        handle_length = float(np.linalg.norm(palm - wrist))
        points[side + "_palm_normal"] = (palm + normal * handle_length).tolist()
        receipt.update(
            {
                "analysis_reach": reach,
                "palm_plane_normal": normal.tolist(),
                "resolved_digits": list(digits),
                "digit_count": len(digits),
            }
        )
        if not digits:
            receipts[side] = receipt
            continue
        points[side + "_thumb_side"] = list(digits["thumb"][1])
        for digit, positions in digits.items():
            for number, p in enumerate(positions, 1):
                points[side + "_" + digit + str(number)] = list(p)
        thumb_domain = next(
            b["source_vertex_domain"]
            for b in receipt["branches"]
            if b["digit"] == "thumb"
        )
        cloud = v[thumb_domain]
        _, values, axes = np.linalg.svd(cloud - cloud.mean(axis=0), full_matrices=False)
        pulp_normal = axes[-1]
        if pulp_normal @ normal < 0:
            pulp_normal = -pulp_normal
        # Distal roll follows measured thumb flattening; CMC keeps the palm
        # basis. The independently editable CMC/MCP/IP controls remain intact.
        for joint in (2, 3):
            point = np.asarray(digits["thumb"][joint - 1])
            axis = np.asarray(digits["thumb"][joint]) - point
            transverse = pulp_normal - axis * (pulp_normal @ axis) / (axis @ axis)
            if np.linalg.norm(transverse) < DEFAULTS.minimum_segment_length:
                raise ValueError(
                    "Ambiguous automatic thumb orientation; edit its direction handle."
                )
            transverse /= np.linalg.norm(transverse)
            # Thumb MCP/IP flexion closes across the palm. Its flattened
            # phalanges can be perpendicular to the four-finger palm plane,
            # whose normal cannot determine the pulp/nail sign reliably.
            across = (
                np.asarray(digits["middle"][0])
                if "middle" in digits
                else bases.mean(axis=0)
            ) - point
            if transverse @ across < 0:
                transverse = -transverse
            points[side + "_thumb" + str(joint) + "_normal"] = (
                point + transverse * handle_length
            ).tolist()
        receipt.update(
            {
                "analysis_reach": reach,
                "palm_plane_normal": normal.tolist(),
                "thumb_flattening_singular_values": values.tolist(),
                "CMC_orientation": "palm basis; independent from measured distal thumb roll",
                "thumb_flexion_sign": "toward middle metacarpal; measured transverse plane",
            }
        )
        receipt.setdefault(
            "vertex_index_domain",
            "temporary " + side + " hand analysis surface"
            if side_surfaces is not None
            else "original body vertices",
        )
        receipt["inferred_joints"] = {
            side
            + "_thumb1": "midpoint of measured wrist and thumb MCP; not an independent surface observation"
        }
        receipts[side] = receipt
    return points, receipts
