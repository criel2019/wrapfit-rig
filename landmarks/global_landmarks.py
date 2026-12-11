# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Global medial-volume skeleton embedding, with editable anatomical landmarks.

Analysis-only position welding never changes the original mesh or its indexing.
Baran & Popovic, SIGGRAPH 2007: https://people.csail.mit.edu/ibaran/papers/2007-SIGGRAPH-Pinocchio.pdf
The native solver and its HumanSkeleton template use the supplied LGPL source.
Section bottlenecks and midpoint subdivisions are independent geometric drafts,
not anatomical proportions claimed by the paper.
"""

try:
    from parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np


def joint_review_requirements(diagnostics, *, supplied_points=()):
    """Expose unresolved articulation priors without treating them as observations.

    Actual source joint features and the final observed-axis refinement take
    precedence over the earlier section receipt. A shaft axis does not locate
    the articulation along that axis. The final hand query likewise supersedes
    an earlier wrist draft when it cannot resolve a wrist section. The public
    template's degree-two back point and shoulder fork are torso placement
    priors, not observations of the proximal Spine/Chest articulations.
    Explicitly supplied points already carry the caller's placement authority.
    """
    local = diagnostics.get("local_anatomical_refinement", {})
    sections = local.get("articulated_sections", {}).get("joints", {})
    measured = local.get("source_joint_features", {}).get("joints", {})
    final = diagnostics.get("final_observed_bends", {}).get("joints", {})
    supplied = set(supplied_points)
    joints = {}
    torso = local.get("torso_articulation", {})
    for key, source in (("spine", "back"), ("chest", "shoulders")):
        if (
            key in supplied
            or key in measured
            or final.get(key, {}).get("status") == "applied"
        ):
            continue
        row = torso.get(key, {})
        # The selected-template fallback covers saved automatic proposals made
        # before this provenance field existed; it does not alter their points.
        unresolved = row.get("anatomical_feature_resolved") is False or (
            not row and bool(diagnostics.get("selected_template_name"))
        )
        if unresolved:
            joints[key] = {
                "method": row.get("method", "embedded_torso_articulation_prior"),
                "public_template_point": source,
                "anatomical_feature_resolved": False,
                "reason": "torso_articulation_not_independently_observed",
                "dependent_keys": ["pelvis", "neck"],
            }
    keys = [
        side + "_" + hinge for side in ("Left", "Right") for hinge in ("elbow", "knee")
    ] + ["neck"]
    for key in keys:
        row = sections.get(key, {})
        if (
            key in supplied
            or key in measured
            or final.get(key, {}).get("status") == "applied"
        ):
            continue
        if (
            row.get("method") == "global_articulation_prior_preserved"
            and row.get("anatomical_feature_resolved") is False
        ):
            joints[key] = {
                "method": row["method"],
                "anatomical_feature_resolved": False,
                "final_observation": final.get(key, {}).get("status", "not_available"),
            }
            if key == "neck":
                # These seeds use the current Neck position; expose that
                # dependency to placement consumers without inventing a
                # second approval flag or changing any supplied coordinates.
                dependents = []
                for side in ("Left", "Right"):
                    dependent = side + "_clavicle"
                    seed = sections.get(dependent, {})
                    if (
                        dependent not in supplied
                        and dependent not in measured
                        and final.get(dependent, {}).get("status") != "applied"
                        and seed.get("method") == "neck_shoulder_connection_seed"
                        and seed.get("anatomical_feature_resolved") is False
                    ):
                        dependents.append(dependent)
                if dependents:
                    joints[key]["dependent_keys"] = dependents
    hands = diagnostics.get("automatic_hands", {})
    for side in ("Left", "Right"):
        shoulder = side + "_shoulder"
        row = sections.get(shoulder, {})
        if (
            shoulder not in supplied
            and shoulder not in measured
            and final.get(shoulder, {}).get("status") != "applied"
            and row.get("method") == "observed_proximal_limb_axis"
        ):
            joints[shoulder] = {
                "method": row["method"],
                "anatomical_feature_resolved": False,
                "reason": "shaft_axis_does_not_locate_articulation_along_axis",
            }

        wrist = side + "_wrist"
        hand = hands.get(side, {})
        observation = hand.get("wrist_refinement", {})
        # An accepted source sphere or detached original wrist opening has
        # independent geometric provenance. A search-boundary minimum is not
        # an observed wrist location, even when a body-stage draft preceded it.
        if (
            wrist not in supplied
            and wrist not in measured
            and hand.get("wrist_source") != "length_weighted_proximal_boundary"
        ):
            unresolved = None
            if observation:
                if observation.get("rejected_original_surface"):
                    unresolved = "final_wrist_observation_rejected_by_original_surface"
                elif observation.get("error"):
                    unresolved = "final_wrist_section_unresolved"
                elif observation.get("at_search_boundary") is True:
                    unresolved = "final_wrist_minimum_at_search_boundary"
            elif local.get(wrist, {}).get("selected") == "embedded":
                unresolved = "embedded_wrist_prior_without_resolved_section"
            if unresolved:
                joints[wrist] = {
                    "method": observation.get("method", "embedded_wrist_prior"),
                    "anatomical_feature_resolved": False,
                    "reason": unresolved,
                }

        # Show the neighbouring elbow/palm as chain context. This does not
        # revoke an actual observation or ask again about supplied positions.
        context = [side + "_elbow", side + "_palm"]
        for key in (shoulder, wrist):
            if key in joints:
                joints[key]["dependent_keys"] = [
                    dependent
                    for dependent in context
                    if dependent not in supplied
                    and dependent not in measured
                    and final.get(dependent, {}).get("status") != "applied"
                    and dependent not in joints
                ]
    for row in joints.values():
        if "dependent_keys" in row:
            row["dependent_keys"] = list(
                dict.fromkeys(
                    key
                    for key in row["dependent_keys"]
                    if key not in supplied
                    and key not in measured
                    and key not in joints
                    and final.get(key, {}).get("status") != "applied"
                )
            )
    dependent_keys = list(
        dict.fromkeys(
            dependent
            for row in joints.values()
            for dependent in row.get("dependent_keys", ())
        )
    )
    return {
        "schema": 1,
        "required": bool(joints),
        "keys": list(joints),
        "dependent_keys": dependent_keys,
        "reason": "unobserved_articulation_prior"
        if joints
        else "no_unresolved_articulation_prior",
        "joints": joints,
    }


from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

try:
    from .native_embedding import build_embedding
except ImportError:
    from native_embedding import build_embedding


def _prepared_surface(vertices, triangles):
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(triangles, dtype=np.int64)
    if (
        v.ndim != 2
        or v.shape[1] != 3
        or not np.isfinite(v).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or len(f) == 0
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError(
            "Global embedding requires finite vertices and valid triangles."
        )
    size = float(np.ptp(v, axis=0).max())
    if size <= DEFAULTS.absolute_geometry_tolerance:
        raise ValueError("Body has no spatial extent.")
    indexed_edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges, edge_inverse, counts = np.unique(
        np.sort(indexed_edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    winding = np.bincount(
        edge_inverse, weights=np.where(indexed_edges[:, 0] < indexed_edges[:, 1], 1, -1)
    )
    indexed_closed = bool(
        np.all(counts == 2)
        and np.all(winding == 0)
        and np.all(edges[:, 0] != edges[:, 1])
    )
    if indexed_closed:
        # A valid indexed surface can intentionally contain coincident vertices
        # on different sheets. Re-welding them can create nonmanifold junctions.
        welded = v
        faces = f
        inverse = np.arange(len(v))
    else:
        _, representatives, inverse = np.unique(
            np.round(v / (size * DEFAULTS.topology_relative_tolerance)).astype(
                np.int64
            ),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        welded = v[representatives]
        faces = inverse[f]
        faces = faces[
            (faces[:, 0] != faces[:, 1])
            & (faces[:, 1] != faces[:, 2])
            & (faces[:, 2] != faces[:, 0])
        ]
        _, unique = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        faces = faces[np.sort(unique)]
        edges = np.sort(
            np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
        )
        edges, counts = np.unique(edges, axis=0, return_counts=True)
    _, labels = connected_components(
        coo_matrix(
            (np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
            shape=(len(welded), len(welded)),
        ),
        directed=False,
    )
    # A disconnected accessory cannot determine the body skeleton. Select the
    # largest enclosed surface by area, reporting everything excluded explicitly.
    areas = (
        np.linalg.norm(
            np.cross(
                welded[faces[:, 1]] - welded[faces[:, 0]],
                welded[faces[:, 2]] - welded[faces[:, 0]],
            ),
            axis=1,
        )
        / 2
    )
    components = np.bincount(labels[faces[:, 0]], weights=areas)
    selected = int(np.argmax(components))
    included = labels == selected
    faces = faces[included[faces[:, 0]]]
    used = np.unique(faces)
    remap = np.full(len(welded), -1)
    remap[used] = np.arange(len(used))
    surface = welded[used]
    faces = remap[faces]
    try:
        from .surface_coverage import require_body_coverage
    except ImportError:
        from surface_coverage import require_body_coverage
    coverage = require_body_coverage(v, surface)
    e = np.sort(
        np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    )
    _, counts = np.unique(e, axis=0, return_counts=True)
    if np.any(counts != 2):
        raise ValueError(
            "Global volume embedding requires a closed manifold body analysis surface; "
            f"{np.count_nonzero(counts == 1)} open and {np.count_nonzero(counts > 2)} nonmanifold edges. "
            "Close the body openings explicitly; original meshes were not modified."
        )
    volume = (
        np.sum(
            np.einsum(
                "ij,ij->i",
                surface[faces[:, 0]],
                np.cross(surface[faces[:, 1]], surface[faces[:, 2]]),
            )
        )
        / 6
    )
    if volume < 0:
        faces = faces[:, [0, 2, 1]]
    return (
        surface,
        faces,
        {
            "original_vertices": len(v),
            "analysis_vertices": len(surface),
            "analysis_triangles": len(faces),
            "components": len(components),
            "excluded_original_vertices": int(np.count_nonzero(~included[inverse])),
            "original_mesh_changed": False,
            "closed_manifold": True,
            "preserved_indexed_topology": indexed_closed,
            "main_component_span_coverage": coverage,
        },
    )


def _template(public, arm_pose):
    """Subdivide the public HumanSkeleton graph, with no private ratio table.

    Library coordinates are already normalized by Mesh.normalizeBoundingBox.
    Degree-two neck/clavicle/wrist seeds use edge midpoints. Wrist/neck positions
    are subsequently measured from enclosed surface sections; all are editable.
    T-pose rotates the public arm edges horizontally while preserving lengths.
    """
    q = {name: np.asarray(point, dtype=float).copy() for name, point in public.items()}
    points = [
        ("chest", "-", q["shoulders"], "-", 0, 1),
        ("spine", "chest", q["back"], "-", 0, 0),
        ("pelvis", "spine", q["hips"], "-", 0, 1),
        ("neck", "chest", q.get("neck", (q["shoulders"] + q["head"]) / 2), "-", 0, 0),
        ("head", "neck", q["head"], "-", 0, 1),
    ]
    for side, source, sign in [("Left", "r", 1), ("Right", "l", -1)]:
        shoulder, elbow, hand = (
            q[source + n].copy() for n in ("shoulder", "elbow", "hand")
        )
        if arm_pose == "T":
            upper = np.linalg.norm(elbow - shoulder)
            lower = np.linalg.norm(hand - elbow)
            elbow = shoulder + np.array([sign * upper, 0, 0])
            hand = elbow + np.array([sign * lower, 0, 0])
        rows = [
            ("hip", "pelvis", q[source + "thigh"], 0),
            ("knee", side + "_hip", q[source + "knee"], 0),
            ("ankle", side + "_knee", q[source + "ankle"], 0),
            ("toe", side + "_ankle", q[source + "foot"], 1),
            ("clavicle", "chest", (q["shoulders"] + shoulder) / 2, 0),
            ("shoulder", side + "_clavicle", shoulder, 0),
            ("elbow", side + "_shoulder", elbow, 0),
            ("wrist", side + "_elbow", (elbow + hand) / 2, 0),
            ("palm", side + "_wrist", hand, 0),
        ]
        for name, parent, point, foot in rows:
            symmetry = "Left_" + name if side == "Right" else "-"
            points.append((side + "_" + name, parent, point, symmetry, foot, 0))
    return points


def _ray_exit(v, f, point, direction):
    direction = np.asarray(direction, dtype=float).copy()
    direction /= np.linalg.norm(direction)
    a = v[f[:, 0]]
    e1 = v[f[:, 1]] - a
    e2 = v[f[:, 2]] - a
    h = np.cross(np.broadcast_to(direction, e2.shape), e2)
    det = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(det) > DEFAULTS.ray_determinant_relative_tolerance
    inv = np.zeros(len(det))
    inv[valid] = 1 / det[valid]
    s = point - a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    b = inv * (q @ direction)
    t = inv * np.einsum("ij,ij->i", e2, q)
    valid &= (
        (u >= -DEFAULTS.topology_relative_tolerance)
        & (b >= -DEFAULTS.topology_relative_tolerance)
        & (u + b <= 1 + DEFAULTS.topology_relative_tolerance)
        & (t > DEFAULTS.topology_relative_tolerance)
    )
    if not valid.any():
        raise ValueError(
            "Embedded endpoint does not have a surface exit along its anatomical direction."
        )
    return point + direction * float(t[valid].min())


def _bottleneck(v, f, start, end, interval):
    axis = end - start
    axis /= np.linalg.norm(axis)
    transverse = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    transverse /= np.linalg.norm(transverse)
    second = np.cross(axis, transverse)
    directions = [
        np.cos(a) * transverse + np.sin(a) * second
        for a in np.linspace(0, 2 * np.pi, DEFAULTS.section_ray_count, endpoint=False)
    ]
    centres = []
    radii = []
    section_faces = _section_candidates(v, f, axis)
    for fraction in np.linspace(*interval, DEFAULTS.neck_section_count + 2)[1:-1]:
        point = start + (end - start) * fraction
        local_faces = section_faces(point)
        try:
            exits = np.asarray(
                [_ray_exit(v, local_faces, point, d) for d in directions]
            )
        except ValueError:
            continue
        # Opposed ray pairs correct a centreline offset before measuring width.
        centre = exits.mean(axis=0)
        centres.append(centre)
        radii.append(float(np.sqrt(np.mean(np.sum((exits - centre) ** 2, axis=1)))))
    if len(radii) < 8:
        raise ValueError(
            "Insufficient enclosed sections for anatomical bottleneck refinement."
        )
    taps = DEFAULTS.neck_smoothing_taps
    smooth = np.convolve(
        np.pad(radii, (taps // 2, taps // 2), mode="edge"),
        np.ones(taps) / taps,
        mode="valid",
    )
    chosen = int(np.argmin(smooth))
    return centres[chosen], {
        "samples": len(radii),
        "radius": radii[chosen],
        "at_search_boundary": chosen in (0, len(radii) - 1),
    }


def _section_candidates(v, f, normal):
    """Conservative triangle/plane bounds before exact ray intersections.

    Section rays lie in a plane perpendicular to the limb axis. A triangle
    wholly outside that plane cannot intersect any of those rays. Retain the
    barycentric tolerance envelope and floating-point roundoff at the bounds.
    The original triangles and exact intersection rule remain unchanged.
    """
    projected = np.einsum("ij,j->i", v, normal)[f]
    padding = DEFAULTS.topology_relative_tolerance * (
        np.abs(projected[:, 1] - projected[:, 0])
        + np.abs(projected[:, 2] - projected[:, 0])
    ) + np.finfo(float).eps * 16 * np.maximum(1, np.max(np.abs(projected), axis=1))
    low = projected.min(axis=1) - padding
    high = projected.max(axis=1) + padding

    def candidates(point):
        coordinate = float(point @ normal)
        return f[(low <= coordinate) & (high >= coordinate)]

    return candidates


def _head_transition(v, f, neck, cranial_centre, neck_radius):
    """First cranial section wider than the neck by one measured edge spacing.

    This resolves the end of a narrow neck at the mesh's own sampling scale;
    it does not insert a fixed percentage of the neck/head segment.
    """
    edges = np.unique(
        np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1),
        axis=0,
    )
    spacing = float(np.median(np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)))
    axis = cranial_centre - neck
    axis = axis / np.linalg.norm(axis)
    transverse = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    transverse /= np.linalg.norm(transverse)
    second = np.cross(axis, transverse)
    directions = [
        np.cos(a) * transverse + np.sin(a) * second
        for a in np.linspace(0, 2 * np.pi, DEFAULTS.section_ray_count, endpoint=False)
    ]
    samples = []
    section_faces = _section_candidates(v, f, axis)
    for fraction in np.linspace(0, 1, DEFAULTS.neck_section_count + 2)[1:-1]:
        point = neck + (cranial_centre - neck) * fraction
        local_faces = section_faces(point)
        try:
            exits = np.asarray(
                [_ray_exit(v, local_faces, point, d) for d in directions]
            )
        except ValueError:
            continue
        centre = exits.mean(0)
        radius = float(np.sqrt(np.mean(np.sum((exits - centre) ** 2, axis=1))))
        samples.append({"fraction": float(fraction), "radius": radius})
        if radius > neck_radius + spacing:
            return centre, {
                "status": "resolved_expansion",
                "edge_spacing": spacing,
                "neck_radius": neck_radius,
                "samples": samples,
            }
    return (neck + cranial_centre) / 2, {
        "status": "unresolved_editable_midpoint",
        "edge_spacing": spacing,
        "samples": samples,
    }


def propose_body_landmarks(
    vertices,
    triangles,
    neck_point=None,
    forward=(0, -1, 0),
    *,
    cache_directory=None,
    work_directory=None,
    analysis_vertices=None,
    analysis_triangles=None,
):
    try:
        from .progress import report_progress
    except ImportError:
        from progress import report_progress
    report_progress("body_surface")
    forward = np.asarray(forward, dtype=float).copy()
    if (
        forward.shape != (3,)
        or not np.isfinite(forward).all()
        or np.linalg.norm(forward[:2]) < DEFAULTS.topology_relative_tolerance
    ):
        raise ValueError("Provide a finite horizontal body forward direction.")
    forward[2] = 0
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    up = np.array((0.0, 0.0, 1.0))
    # For the established -Y forward / Z up convention, Left is positive X.
    left = -right
    basis = np.column_stack((left, up, forward))
    if (analysis_vertices is None) != (analysis_triangles is None):
        raise ValueError("Analysis vertices and triangles must be supplied together.")
    using_volume = analysis_vertices is not None
    world, faces, prepared = _prepared_surface(
        analysis_vertices if using_volume else vertices,
        analysis_triangles if using_volume else triangles,
    )
    if using_volume:
        try:
            from .surface_coverage import require_body_coverage
        except ImportError:
            from surface_coverage import require_body_coverage
        prepared["original_body_span_coverage"] = require_body_coverage(vertices, world)
        prepared["source_vertex_domain"] = (
            "temporary analysis volume; original body unchanged"
        )
        prepared["original_body_vertices"] = len(vertices)
    canonical = world @ basis
    report_progress("body_embedding")
    exe, build = build_embedding(cache_directory)
    public = json.loads(
        subprocess.run(
            [str(exe), "--human-template"], check=True, capture_output=True, text=True
        ).stdout
    )
    profiles = [("public_human", public)]
    try:
        from .section_geometry import adapt_public_template
    except ImportError:
        from section_geometry import adapt_public_template
    adapted, section_receipt = adapt_public_template(public, canonical, faces)
    if adapted is not None:
        profiles.append(("measured_body_extent", adapted))
    # The strongest two-sided expansion is an independent geometric hypothesis; evaluate it
    # with the same shared medial field and global embedding objective.
    candidates = section_receipt.get("candidates", [])
    if candidates:
        prominent = max(candidates, key=lambda item: item["prominence"])
        if prominent["height"] != section_receipt.get("height"):
            candidate, _ = adapt_public_template(
                public,
                canonical,
                faces,
                measured_section=(prominent["height"], section_receipt),
            )
            if candidate is not None:
                profiles.append(("measured_neck_prominence", candidate))
    templates = []
    with tempfile.TemporaryDirectory(
        prefix="motionroom_global_", dir=work_directory
    ) as folder:
        folder = Path(folder)
        mesh = folder / "body.off"
        with mesh.open("w", encoding="ascii") as out:
            out.write(f"OFF\n{len(canonical)} {len(faces)} 0\n")
            np.savetxt(out, canonical, fmt="%.17g")
            np.savetxt(out, np.column_stack((np.full(len(faces), 3), faces)), fmt="%d")
        for label, profile in profiles:
            for pose in ("A", "T"):
                name = label + "_" + pose
                path = folder / (name + ".tsv")
                with path.open("w", encoding="ascii") as out:
                    for joint, parent, p, sym, foot, fat in _template(profile, pose):
                        out.write(
                            f"{joint} {parent} {p[0]} {p[1]} {p[2]} {sym} {foot} {fat}\n"
                        )
                templates.append((name, path))
        result = subprocess.run(
            [
                str(exe),
                str(mesh),
                str(folder / "embedding.json"),
                *[str(p) for _, p in templates],
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=240,
        )
        if result.returncode or not (folder / "embedding.json").is_file():
            raise ValueError(
                "Global skeleton embedding failed; no section fallback: "
                + result.stderr[-2800:]
            )
        native = json.loads((folder / "embedding.json").read_text())
    points = {name: np.asarray(p) @ basis.T for name, p in native.pop("points").items()}
    # Measure the original body, not voxel samples or a presumed input pose.
    # Apply the constraint after all body refinements below; earlier projection
    # was overwritten by independently detected source joints.
    try:
        from .landmark_symmetry import (
            measure_surface_symmetry,
            constrain_automatic_landmarks,
        )
    except ImportError:
        from landmark_symmetry import (
            measure_surface_symmetry,
            constrain_automatic_landmarks,
        )
    # The public template's head endpoint is the cranial volume centre. Our
    # Head bone starts at the skull base, with a separate Neck bone below it.
    report_progress("joint_sections")
    cranial_centre = points["head"].copy()
    local_refinement = {}
    for side in ("Left", "Right"):
        embedded_wrist = points[side + "_wrist"].copy()
        wrist, receipt = _bottleneck(
            world, faces, points[side + "_elbow"], points[side + "_palm"], (1 / 2, 1)
        )
        # A minimum at a search boundary is not an anatomical bottleneck.
        # In tapered hands it was moving the wrist into the fingers.
        points[side + "_wrist"] = (
            embedded_wrist if receipt["at_search_boundary"] else wrist
        )
        receipt["embedded_wrist"] = embedded_wrist.tolist()
        receipt["selected"] = (
            "embedded" if receipt["at_search_boundary"] else "interior_bottleneck"
        )
        local_refinement[side + "_wrist"] = receipt
    # Preserve the actual global wrist solution. A minimum-radius search can
    # select a disconnected forearm seam rather than the anatomical wrist.
    # Artist edits are subsequently consumed verbatim by the rig builder.
    if neck_point is not None:
        neck = np.asarray(neck_point, dtype=float)
        if neck.shape != (3,) or not np.isfinite(neck).all():
            raise ValueError("Artist neck pivot must be finite XYZ.")
        points["neck"] = neck
    try:
        from .joint_features import (
            refine_body_joints,
            spherical_components,
            distal_segment_joint,
        )
    except ImportError:
        from joint_features import (
            refine_body_joints,
            spherical_components,
            distal_segment_joint,
        )
    report_progress("joint_features")
    features = spherical_components(vertices, triangles)
    for side in ("Left", "Right"):
        wrist, feature_receipt = distal_segment_joint(
            features, points[side + "_elbow"], points[side + "_palm"]
        )
        if wrist is not None:
            points[side + "_wrist"] = wrist
        local_refinement[side + "_wrist_feature"] = feature_receipt
    points, body_features = refine_body_joints(
        vertices, triangles, points, features=features
    )
    points = {name: np.asarray(point, dtype=float) for name, point in points.items()}
    local_refinement["source_joint_features"] = body_features
    try:
        from .anatomical_sections import refine_anatomical_sections
    except ImportError:
        from anatomical_sections import refine_anatomical_sections
    # Express section queries in a local lateral/posterior/up frame. The input
    # pose and geometry are unchanged, including asymmetric or bent limbs.
    frame = np.column_stack((left, -forward, up))
    local_world = world @ frame
    protected = set(body_features["joints"])
    if neck_point is not None:
        protected.add("neck")

    def fallback_neck(local_points, local_cranial):
        neck, detail = _bottleneck(
            local_world, faces, local_points["chest"], local_cranial, (0, 1)
        )
        head, head_detail = _head_transition(
            local_world, faces, neck, local_cranial, detail["radius"]
        )
        return neck, head, detail["radius"], {"neck": detail, "head": head_detail}

    refined, section_details = refine_anatomical_sections(
        local_world,
        faces,
        {name: p @ frame for name, p in points.items()},
        cranial_centre @ frame,
        protected=protected,
        neck_fallback=fallback_neck,
    )
    points = {name: np.asarray(p) @ frame.T for name, p in refined.items()}
    section_details["coordinate_system"] = "lateral X, posterior Y, up Z"
    section_details["frame_to_world"] = frame.tolist()
    local_refinement["articulated_sections"] = section_details
    cranial_column = section_details.get("cranial_column")
    cranial_origin = (
        np.asarray(cranial_column["center"]) @ frame.T
        if cranial_column is not None
        else cranial_centre
    )
    cranial_axis = (
        np.asarray(cranial_column["axis"]) @ frame.T
        if cranial_column is not None
        else up
    )
    points["head_top"] = _ray_exit(world, faces, cranial_origin, cranial_axis)
    for side in ("Left", "Right"):
        points[side + "_toe_tip"] = _ray_exit(
            world, faces, points[side + "_toe"], forward
        )
    try:
        from .joint_surface import JointSurface
    except ImportError:
        from joint_surface import JointSurface
    automatic = {
        name: p for name, p in points.items() if name != "neck" or neck_point is None
    }
    surface = JointSurface(vertices, triangles)
    corrected, surface_projection = surface.project_automatic_pivots(automatic)
    points.update({name: np.asarray(p) for name, p in corrected.items()})
    local_refinement["original_surface_projection"] = surface_projection
    symmetry = measure_surface_symmetry(vertices, triangles, left, points=points)
    support_surface = JointSurface(world, faces) if using_volume else None
    points, symmetry_projection = constrain_automatic_landmarks(
        points,
        symmetry,
        surface=surface,
        protected=("neck",) if neck_point is not None else (),
        support_surface=support_surface,
    )
    points = {name: np.asarray(p) for name, p in points.items()}
    local_refinement["body_symmetry"] = symmetry_projection
    try:
        from .pelvic_placement import place_pelvic_pivots
    except ImportError:
        from pelvic_placement import place_pelvic_pivots
    # Section axes fix the hip sockets laterally only; their embedded height
    # can lie below the crotch when the analysis volume fuses the thighs.
    points, pelvic_receipt = place_pelvic_pivots(
        points,
        vertices,
        triangles,
        frame=frame,
        symmetry=symmetry,
        surface=surface,
        support_surface=support_surface,
        protected=protected,
    )
    points = {name: np.asarray(p) for name, p in points.items()}
    local_refinement["pelvic_placement"] = pelvic_receipt
    # A public graph fork/path subdivision is not a measured proximal torso
    # articulation. Preserve the fitted coordinates and expose their authority
    # separately from source joints or explicitly supplied artist positions.
    local_refinement["torso_articulation"] = {
        key: {
            "method": "embedded_torso_articulation_prior",
            "public_template_point": source,
            "anatomical_feature_resolved": False,
            "position_changed": key in pelvic_receipt["moved"],
        }
        for key, source in (("spine", "back"), ("chest", "shoulders"))
    }
    diagnostics = {
        **native,
        "prepared_surface": prepared,
        "native_build": build,
        "measured_template_sections": section_receipt,
        "selected_template_name": templates[native["selected_template"]][0],
        "cranial_volume_centre": cranial_centre.tolist(),
        "local_anatomical_refinement": local_refinement,
        "wrist_placement": "source ball centre when uniquely associated; otherwise global draft; artist editable",
        "measured_surface_symmetry_p99": symmetry["distance_quantile"],
        "symmetry_enforced": symmetry_projection["applied"],
        "surface_symmetry": symmetry,
        "artist_neck_preserved": neck_point is not None,
        "placement_method": "anatomical surface -> medial spheres -> torso-rooted branch domains -> constrained global match -> continuous refinement",
        "appearance_accepted": False,
    }
    return {
        "points": {n: p.tolist() for n, p in points.items()},
        "diagnostics": diagnostics,
    }
