# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Raise the unskinned target arms to the donor rest directions before registration."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from geometry import swing
from shoulder_cap import correct_raised_cap
from shoulder_position import locate_shoulders


def length(points):
    return np.linalg.norm(points, axis=-1)


def segment_distance(points, start, end):
    along = end - start
    t = np.clip((points - start) @ along / (along @ along), 0, 1)
    return length(points - (start + t[:, None] * along))


def rotation_field(left, right, edge_weight, initial, posed):
    # Per-vertex closest proper rotation of its deformed edge vectors.
    products = (posed[left] - posed[right])[:, :, None] * (
        initial[left] - initial[right]
    )[:, None, :]
    covariance = np.zeros((len(initial), 3, 3))
    np.add.at(covariance, left, edge_weight[:, None, None] * products)
    U, _, Vt = np.linalg.svd(covariance)
    U[np.linalg.det(U @ Vt) < 0, :, -1] *= -1
    return U @ Vt


def positive_laplacian(points, faces):
    tri = points[faces]
    twice_area = length(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    parts = []
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        cot = ((tri[:, a] - tri[:, k]) * (tri[:, b] - tri[:, k])).sum(1) / np.maximum(
            twice_area, 1e-14
        )
        parts.append(
            coo_matrix(
                (cot * 0.5, (faces[:, a], faces[:, b])), shape=(len(points),) * 2
            )
        )
    weights = sum(parts).tocsr()
    weights = weights + weights.T
    weights.data = np.maximum(weights.data, 1e-5)
    weights.setdiag(0)
    weights.eliminate_zeros()
    return weights


def match_cap_profiles(
    positions, faces, src, anchors, donor, target_matrices, names, report, fitted=None
):
    """Measure the axilla and match the donor profile on this specific lifted surface."""
    profiles = {}
    pivots, diagnostics = locate_shoulders(
        donor["p"],
        donor["f"],
        positions,
        faces,
        src,
        anchors,
        donor["mat"],
        target_matrices,
        names,
    )
    for side in fitted or {}:
        joint = "UpperArm" + (".L" if side == "Left" else ".R")
        if report[side]["adjusted"] and "target_axilla" in diagnostics[joint]:
            # A second lift turns about the fitted joint, which stays in place.
            pivots[joint] = np.array(report[side]["pivot"])
            target_matrices[names.index("LowerArm" + joint[-2:]), :3, 3] = report[
                side
            ]["raised_elbow"]
    for joint, pivot in pivots.items():
        side = "Left" if joint.endswith(".L") else "Right"
        if not report[side]["adjusted"]:
            continue
        info = diagnostics[joint]
        k, j = names.index(joint), names.index("LowerArm" + joint[-2:])
        source = (
            donor["p"],
            donor["f"],
            np.asarray(info["source_axilla"]),
            donor["mat"][k, :3, 3],
            donor["mat"][j, :3, 3],
            np.asarray(src["neck"]),
            info["source_radius"],
        )
        target = (
            positions,
            faces,
            np.asarray(info["target_axilla"]),
            pivot,
            target_matrices[j, :3, 3],
            anchors["neck"],
            info["target_radius"],
        )
        positions, cap = correct_raised_cap(
            target, source, report[side]["upper_swing_degrees"]
        )
        profiles[side] = cap
    return positions, profiles


def least_strain_lift(rest, faces, baseline, offset):
    """Select the lift with the least area-weighted corotational membrane energy."""
    affected = np.any(offset != 0, axis=1)
    local_faces = faces[np.any(affected[faces], axis=1)]
    if not len(local_faces):
        return 0.0
    tri = rest[local_faces]
    e, d = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = length(np.cross(e, d))
    ee, dd, ed = (e * e).sum(1), (d * d).sum(1), (e * d).sum(1)
    fixed, step = baseline[local_faces], offset[local_faces]
    initial_normal = np.cross(fixed[:, 1] - fixed[:, 0], fixed[:, 2] - fixed[:, 0])

    def energy(amount):
        tri = fixed + amount * step
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        normal = np.cross(a, b)
        if np.any((normal * initial_normal).sum(1) < 0):
            return np.inf
        # For the two in-plane singular values, trace = s1²+s2² and det = s1*s2.
        trace = (
            (a * a).sum(1) * dd + (b * b).sum(1) * ee - 2 * (a * b).sum(1) * ed
        ) / area**2
        det = length(normal) / area
        strain = trace + 2 - 2 * np.sqrt(np.maximum(trace + 2 * det, 0))
        return float(area @ np.maximum(strain, 0) / area.sum())

    result = minimize_scalar(energy, bounds=(0.0, 1.0), method="bounded")
    return min((0.0, result.x, 1.0), key=energy)


def canonicalize(points, faces, dst, src, donor, fitted=None):
    """Lift the distal arms with rigid handles and a biharmonic shoulder displacement."""
    positions = points.copy()
    anchors = {k: np.asarray(v, dtype=float).copy() for k, v in dst.items()}
    reference = {k: np.asarray(v) for k, v in src.items()}
    weights = positive_laplacian(points, faces)
    lap = diags(np.asarray(weights.sum(1)).ravel()) - weights
    tri = points[faces]
    area = length(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])) / 2
    mass = np.bincount(faces.ravel(), np.repeat(area / 3, 3), minlength=len(points))
    bending = (lap.T @ diags(1 / np.maximum(mass, 1e-12)) @ lap).tocsc()
    # A detected shoulder landmark is lateral to the humeral head on Rain.
    # Transfer the joint's offset from surrounding anatomical landmarks before
    # lifting the target arm. Rotating around the surface landmark drops the arm.
    landmark_names = [
        name
        for name in dst
        if name in src and "normal" not in name and "thumb_side" not in name
    ]
    source_markers = np.array([src[k] for k in landmark_names])
    scale = np.ptp(source_markers[:, 2])
    centre = source_markers.mean(0)
    predict_joint = RBFInterpolator(
        (source_markers - centre) / scale,
        np.array([dst[k] for k in landmark_names]),
        kernel="thin_plate_spline",
        smoothing=1e-5,
    )
    names = donor["names"].tolist()
    report = {}
    arcs = {}
    angular_positions = positions.copy()
    for side in ("Left", "Right"):
        prefix = side + "_"
        limb = [prefix + part for part in ("shoulder", "elbow", "wrist")]
        s, e, w = [anchors[k] for k in limb]
        rs, re, rw = [reference[k] for k in limb]
        bone_name = "UpperArm" + (".L" if side == "Left" else ".R")
        donor_pivot = donor["mat"][names.index(bone_name), :3, 3]
        pivot = predict_joint(((donor_pivot - centre) / scale)[None])[0]
        hinge = e
        if fitted and side in fitted:
            # The rig turns about its own joints. A second lift uses the joints
            # of the first fit, so the raised arm stays on the fitted skeleton.
            pivot = np.array(fitted[side]["pivot"])
            hinge = np.array(fitted[side]["elbow"])
        upper = swing(e - s, re - rs)
        lower = swing(upper @ (w - e), rw - re) @ upper
        delta = float(np.degrees(np.arccos(np.clip((np.trace(upper) - 1) / 2, -1, 1))))
        elbow_delta = float(
            np.degrees(np.arccos(np.clip((np.trace(lower) - 1) / 2, -1, 1)))
        )
        report[side] = {
            "upper_swing_degrees": delta,
            "forearm_swing_degrees": elbow_delta,
        }
        if max(delta, elbow_delta) < 1.0:
            report[side]["adjusted"] = False
            continue
        upper_length = length(e - s)
        side_width = abs(s[0] - anchors["neck"][0])
        joint_radius = min(0.55 * upper_length, 0.90 * side_width)
        near = length(points - pivot) < joint_radius
        # Cut at the shoulder. Each connected distal component must be assigned as
        # a whole so the chest cannot follow an arm hanging close to its surface.
        outside = np.flatnonzero(~near)
        count, labels = connected_components(
            weights[outside][:, outside], directed=False
        )
        limb_seeds = [
            anchors[k]
            for k in (prefix + "elbow", prefix + "wrist", prefix + "palm")
            if k in anchors
        ]
        limb_seeds.extend(
            v
            for k, v in anchors.items()
            if k.startswith(prefix)
            and any(n in k for n in ("index", "thumb", "middle", "ring", "little"))
            and "normal" not in k
            and "side" not in k
        )
        distal = np.zeros(len(points), bool)
        distal_index = cKDTree(points[outside])
        touched = set(labels[distal_index.query(limb_seeds)[1]])
        trunk_vertex = distal_index.query(anchors["pelvis"])[1]
        trunk = labels[trunk_vertex]
        if trunk in touched:
            raise ValueError(
                f"{side} arm and torso remain connected outside the shoulder. Check the geometry landmarks."
            )
        for component in range(count):
            members = outside[labels == component]
            if component in touched:
                distal[members] = True
            elif component != trunk and len(members):
                # Independent UV islands need the same transform as their neighbours.
                d = np.minimum(
                    segment_distance(points[members], s, e),
                    segment_distance(points[members], e, w),
                )
                if (
                    np.median(d) < 0.25 * upper_length
                    and np.median((points[members] - s) @ (e - s) / upper_length)
                    > 0.35 * upper_length
                ):
                    distal[members] = True
        if not distal.any() or not near.any():
            raise ValueError(f"No {side} shoulder transition on the primary surface")
        new_elbow = pivot + upper @ (hinge - pivot)
        upper_points = (points - pivot) @ upper.T + pivot
        lower_points = (points - hinge) @ lower.T + new_elbow
        along = (points - e) @ ((w - s) / length(w - s))
        blend = np.clip(0.5 + along / (0.36 * upper_length), 0, 1)
        blend = blend * blend * (3 - 2 * blend)
        positions[distal] = (
            (1 - blend[:, None]) * upper_points + blend[:, None] * lower_points
        )[distal]
        active = np.flatnonzero(near)
        # Preserve the medial torso and neck at the inside of the shoulder cut.
        mid = anchors["neck"][0]
        inner = abs(points[:, 0] - mid) < 0.32 * side_width
        active = active[~inner[active]]
        free = np.zeros(len(points), bool)
        free[active] = True
        # Solve for the change in position, keeping the target's sculpted surface
        # at zero motion and a smooth transition into the fixed torso and arm.
        fixed_motion = positions[~free] - points[~free]
        field = splu(bending[active][:, active].tocsc())
        positions[active] = points[active] + field.solve(
            -(bending[active][:, ~free] @ fixed_motion)
        )
        angular_positions[distal] = positions[distal]
        angular_positions[active] = positions[active]
        direction = (e - s) / upper_length
        bend = upper @ direction
        bend -= direction * np.dot(direction, bend)
        if length(bend) > 1e-8:
            # The outside cap follows a fraction of the arm rotation. The extended
            # underside keeps the displacement solution. Both use the same handles.
            rhs = -(bending[active][:, ~free] @ distal[~free].astype(float))
            fraction = np.clip(field.solve(rhs), 0, 1)
            radial = points[active] - pivot
            arc = pivot + Rotation.from_rotvec(
                fraction[:, None] * Rotation.from_matrix(upper).as_rotvec()
            ).apply(radial)
            radius = np.median(length(radial - (radial @ direction)[:, None] * direction))
            height = radial @ (bend / length(bend))
            cap = np.clip(0.5 + height / max(radius, 1e-12), 0, 1)
            cap = cap * cap * (3 - 2 * cap)
            arcs[side] = active, (1 - cap[:, None]) * (positions[active] - arc)
            angular_positions[active] = arc
        for name in anchors:
            if not name.startswith(prefix):
                continue
            part = name[len(prefix) :]
            if part == "shoulder":
                anchors[name] = pivot + upper @ (s - pivot)
            elif part == "elbow":
                anchors[name] = pivot + upper @ (e - pivot)
            elif part in ("palm", "wrist") or any(
                word in part
                for word in ("thumb", "index", "middle", "ring", "little", "palm")
            ):
                anchors[name] = lower @ (anchors[name] - hinge) + new_elbow
        report[side].update(
            adjusted=True,
            pivot=pivot.tolist(),
            elbow_pivot=hinge.tolist(),
            raised_elbow=new_elbow.tolist(),
            upper_rotation=upper.tolist(),
            forearm_rotation=lower.tolist(),
            shoulder_vertices=len(active),
            arm_vertices=int(distal.sum()),
            method="biharmonic_displacement",
        )
    if any(info["adjusted"] for info in report.values()):
        # The lifted surface now provides measurable axillary folds. Match the
        # upper contours in this common pose before solving any skin weights.
        predict_t = RBFInterpolator(
            source_markers,
            np.array([anchors[k] for k in landmark_names]),
            kernel="thin_plate_spline",
            smoothing=0.00015,
        )
        target_matrices = donor["mat"].copy()
        target_matrices[:, :3, 3] = predict_t(donor["mat"][:, :3, 3])
        positions, baseline_profiles = match_cap_profiles(
            positions, faces, src, anchors, donor, target_matrices, names, report, fitted
        )
        for side, profile in baseline_profiles.items():
            report[side]["shoulder_profile"] = profile
        if arcs:
            arc_surface, arc_profiles = match_cap_profiles(
                angular_positions,
                faces,
                src,
                anchors,
                donor,
                target_matrices,
                names,
                report,
                fitted,
            )
            for indices, underside_offset in arcs.values():
                arc_surface[indices] += underside_offset
            difference = arc_surface - positions
            for side in arcs:
                lateral = points[:, 0] - anchors["neck"][0]
                mask = lateral > 0 if side == "Left" else lateral < 0
                offset = np.where(mask[:, None], difference, 0)
                amount = least_strain_lift(points, faces, positions, offset)
                positions += amount * offset
                report[side]["rotation_blend"] = amount
                report[side]["method"] = "strain_minimized_shoulder_lift"
                if side in arc_profiles:
                    report[side]["rotation_profile"] = arc_profiles[side]
    left, right = weights.nonzero()
    ew = np.asarray(weights[left, right]).ravel()
    rotations = rotation_field(left, right, ew, points, positions)
    return positions, rotations, anchors, report


def run(out):
    target = dict(np.load(out / "target.npz"))
    ids = target["idx"]
    xyz = target["p"]
    unique, first, inv = np.unique(
        xyz[ids].round(6), axis=0, return_index=True, return_inverse=True
    )
    unique = xyz[ids[first]].astype(float)
    faces = inv[np.searchsorted(ids, target["f"])]
    areas = length(
        np.cross(
            unique[faces[:, 1]] - unique[faces[:, 0]],
            unique[faces[:, 2]] - unique[faces[:, 0]],
        )
    )
    read = lambda name: json.loads((out / name).read_text())
    posed, rotation, marks, report = canonicalize(
        unique,
        faces[areas > 1e-14],
        read("target.json"),
        read("source.json"),
        np.load(out / "donor.npz"),
        read("pivots.json") if (out / "pivots.json").exists() else None,
    )
    _, nearest = cKDTree(unique).query(xyz)
    nearest[ids] = inv
    target["p"] = (
        np.einsum("nij,nj->ni", rotation[nearest], xyz - unique[nearest])
        + posed[nearest]
    ).astype(xyz.dtype)
    np.savez(out / "rest_transform.npz", rotation=rotation[nearest].astype("f"))
    np.savez(out / "target.npz", **target)
    (out / "target.json").write_text(
        json.dumps({k: v.tolist() for k, v in marks.items()})
    )
    (out / "rest_pose.json").write_text(json.dumps(report, indent=2))
    print("Target rest pose", json.dumps(report), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[-1]))
