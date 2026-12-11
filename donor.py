# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
import bpy, numpy as np


def _neck_patch(arm, head, points, faces, lookup, keys):
    """Extend the body's open neck with complete, body-skinned rings from Rain's head."""
    seam_group = head.vertex_groups.get("NeckSeam")
    if seam_group is None:
        return None
    mesh = head.data
    mesh.calc_loop_triangles()
    head_points = np.array([head.matrix_world @ vertex.co for vertex in mesh.vertices])
    seam = np.array(
        [
            v.index
            for v in mesh.vertices
            if any(g.group == seam_group.index and g.weight > 0.5 for g in v.groups)
        ],
        dtype=int,
    )
    if len(seam) < 3:
        return None

    # Match only the donor's own authored garment-free body/head opening.
    sides = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    edges, counts = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    open_edges = edges[counts == 1]
    boundary = np.unique(open_edges)
    if len(boundary) < len(seam):
        return None
    distance = np.linalg.norm(head_points[seam, None] - points[boundary], axis=2)
    match = boundary[distance.argmin(axis=1)]
    joined = open_edges[np.isin(open_edges, match).all(axis=1)]
    if len(np.unique(match)) != len(seam) or len(joined) != len(seam):
        return None
    edge_length = np.median(
        np.linalg.norm(points[joined[:, 0]] - points[joined[:, 1]], axis=1)
    )
    if distance.min(axis=1).max() > 0.1 * edge_length:
        return None

    groups = [group.name for group in head.vertex_groups]
    weights = np.zeros((len(head_points), len(lookup)), dtype=np.float32)
    unsupported = np.zeros(len(head_points), dtype=bool)
    for v in mesh.vertices:
        for group in v.groups:
            name = groups[group.group]
            if name in lookup:
                weights[v.index, lookup[name]] = group.weight
            elif (
                group.weight > 1e-5
                and name in arm.data.bones
                and arm.data.bones[name].use_deform
            ):
                unsupported[v.index] = True

    neighbors = [set() for _ in head_points]
    for e in mesh.edges:
        a, b = e.vertices
        neighbors[a].add(b)
        neighbors[b].add(a)
    active = set(seam.tolist())
    visited = active.copy()
    neck = lookup["DEF-Neck"]
    previous_neck = float(weights[seam, neck].mean())
    while active:
        ring = set.union(*(neighbors[i] for i in active)) - visited
        if not ring:
            break
        ids = list(ring)
        neck_weight = float(weights[ids, neck].mean())
        # Stop before the jaw, face, or an incomplete/open neck strip.
        if (
            len(ring) != len(seam)
            or unsupported[ids].any()
            or weights[ids].sum(axis=1).min() < 0.9999
            or neck_weight <= previous_neck
        ):
            break
        visited.update(ring)
        active = ring
        previous_neck = neck_weight

    ids = np.array(sorted(visited - set(seam)), dtype=int)
    if not len(ids):
        return None
    mapping = np.full(len(head_points), -1, dtype=int)
    mapping[seam] = match
    mapping[ids] = np.arange(len(points), len(points) + len(ids))
    patch_faces = mapping[np.array([t.vertices[:] for t in mesh.loop_triangles])]
    patch_faces = patch_faces[(patch_faces >= 0).all(axis=1)]
    delta = np.zeros((len(keys), len(ids), 3), dtype=np.float32)
    head_keys = mesh.shape_keys.key_blocks if mesh.shape_keys else {}
    for i, body_key in enumerate(keys):
        key = head_keys.get(body_key.name)
        if key is None:
            continue
        group = head.vertex_groups.get(key.vertex_group) if key.vertex_group else None
        for j, idx in enumerate(ids):
            weight = (
                next(
                    (
                        g.weight
                        for g in mesh.vertices[idx].groups
                        if group and g.group == group.index
                    ),
                    0.0,
                )
                if key.vertex_group
                else 1.0
            )
            delta[i, j] = (
                head.matrix_world.to_3x3()
                @ (key.data[idx].co - key.relative_key.data[idx].co)
                * weight
            )
    return head_points[ids], patch_faces, weights[ids], delta


def extract(out, shapes):
    arm = bpy.data.objects["RIG-rain"]
    mesh = [
        bpy.data.objects["GEO-rain-" + n]
        for n in ("body", "head")
        if "GEO-rain-" + n in bpy.data.objects
    ]
    names = []
    pa = []
    mat = []
    lookup = {}

    def link(raw, name, parent=None):
        b = arm.data.bones["DEF-" + raw]
        pa.append(names.index(parent) if parent else -1)
        mat.append(np.array(arm.matrix_world @ b.matrix_local))
        lookup[b.name] = len(names)
        names.append(name)

    link("Pelvis", "Hips")
    link("Spine1", "Spine", "Hips")
    link("Spine2", "Spine2", "Spine")
    link("Spine3", "Chest", "Spine2")
    link("Neck", "Neck", "Chest")
    link("Head", "Head", "Neck")
    for side in [".L", ".R"]:

        def bone(raw, name, parent):
            link(
                raw + side,
                name + side,
                parent if parent in ("Hips", "Chest") else parent + side,
            )

        for raw, name, parent in [
            ("Clavicle", "Shoulder", "Chest"),
            ("Upperarm1", "UpperArm", "Shoulder"),
            ("Upperarm2", "UpperArm2", "UpperArm"),
            ("Forearm1", "LowerArm", "UpperArm2"),
            ("Forearm2", "LowerArm2", "LowerArm"),
            ("Hand", "Hand", "LowerArm2"),
            ("Thigh1", "UpperLeg", "Hips"),
            ("Thigh2", "UpperLeg2", "UpperLeg"),
            ("Shin1", "LowerLeg", "UpperLeg2"),
            ("Shin2", "LowerLeg2", "LowerLeg"),
            ("Foot", "Foot", "LowerLeg2"),
            ("Toe", "Toe", "Foot"),
        ]:
            bone(raw, name, parent)
        for dig in ["Index", "Middle", "Ring", "Pinky", "Thumb"]:
            base = "Little" if dig == "Pinky" else dig
            parent = "Hand"
            for i, part in enumerate(
                (["Palm"] if dig != "Thumb" else [])
                + ["Proximal", "Intermediate", "Distal"]
            ):
                n = base + " " + part
                bone(dig + str(i + 1), n, parent)
                parent = n
        for label, parent in [
            ("Shin_Bot", "LowerLeg"),
            ("Shin_Top", "LowerLeg"),
            ("ShinCap", "LowerLeg"),
            ("Thigh_Back", "UpperLeg"),
            ("Clavicle_Front", "Shoulder"),
            ("Upperarm_Top", "UpperArm"),
            ("Upperarm_Bot", "UpperArm"),
            ("Upperarm_Front", "UpperArm"),
            ("Thumb_1", "Hand"),
            ("Thumb_2", "Thumb Intermediate"),
            ("Thumb_3", "Index Palm"),
        ]:
            bone("COR-" + label, "COR-" + label, parent)
    mat = np.array(mat)
    mat[:, :3, :3] /= np.linalg.norm(mat[:, :3, :3], axis=1, keepdims=True)
    o = mesh[0]
    me = o.data
    me.calc_loop_triangles()
    points = np.array([o.matrix_world @ v.co for v in me.vertices])
    faces = np.array([list(t.vertices) for t in me.loop_triangles])
    weights = np.zeros((len(points), len(names)), np.float32)
    groups = [x.name for x in o.vertex_groups]
    keys = list(me.shape_keys.key_blocks)[1:] if shapes else []
    masks = {k.vertex_group: np.zeros(len(points), "f") for k in keys if k.vertex_group}
    for v in me.vertices:
        for g in v.groups:
            n = groups[g.group]
            if n in masks:
                masks[n][v.index] = g.weight
            if n in lookup:
                weights[v.index, lookup[n]] = g.weight
            elif n in arm.data.bones and arm.data.bones[n].use_deform and g.weight > 0:
                raise ValueError("Unknown deform group " + n)
    if weights.sum(1).min() < 0.99:
        raise ValueError("Incomplete donor skin")

    def coords(key):
        x = np.empty((len(points), 3), "f")
        key.data.foreach_get("co", x.ravel())
        return x

    delta = [
        (coords(k) - coords(k.relative_key))
        * (masks[k.vertex_group][:, None] if k.vertex_group else 1)
        for k in keys
    ]
    if len(mesh) > 1:
        patch = _neck_patch(arm, mesh[1], points, faces, lookup, keys)
        if patch is not None:
            extra_points, extra_faces, extra_weights, extra_delta = patch
            points = np.concatenate((points, extra_points))
            faces = np.concatenate((faces, extra_faces))
            weights = np.concatenate((weights, extra_weights))
            if shapes:
                delta = np.concatenate((delta, extra_delta), axis=1)
            print(
                "Donor neck continuation",
                len(extra_points),
                "vertices,",
                len(extra_faces),
                "triangles",
                flush=True,
            )
    ctrl = [
        ("FK-Spine", "Spine", "Hips"),
        ("FK-RibCage", "Spine2", "Spine"),
        ("FK-Chest", "Chest", "Spine2"),
    ]
    for side in [".L", ".R"]:
        for n, v, u in [
            ("MSTR-Clavicle", "Shoulder", "Chest"),
            ("FK-Upperarm", "UpperArm", "Shoulder"),
            ("FK-Forearm", "LowerArm", "UpperArm"),
            ("FK-Hand", "Hand", "LowerArm"),
            ("FK-Thigh", "UpperLeg", "Hips"),
            ("FK-Shin", "LowerLeg", "UpperLeg"),
            ("FK-Foot", "Foot", "LowerLeg"),
            ("FK-Toe", "Toe", "Foot"),
        ]:
            ctrl.append((n + side, v + side, u if u in ["Chest", "Hips"] else u + side))
        for f in ["Index", "Middle", "Pinky", "Ring", "Thumb"]:
            u = "Hand" + side
            for h, label in enumerate([" Proximal", " Intermediate", " Distal"]):
                v = ("Little" if f == "Pinky" else f) + label + side
                ctrl.append(("FK-" + f + str(h + 1) + side, v, u))
                u = v

    np.savez(
        out / "donor.npz",
        p=points,
        f=faces,
        w=weights,
        names=names,
        pa=pa,
        mat=mat,
        raw=list(lookup),
        ctrl=ctrl,
        keys=[k.name for k in keys] if shapes else [],
        mute=[k.mute for k in keys] if shapes else [],
        delta=delta if shapes else [],
    )
    return mesh
