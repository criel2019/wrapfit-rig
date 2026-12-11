# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Construct a new rig in Blender, measure it, and export evaluated animation."""

from pathlib import Path
import sys, json, math
import bpy, numpy as np
from mathutils import Matrix, Vector, Quaternion

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live import attach

out = Path(sys.argv[-1])
cfg = json.loads((out / "config.json").read_text())


def load(n):
    return dict(np.load(out / (n + ".npz")))


h, t, r = map(load, ("donor", "target", "rig"))
bn = h["names"].tolist()
bi = bn.index
parents = h["pa"]
mat = r["mat"]
pos = mat[:, :3, 3]
prefix = str(h["prefix"]) if "prefix" in h else "Rain_"
credit = (
    str(h["credit"])
    if "credit" in h
    else "Rain Rig (CC) Blender Foundation | studio.blender.org | CC BY 4.0 | https://studio.blender.org/characters/rain/v4/ | Adapted body rig and skinning via WrapFit"
)
report = json.loads((out / "report.json").read_text())
lift = report["target_rest_pose"]
# The lift turned the arm about its own pivots and the rig turns about the
# fitted joints. Carry the joints below each shoulder by the difference, so the
# restored arm keeps the skeleton that was fitted to it. The shoulder joint stays.
for side, suffix in (("Left", ".L"), ("Right", ".R")):
    if not lift[side].get("adjusted"):
        continue
    upper = np.array(lift[side]["upper_rotation"])
    lower = np.array(lift[side]["forearm_rotation"])
    shoulder, elbow = bi("UpperArm" + suffix), bi("LowerArm" + suffix)
    first = (np.eye(3) - upper) @ (pos[shoulder] - np.array(lift[side]["pivot"]))
    moved_elbow = pos[elbow] + first
    second = (
        moved_elbow
        - np.array(lift[side]["raised_elbow"])
        + lower
        @ (
            np.array(lift[side]["elbow_pivot"])
            - pos[shoulder]
            - upper.T @ (moved_elbow - pos[shoulder])
        )
    )
    for k in range(len(bn)):
        j, shift = parents[k], None
        while j > 0 and shift is None:
            shift = second if j == elbow else first if j == shoulder else None
            j = parents[j]
        if shift is not None:
            pos[k] += shift
objects = [bpy.data.objects[name] for name in t["objects"]]
body = objects[0]
sc = bpy.context.scene
sc.render.fps = 30
sc.frame_start = 0
sc.frame_set(0)
data = bpy.data.armatures.new("WrapFit")
arm = bpy.data.objects.new("WrapFit", data)
sc.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
arm.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
active = [
    (k, n) for k, n in enumerate(bn) if cfg["helpers"] or not n.startswith("COR-")
]
for k, n in active:
    bone = data.edit_bones.new(n)
    if k:
        bone.parent = data.edit_bones[bn[parents[k]]]
    children = [
        j for j, name in active if parents[j] == k and not name.startswith("COR-")
    ]
    length = (
        np.linalg.norm(pos[children[0]] - pos[k])
        if children
        else np.ptp(pos[:, 2]) * 0.018
    )
    bone.tail = (0, max(0.001, length), 0)
    bone.matrix = Matrix(mat[k])
bpy.ops.object.mode_set(mode="OBJECT")
arm.data.display_type = "STICK"
offset = 0
for o, count in zip(objects, t["counts"]):
    if len(o.data.vertices) != count:
        raise ValueError("Geometry changed during staging")
    weights = r["weights"][offset : offset + count]
    offset += count
    for k, n in active:
        idx = np.flatnonzero(weights[:, k] > 0)
        if not len(idx):
            continue
        group = o.vertex_groups.new(name=n)
        rigid = idx[weights[idx, k] == 1]
        if len(rigid):
            group.add(rigid.tolist(), 1.0, "REPLACE")
        for i in idx[weights[idx, k] != 1]:
            group.add([int(i)], float(weights[i, k]), "REPLACE")
    mod = o.modifiers.new("WrapFit", "ARMATURE")
    mod.object = arm
    o.parent = arm
if cfg["shape_keys"] and len(h["keys"]):
    if not body.data.shape_keys:
        body.shape_key_add(name="Basis")
    keys = body.data.shape_keys.key_blocks
    coords = np.empty((len(body.data.vertices), 3), "f")
    keys[0].data.foreach_get("co", coords.ravel())
    for k, delta in zip(h["keys"], r["morph"]):
        if prefix + k in keys:
            raise ValueError("Existing corrective: " + k)
        key = body.shape_key_add(name=prefix + k, from_mix=False)
        key.value = 0.0
        changed = coords.copy()
        changed[t["idx"]] += delta
        key.data.foreach_set("co", changed.ravel())
bpy.context.view_layer.update()


def sample():
    bpy.context.view_layer.update()
    obj = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    p = np.empty((len(obj.data.vertices), 3), "f")
    obj.data.vertices.foreach_get("co", p.ravel())
    return p[t["idx"]]


before = sample()
control_names = (
    {driven for _, driven, _ in h["ctrl"].tolist()} if len(h["ctrl"]) else set()
)
roll_sides = [
    side
    for side in (".L", ".R")
    if cfg["helpers"]
    and ("UpperArm2" + side) in bn
    and ("UpperArm" + side) in control_names
]
if cfg["motion"]:
    with np.load(cfg["motion"], allow_pickle=False) as clip:
        rows = clip["names"].tolist()
        missing = [n for n in bn if n not in rows]
        if missing:
            raise ValueError("Motion clip missing bones: " + ", ".join(missing[:5]))
        root = clip["translation"]
        rot = clip["rotation"][:, [rows.index(n) for n in bn]]
        sc.render.fps = int(clip["fps"])
    if (
        not np.isfinite(rot).all()
        or not np.isfinite(root).all()
        or root.shape != (len(rot), 3)
        or not len(rot)
    ):
        raise ValueError("Invalid clip")
    # Independent split rotations are already authored skin data. Preserve
    # them exactly. A duplicated upper-arm channel supplies a single FK input.
    roll_sides = [
        side
        for side in roll_sides
        if np.allclose(
            rot[:, bi("UpperArm" + side)],
            rot[:, bi("UpperArm2" + side)],
            rtol=0.0,
            atol=1e-6,
        )
    ]
skin = arm
has_helpers = cfg["helpers"] and any(n.startswith("COR-") for n in bn)
has_keys = cfg["shape_keys"] and bool(len(h["keys"]))
if has_helpers or has_keys or roll_sides:
    report["bind_offset"], skin = attach(
        sc, arm, body, h, r["cal"], pos, cfg, roll_sides
    )
    if skin != arm:
        for obj in objects:
            obj.parent = skin
            obj.modifiers["WrapFit"].object = skin
        bpy.context.view_layer.update()
    for text in bpy.data.texts:
        text.use_module = False
report["native_upper_arm_roll"] = roll_sides
after = sample()


def values():
    return (
        {
            k.name: float(k.value)
            for k in body.data.shape_keys.key_blocks
            if k.name.startswith(prefix) and not k.mute
        }
        if cfg["shape_keys"] and body.data.shape_keys
        else {}
    )


report["neutral_by_joint_mm"] = {}
for stem in ("UpperArm", "LowerLeg", "UpperLeg", "LowerArm"):
    for side in (".L", ".R"):
        k = bi(stem + side)
        roi = np.linalg.norm(before - pos[k], axis=1) < np.ptp(pos[:, 2]) * 0.065
        if roi.any():
            report["neutral_by_joint_mm"][stem + side] = float(
                np.linalg.norm(after[roi] - before[roi], axis=1).max() * 1000
            )
report["neutral_mm"] = float(np.linalg.norm(after - before, axis=1).max() * 1000)
report["bones"] = len(data.bones)
report["correctives"] = len(r["morph"])
print(
    "Neutral",
    report["neutral_mm"],
    {k: v for k, v in values().items() if abs(v) > 0.00001},
    flush=True,
)
if report["neutral_mm"] > 0.1 or not np.isfinite(after).all():
    raise ValueError("Neutral correction exceeds 0.1 mm")

# Hold the finished rig at the input arm pose, with helpers and corrective
# drivers live, and solve each vertex back through its own blended skin matrix.
# The raised surface stays the bind shape, so the level and lifted poses keep
# the fitted shoulder. With correctives enabled the solved difference becomes
# one key per arm, driven by how far that arm has swung from the bind direction
# to the input direction, and the rig reproduces the input surface at the input
# pose. Without correctives nothing can hold that difference: baking it into the
# bind shape would bend every other pose, so the input pose is only as close as
# the skinning gets and the residual is reported. Existing shape keys follow
# with each vertex's linear part.
report["input_shape"] = {"restored": False}
if any(lift[side].get("adjusted") for side in ("Left", "Right")):
    turn = np.tile(np.eye(3), (len(bn), 1, 1))
    sides = {".L": "Left", ".R": "Right"}
    swing = {}
    for side, suffix in (("Left", ".L"), ("Right", ".R")):
        if not lift[side].get("adjusted"):
            continue
        upper = np.array(lift[side]["upper_rotation"]).T
        lower = np.array(lift[side]["forearm_rotation"]).T
        chain = {bi("UpperArm" + suffix): upper, bi("LowerArm" + suffix): lower}
        for k, n in active:
            j = k
            while j and j not in chain:
                j = parents[j]
            if j in chain:
                turn[k] = chain[j]
    for k, n in active:
        if n.startswith("COR-"):
            continue
        pb = arm.pose.bones[n]
        basis = np.array(pb.bone.matrix_local)[:3, :3]
        local = basis.T @ (turn[parents[k]].T @ turn[k] if k else turn[k]) @ basis
        pb.rotation_quaternion = Matrix(local).to_quaternion()
        if n[:-2] == "UpperArm" and lift[sides[n[-2:]]].get("adjusted"):
            if cfg["shape_keys"] and local[1, 1] < np.cos(np.radians(1)):
                swing[n[-2:]] = local[:, 1]
    bpy.context.view_layer.update()
    held = bpy.context.evaluated_depsgraph_get()
    posed = skin.evaluated_get(held).pose.bones
    column = [k for k, n in active if n in posed]
    carry = np.array(
        [
            np.array(posed[bn[k]].matrix)
            @ np.linalg.inv(np.array(skin.data.bones[bn[k]].matrix_local))
            for k in column
        ]
    )
    weight = values()
    source = np.load(out / "input.npz")["p"]
    spin = np.load(out / "rest_transform.npz")["rotation"]
    offset = 0
    moved = []
    wanted = []
    for o, count in zip(objects, t["counts"]):
        block = slice(offset, offset + count)
        offset += count
        share = r["weights"][block][:, column].astype(float)
        total = share.sum(1, keepdims=True)
        blend = np.einsum("nj,jab->nab", share / np.where(total > 0, total, 1), carry)
        blend[total[:, 0] == 0] = np.eye(4)
        inverse = np.linalg.inv(blend)
        raised = np.empty((count, 3), "f")
        o.data.vertices.foreach_get("co", raised.ravel())
        blocks = o.data.shape_keys.key_blocks if o.data.shape_keys else []
        shapes = {}
        for block_key in blocks:
            shapes[block_key.name] = np.empty((count, 3), "f")
            block_key.data.foreach_get("co", shapes[block_key.name].ravel())
        shift = sum(
            (weight[name] * (shapes[name] - raised) for name in weight if o == body),
            np.zeros((count, 3)),
        )
        bind = (
            np.einsum("nab,nb->na", inverse[:, :3, :3], source[block])
            + inverse[:, :3, 3]
            - shift
        )
        linear = inverse[:, :3, :3] @ spin[block].transpose(0, 2, 1)
        # The target's own keys that are on by default stay part of its shape.
        wanted.append(source[block].astype(float))
        for block_key in blocks:
            delta = shapes[block_key.name] - raised
            if not block_key.name.startswith(prefix):
                if block_key != blocks[0] and not block_key.mute:
                    wanted[-1] += block_key.value * np.einsum(
                        "nji,nj->ni", spin[block], delta
                    )
                delta = np.einsum("nij,nj->ni", linear, delta)
            block_key.data.foreach_set(
                "co", (raised + delta).astype("f").ravel()
            )
        change = bind - raised
        if swing and np.abs(change).max() > 1e-7:
            if not o.data.shape_keys:
                o.shape_key_add(name="Basis")
            # Each arm owns its half; the halves cross over inside the neck.
            band = 0.5 * abs(arm.data.bones["UpperArm.L"].head_local[0])
            left = np.clip(0.5 + raised[:, 0] / (2 * band), 0, 1)
            if len(swing) == 1:
                left[:] = ".L" in swing
            for suffix, aim in swing.items():
                part = left if suffix == ".L" else 1 - left
                shape = o.shape_key_add(name=prefix + "InputPose" + suffix, from_mix=False)
                shape.value = 0.0
                shape.slider_min, shape.slider_max = 0.0, 1.0
                report["correctives"] += 1
                shape.data.foreach_set(
                    "co", (raised + change * part[:, None]).astype("f").ravel()
                )
                driver = shape.driver_add("value").driver
                driver.type = "SCRIPTED"
                for axis in "WXYZ":
                    var = driver.variables.new()
                    var.name = axis.lower()
                    var.type = "TRANSFORMS"
                    var.targets[0].id = arm
                    var.targets[0].bone_target = "UpperArm" + suffix
                    var.targets[0].transform_type = "ROT_" + axis
                    var.targets[0].rotation_mode = "QUATERNION"
                    var.targets[0].transform_space = "LOCAL_SPACE"
                # Direction of the bone axis under the pose rotation, measured
                # against the input direction; 0 at bind, 1 at the input pose.
                driver.expression = (
                    "max(0,1-acos(max(-1,min(1,2*(x*y-w*z)*%.9f+(1-2*(x*x+z*z))*%.9f"
                    "+2*(y*z+w*x)*%.9f)))/%.9f)"
                    % (aim[0], aim[1], aim[2], np.arccos(aim[1]))
                )
        o.data.update()
        # Authored normals describe the input shape. Carry them to the new bind
        # shape with each vertex's own rotation, then by the turn of the welded
        # surface normal, so seams and intended hard edges survive the change.
        final = raised
        if o.data.has_custom_normals and np.abs(final - source[block]).max() > 1e-6:
            mesh = o.data
            corners = np.empty(len(mesh.loops), "i")
            mesh.loops.foreach_get("vertex_index", corners)
            mesh.calc_loop_triangles()
            tri = np.empty((len(mesh.loop_triangles), 3), "i")
            mesh.loop_triangles.foreach_get("vertices", tri.ravel())
            mesh.vertices.foreach_set("co", source[block].astype("f").ravel())
            mesh.update()
            authored = np.empty((len(mesh.loops), 3), "f")
            mesh.corner_normals.foreach_get("vector", authored.ravel())
            authored = authored.astype(float)
            mesh.vertices.foreach_set("co", np.asarray(final, "f").ravel())
            mesh.update()
            _, same = np.unique(source[block].round(6), axis=0, return_inverse=True)
            same = same.ravel()

            def welded(points):
                face = np.cross(
                    points[tri[:, 1]] - points[tri[:, 0]],
                    points[tri[:, 2]] - points[tri[:, 0]],
                )
                total = np.zeros((same.max() + 1, 3))
                for corner in range(3):
                    np.add.at(total, same[tri[:, corner]], face)
                size = np.linalg.norm(total, axis=1, keepdims=True)
                return (total / np.where(size > 0, size, 1))[same]

            carried = spin[block]
            before = np.einsum(
                "nij,nj->ni", carried, welded(source[block].astype(float))
            )
            before /= np.maximum(np.linalg.norm(before, axis=1, keepdims=True), 1e-12)
            after = welded(np.asarray(final, float))
            axis = np.cross(before, after)[corners]
            cosine = np.einsum("ni,ni->n", before, after)[corners, None]
            normal = np.einsum("nij,nj->ni", carried[corners], authored)
            side = np.cross(axis, normal)
            normal = normal + side + np.cross(axis, side) / np.maximum(1 + cosine, 1e-6)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
            # Where the faces round a vertex turned by different amounts, the
            # surface itself changed shape there. Once that change is as large as
            # the authored offset from the surface, the offset describes a fold
            # that is gone: fade it out.
            def facets(points):
                face = np.cross(
                    points[tri[:, 1]] - points[tri[:, 0]],
                    points[tri[:, 2]] - points[tri[:, 0]],
                )
                return face / np.maximum(
                    np.linalg.norm(face, axis=1, keepdims=True), 1e-12
                )

            old, new = facets(source[block].astype(float)), facets(np.asarray(final, float))
            groups = same.max() + 1
            total, count = np.zeros((groups, 3)), np.zeros(groups)
            turns = []
            for corner in range(3):
                member = tri[:, corner]
                turn = np.cross(np.einsum("nij,nj->ni", carried[member], old), new)
                turns.append(turn)
                np.add.at(total, same[member], turn)
                np.add.at(count, same[member], 1)
            mean = total / np.maximum(count, 1)[:, None]
            spread = np.zeros(groups)
            for corner in range(3):
                member = same[tri[:, corner]]
                np.maximum.at(
                    spread, member, np.linalg.norm(turns[corner] - mean[member], axis=1)
                )
            authored = normal - after[corners]
            keep = 1 - spread[same][corners, None] / np.maximum(
                np.linalg.norm(authored, axis=1, keepdims=True), 1e-12
            )
            normal = after[corners] + np.clip(keep, 0, 1) * authored
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
            mesh.normals_split_custom_set(normal.tolist())
            mesh.update()
        moved.append(np.linalg.norm(bind - raised, axis=1) * 1000)
    bpy.context.view_layer.update()
    held = bpy.context.evaluated_depsgraph_get()
    worst = 0.0
    for o, count, want in zip(objects, t["counts"], wanted):
        got = np.empty((count, 3), "f")
        o.evaluated_get(held).data.vertices.foreach_get("co", got.ravel())
        worst = max(worst, float(np.linalg.norm(got - want, axis=1).max()))
    moved = np.concatenate(moved)
    report["input_shape"] = {
        "restored": bool(cfg["shape_keys"]),
        "as_keys": sorted(prefix + "InputPose" + k for k in swing),
        "residual_mm": worst * 1000,
        "bind_change_mm_p50_p95_max": [
            float(np.median(moved)),
            float(np.percentile(moved, 95)),
            float(moved.max()),
        ],
    }
    print("Input shape", report["input_shape"], flush=True)
    for k, n in active:
        if not n.startswith("COR-"):
            arm.pose.bones[n].rotation_quaternion = Quaternion()
    after = sample()


def key(pb, frame):
    pb.keyframe_insert("rotation_quaternion", frame=frame, group=pb.name)
    if not pb.parent:
        pb.keyframe_insert("location", frame=frame, group=pb.name)


if cfg["motion"]:
    world = rot @ r["cal"].transpose(0, 2, 1)
    for k, n in active:
        if n.startswith("COR-"):
            continue
        pb = arm.pose.bones[n]
        basis = np.array(pb.bone.matrix_local)[:3, :3]
        local = (
            basis.T
            @ (
                world[:, parents[k]].transpose(0, 2, 1) @ world[:, k]
                if k
                else world[:, k]
            )
            @ basis
        )
        last = Quaternion()
        for j, row in enumerate(local):
            q = Matrix(row).to_quaternion()
            q.make_compatible(last)
            last = q.copy()
            pb.rotation_quaternion = q
            if not k:
                pb.location = basis.T @ root[j]
            key(pb, j)
    sc.frame_end = len(rot) - 1
else:
    # A short pose check in world-aligned bind axes. The action is removable.
    sc.frame_end = 60
    for n, axis, degrees in [
        ("UpperArm.L", "Y", -45),
        ("LowerArm.L", "Z", -90),
        ("UpperLeg.L", "X", -65),
        ("LowerLeg.L", "X", 100),
    ]:
        pb = arm.pose.bones[n]
        basis = pb.bone.matrix_local.to_3x3()
        for frame, amount in [(0, 0), (30, 1), (60, 0)]:
            pb.rotation_quaternion = (
                basis.inverted()
                @ Matrix.Rotation(math.radians(degrees * amount), 3, axis)
                @ basis
            ).to_quaternion()
            key(pb, frame)
sc.frame_set(0)
for ob in list(bpy.context.selected_objects):
    ob.select_set(False)
for ob in objects + [arm]:
    ob.select_set(True)
bpy.context.view_layer.objects.active = arm
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            sp = area.spaces.active
            sp.region_3d.view_distance = np.ptp(pos[:, 2]) * 2
            sp.region_3d.view_location = Vector(pos[0])
            sp.clip_start = 0.005
            sp.overlay.show_extras = False
            sp.overlay.show_bones = False
            sp.overlay.show_relationship_lines = False
bpy.data.texts.new("WrapFit - READ ME").write(
    credit
    + "\nPose the WrapFit armature. Clear its action and reset transforms for the bind pose. Helpers and corrective drivers use a hidden reference rig if enabled. No collision simulation."
)
sc["attribution"] = credit
bpy.ops.wm.save_as_mainfile(filepath=str(out / "rig.blend"), compress=True)
# Collect evaluated morph channels in the exact order used by the exporter.
samples = []
report["frames"] = sc.frame_end + 1
for frame in range(sc.frame_end + 1):
    sc.frame_set(frame)
    samples.append(values())
    if frame in {0, sc.frame_end // 2, sc.frame_end}:
        print(
            "Pose",
            frame,
            round(float(np.max(np.linalg.norm(sample() - after, axis=1))), 5),
            flush=True,
        )
if (
    cfg["shape_keys"]
    and body.data.shape_keys
    and body.data.shape_keys.animation_data
):
    ad = body.data.shape_keys.animation_data
    if any(not f.driver.is_valid for f in ad.drivers):
        raise ValueError("Invalid corrective drivers")
    report["drivers"] = len(ad.drivers)
    vals = [abs(v) for row in samples for v in row.values()]
    report["peak_shape_weight"] = max(vals) if vals else 0.0
    if not cfg["motion"] and prefix == "Rain_" and report["peak_shape_weight"] < 0.001:
        raise ValueError("No active correctives")
sc.frame_set(0)
if not cfg.get("glb", True):
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("Saved without GLB", flush=True)
    sys.exit(0)
# Some importers infer slider limits from frame zero. Encode signed weights
# with an affine change of basis, leaving the saved live .blend untouched.
# B + w*d == (B + lo*d) + ((w-lo)/span)*(span*d).
if cfg["shape_keys"] and body.data.shape_keys:
    blocks = body.data.shape_keys.key_blocks

    def coordinates(key):
        a = np.empty((len(key.data), 3), dtype=np.float32)
        key.data.foreach_get("co", a.ravel())
        return a

    basis = coordinates(blocks[0])
    shift = np.zeros_like(basis)
    ranges = {}
    for k in blocks:
        if not k.name.startswith(prefix):
            continue
        if k.mute:
            k.driver_remove("value")
            k.value = 0.0
            k.mute = False
            continue
        track = np.array([row[k.name] for row in samples])
        lo = min(0.0, float(track.min()))
        span = max(1.0, float(track.max()) - lo)
        if lo >= -1e-7 and span <= 1.0000001:
            continue
        ranges[k.name] = [lo, span]
        shift += lo * (coordinates(k) - basis)
        k.driver_remove("value")
        k.slider_min = 0.0
        k.slider_max = 1.0
        for i, w in enumerate(track):
            k.value = float((w - lo) / span)
            k.keyframe_insert("value", frame=i)
    if ranges:
        for k in blocks:
            points = coordinates(k)
            if k.name in ranges:
                points = basis + (points - basis) * ranges[k.name][1]
            k.data.foreach_set("co", (points + shift).ravel())
        body.data.update()
        sc.frame_set(0)
    report["glb_weight_ranges"] = ranges
    bpy.context.view_layer.update()
print("Exporting", flush=True)
if skin != arm:
    arm.select_set(False)
    # The live scene on disk keeps WrapFit as the interactive controller.
    # Preserve the exported armature name as well as all joint names.
    arm.name = "WrapFit controls"
    skin.name = "WrapFit"
    skin.hide_set(False)
    skin.select_set(True)
    bpy.context.view_layer.objects.active = skin
bpy.ops.export_scene.gltf(
    filepath=str(out / "rig.glb"),
    export_format="GLB",
    use_selection=True,
    export_animations=True,
    export_animation_mode="SCENE",
    export_frame_range=True,
    export_force_sampling=True,
    export_all_influences=True,
    export_skins=True,
    export_morph=True,
    export_morph_normal=False,
    export_morph_tangent=False,
    export_copyright=credit,
)
from verify import check

report["export"] = check(out / "rig.glb", samples, report, bn, prefix=prefix)
(out / "report.json").write_text(json.dumps(report, indent=2))
print("Verified", report["export"], flush=True)
