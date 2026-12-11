# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
import json, re
import bpy, numpy as np
from mathutils import Matrix, Vector


def _deform_only_constraint(c, r, deform_names):
    """True when every target of constraint c points to a deform bone on r."""
    if hasattr(c, "targets"):
        for t in c.targets:
            if t.target != r or (t.subtarget and t.subtarget not in deform_names):
                return False
        return True
    target = getattr(c, "target", None)
    if target is None:
        return True
    if target != r:
        return False
    sub = getattr(c, "subtarget", "")
    return not sub or sub in deform_names


def _deform_only_driver(fc, r, deform_names):
    for var in fc.driver.variables:
        for t in var.targets:
            if t.id not in (r, r.data):
                return False
            if t.bone_target and t.bone_target not in deform_names:
                return False
            m = re.search(r'pose\.bones\["([^"]+)"\]', t.data_path or "")
            if m and m.group(1) not in deform_names:
                return False
    return True


def _segment_pair(parent_name, helper_name, bn, is_rain):
    if is_rain:
        side = helper_name[-2:]
        a1, a2 = (
            ("UpperLeg", "LowerLeg")
            if "Thigh" in helper_name or "Shin_Top" in helper_name
            else ("LowerLeg", "Foot")
            if "Shin" in helper_name
            else ("UpperArm", "LowerArm")
            if "Upperarm" in helper_name or "Clavicle" in helper_name
            else ("Hand", "Middle Proximal")
        )
        return a1 + side, a2 + side
    side = parent_name[-2:] if parent_name.endswith((".L", ".R")) else ""
    stem = parent_name[:-2] if side else parent_name
    table = {
        "UpperLeg": ("UpperLeg", "LowerLeg"),
        "UpperLeg2": ("UpperLeg", "LowerLeg"),
        "LowerLeg": ("LowerLeg", "Foot"),
        "LowerLeg2": ("LowerLeg", "Foot"),
        "Foot": ("LowerLeg", "Foot"),
        "Toe": ("LowerLeg", "Foot"),
        "Shoulder": ("UpperArm", "LowerArm"),
        "UpperArm": ("UpperArm", "LowerArm"),
        "UpperArm2": ("UpperArm", "LowerArm"),
        "LowerArm": ("LowerArm", "Hand"),
        "LowerArm2": ("LowerArm", "Hand"),
    }
    if side and stem in table:
        a1, a2 = table[stem]
        return a1 + side, a2 + side
    if side and (stem == "Hand" or " " in stem):
        if ("Middle Proximal" + side) in bn:
            return "Hand" + side, "Middle Proximal" + side
        return "LowerArm" + side, "Hand" + side
    return "Hips", "Head"


def attach(sc, arm, o, h, cal, baseP, cfg, roll_sides):
    src_blend = cfg.get("source_blend") or cfg.get("source") or cfg["rain"]
    src_arm = str(h["src_arm"]) if "src_arm" in h else "RIG-rain"
    src_ctrl_arm = str(h["src_ctrl_arm"]) if "src_ctrl_arm" in h else src_arm
    src_driver_col = str(h["src_driver_col"]) if "src_driver_col" in h else ""
    src_body = str(h["src_body"]) if "src_body" in h else "GEO-rain-body"
    prefix = str(h["prefix"]) if "prefix" in h else "Rain_"
    is_rain = prefix == "Rain_"
    bn = h["names"].tolist()
    bi = bn.index
    B = h["mat"]
    s = o.data.shape_keys
    need_body = bool(cfg["shape_keys"] and len(h["keys"]))
    collection = bpy.data.collections.new(prefix.rstrip("_") + " | Corrective drivers")
    sc.collection.children.link(collection)
    chained = bool(src_driver_col)
    if chained:
        with bpy.data.libraries.load(src_blend, link=False) as (src, dst):
            dst.collections = [src_driver_col]
            dst.objects = [src_ctrl_arm] + ([src_body] if need_body else [])
        driver_col = dst.collections[0]
        ctrl_arm = dst.objects[0]
        ref = dst.objects[1] if need_body else None
        collection.children.link(driver_col)
        if ctrl_arm.name not in collection.all_objects:
            collection.objects.link(ctrl_arm)
        r = next(
            (
                ob
                for ob in driver_col.all_objects
                if ob.type == "ARMATURE" and ob.name.split(".")[0] == src_arm
            ),
            ctrl_arm,
        )
        for ob in list(driver_col.all_objects) + [ctrl_arm]:
            ob.hide_render = True
            ob.hide_set(True)
            ob.hide_viewport = False
            if ob.type == "ARMATURE":
                ob.data.pose_position = "POSE"
                if ob.animation_data:
                    ob.animation_data.action = None
                    if not is_rain:
                        ob.animation_data.use_nla = False
    else:
        with bpy.data.libraries.load(src_blend, link=False) as (src, dst):
            dst.objects = [src_arm] + ([src_body] if need_body else [])
        r = ctrl_arm = dst.objects[0]
        ref = dst.objects[1] if need_body else None
        collection.objects.link(r)
        if "src_world" in h:
            src_world = Matrix(h["src_world"].tolist())
            if r.parent is not None or r.matrix_world != src_world:
                r.parent = None
                r.matrix_world = src_world
        r.data.pose_position = "POSE"
        if r.animation_data:
            r.animation_data.action = None
            if not is_rain:
                r.animation_data.use_nla = False
        r.hide_render = True
        r.hide_set(True)
        r.hide_viewport = False

    p = ctrl_arm.pose.bones
    p_skin = r.pose.bones
    if not is_rain and not chained:
        for pb in p:
            pb.matrix_basis = Matrix.Identity(4)
    if "Properties_IKFK" in p:
        b = p["Properties_IKFK"]
        for k in b.keys():
            if k == "ik_spine" or k.startswith(("ik_arm_", "ik_leg_", "ik_fingers_")):
                b[k] = 0.0
    fk_props = (
        json.loads(str(h["fk_props"]))
        if "fk_props" in h and str(h["fk_props"])
        else {}
    )
    for bname, props in fk_props.items():
        if bname in p:
            pb = p[bname]
            for prop, val in props.items():
                if prop in pb:
                    pb[prop] = val
    for n in [
        "FK-Upperarm_Parent.L",
        "FK-Thigh_Parent.L",
        "FK-Upperarm_Parent.R",
        "FK-Thigh_Parent.R",
    ]:
        if n in p:
            p[n].matrix_basis = Matrix.Identity(4)

    R_world = ctrl_arm.matrix_world.to_quaternion().to_matrix()

    def origin(n, k, A):
        ob = bpy.data.objects.new(n, None)
        collection.objects.link(ob)
        ob.parent = arm
        ob.parent_type = "BONE"
        ob.parent_bone = k
        B_loc = arm.data.bones[k].matrix_local.to_3x3()
        ob.matrix_basis = (B_loc.inverted() @ Matrix(cal[bi(k)]) @ A).to_4x4()
        ob.empty_display_size = 0.012
        ob.hide_render = True
        ob.hide_set(True)
        return ob

    ctrl_rows = h["ctrl"].tolist() if len(h["ctrl"]) else []
    if ctrl_rows:
        for n, v, u in ctrl_rows:
            pb = p[n]
            pb.matrix_basis = Matrix.Identity(4)
            A = R_world @ pb.bone.matrix_local.to_3x3()
            frame = origin(n + " | parent", u, A)
            eff = origin(n + " | child", v, A)
            c = pb.constraints.new("COPY_ROTATION")
            c.name = "WrapFit FK"
            c.target = eff
            c.target_space = "CUSTOM"
            c.space_object = frame
            c.owner_space = "LOCAL"
            c.mix_mode = "REPLACE"
    else:
        deform_names = {b.name for b in ctrl_arm.data.bones if b.use_deform}
        std_raw = {
            str(h["raw"][k])
            for k, name in enumerate(bn)
            if not name.startswith("COR-")
        }
        for pb in p:
            pb.matrix_basis = Matrix.Identity(4)
            if pb.name in std_raw:
                for c in list(pb.constraints):
                    pb.constraints.remove(c)
            elif not chained:
                for c in list(pb.constraints):
                    if not _deform_only_constraint(c, ctrl_arm, deform_names):
                        pb.constraints.remove(c)
        if not chained and ctrl_arm.animation_data and ctrl_arm.animation_data.drivers:
            for fc in list(ctrl_arm.animation_data.drivers):
                m = re.match(r'^pose\.bones\["([^"]+)"\]', fc.data_path)
                if not m:
                    continue
                bname = m.group(1)
                if bname in std_raw or not _deform_only_driver(fc, ctrl_arm, deform_names):
                    ctrl_arm.animation_data.drivers.remove(fc)
        parents = h["pa"]
        for k, name in enumerate(bn):
            if k == 0 or name.startswith("COR-"):
                continue
            raw_name = str(h["raw"][k])
            u = bn[parents[k]]
            pb = p[raw_name]
            A = R_world @ pb.bone.matrix_local.to_3x3()
            frame = origin(raw_name + " | parent", u, A)
            eff = origin(raw_name + " | child", name, A)
            c = pb.constraints.new("COPY_ROTATION")
            c.name = "WrapFit FK"
            c.target = eff
            c.target_space = "CUSTOM"
            c.space_object = frame
            c.owner_space = "LOCAL"
            c.mix_mode = "REPLACE"

    ctrl_arm.update_tag()
    r.update_tag()
    bpy.context.view_layer.update()

    # Sample the source rig in the actual target bind, before inserting animation.
    W = r.matrix_world
    W_ctrl = ctrl_arm.matrix_world
    neutral_world = np.stack([np.array(W @ p_skin[n].matrix) for n in h["raw"]])
    control_for = {driven: ctrl for ctrl, driven, _ in ctrl_rows}
    baseline = {}
    if need_body:
        ad = s.animation_data_create()
        wanted_keys = set(h["keys"].tolist())
        if ref.data.shape_keys and ref.data.shape_keys.animation_data:
            for f in ref.data.shape_keys.animation_data.drivers:
                m = re.match(r'^key_blocks\["(.+)"\]\.value$', f.data_path)
                if not m or m.group(1) not in wanted_keys:
                    continue
                fc = ad.drivers.from_existing(src_driver=f)
                fc.data_path = f.data_path.replace(
                    'key_blocks["', 'key_blocks["' + prefix
                )
        for k, m in zip(h["keys"], h["mute"]):
            key = s.key_blocks[prefix + k]
            key.mute = bool(
                m and not (is_rain and k in ["Thigh_Fwd.L", "Thigh_Fwd.R"])
            )
        s.update_tag()
        bpy.context.view_layer.update()
        # Subtract each final driver value, after its own mapping and clamps.
        for fc in list(ad.drivers):
            key = s.path_resolve(fc.data_path.rsplit(".", 1)[0])
            w0 = float(key.value)
            if abs(w0) < 1e-7:
                continue
            baseline[key.name] = w0
            key.slider_min = min(-1.0, key.slider_min)
            # Translate the driver's output curve, preserving handles and interpolation.
            if fc.keyframe_points:
                for pt in fc.keyframe_points:
                    pt.co.y -= w0
                    pt.handle_left.y -= w0
                    pt.handle_right.y -= w0
                fc.update()
            elif fc.driver.type == "SCRIPTED" and not fc.modifiers:
                fc.driver.expression = (
                    "(" + fc.driver.expression + ")-(" + repr(w0) + ")"
                )
            else:
                mod = fc.modifiers.new("GENERATOR")
                mod.use_additive = True
                mod.coefficients = (-w0, 0.0)
        s.update_tag()
        bpy.context.view_layer.update()
        print("Calibrated shape drivers", len(baseline), flush=True)
    if not cfg["helpers"]:
        return baseline, arm

    def frame(R, t):
        M = Matrix(R).to_4x4()
        M.translation = Vector(t)
        return M

    def empty(n, parent, bone=None, basis=None):
        ob = bpy.data.objects.new(n, None)
        collection.objects.link(ob)
        ob.parent = parent
        if bone:
            ob.parent_type = "BONE"
            ob.parent_bone = bone
            b = parent.data.bones[bone]
            if b.use_relative_parent:
                basis = b.matrix_local @ basis
            else:
                basis = Matrix.Translation((0, -b.length, 0)) @ basis
        if basis is not None:
            ob.matrix_parent_inverse = basis
        ob.empty_display_size = 0.012
        ob.hide_render = True
        ob.hide_set(True)
        return ob

    def size(v):
        return float(np.linalg.norm(v))

    active_helpers = None
    if not ctrl_rows and not chained:
        driven_bones = set()
        if r.animation_data and r.animation_data.drivers:
            for fc in r.animation_data.drivers:
                m = re.match(r'^pose\.bones\["([^"]+)"\]', fc.data_path)
                if m:
                    driven_bones.add(m.group(1))
        active_helpers = {
            pb.name
            for pb in p_skin
            if len(pb.constraints) > 0 or pb.name in driven_bones
        }

    for k, n in enumerate(bn):
        if not n.startswith("COR-"):
            continue
        raw_k = str(h["raw"][k])
        if active_helpers is not None and raw_k not in active_helpers:
            continue
        m = (
            bi("UpperLeg" + n[-2:])
            if is_rain and "Shin_Top" in n
            else bi(arm.data.bones[n].parent.name)
        )
        Q = np.eye(3)
        s1, s2 = _segment_pair(bn[m], n, bn, is_rain)
        l, rr = bi(s1), bi(s2)
        src_span = size(B[rr, :3, 3] - B[l, :3, 3])
        dst_span = size(baseP[rr] - baseP[l])
        if src_span < 1e-6 or dst_span < 1e-6:
            l, rr = bi("Hips"), bi("Head")
            src_span = max(size(B[rr, :3, 3] - B[l, :3, 3]), 1e-6)
            dst_span = max(size(baseP[rr] - baseP[l]), 1e-6)
        ratio = dst_span / src_span
        am = arm.data.bones[bn[m]].matrix_local
        ak = arm.data.bones[n].matrix_local
        # The anchor on our armature follows the animator's joint rotation.
        # A source deform parent can counter-rotate or stretch independently.
        # Comparing against that deform parent would cancel the very motion
        # the target helper must inherit (particularly upper-arm twist).
        motion_parent = control_for.get(bn[m], str(h["raw"][m]))
        motion_bind = W_ctrl @ p[motion_parent].matrix
        refn = empty(
            n + " | origin",
            ctrl_arm,
            motion_parent,
            motion_bind.inverted() @ frame(Q.T, neutral_world[k, :3, 3]),
        )
        valn = empty(
            n + " | result",
            r,
            raw_k,
            Matrix(neutral_world[k]).inverted()
            @ frame(Q.T @ np.array(ak)[:3, :3], neutral_world[k, :3, 3]),
        )
        anchor = empty(
            n + " | bind",
            arm,
            bn[m],
            am.inverted() @ frame(np.eye(3) * ratio, baseP[k]),
        )
        relay = empty(n + " | relative", anchor)
        c = relay.constraints.new("COPY_TRANSFORMS")
        c.target = valn
        c.target_space = "CUSTOM"
        c.space_object = refn
        c.owner_space = "LOCAL"
        result = empty(n + " | scaled", relay, basis=Matrix.Scale(1.0 / ratio, 4))
        c = arm.pose.bones[n].constraints.new("COPY_TRANSFORMS")
        c.target = result
        c.name = "Live Rain helper" if is_rain else "Live source helper"
        c.target_space = "WORLD"
        c.owner_space = "WORLD"
    bpy.context.view_layer.update()

    if not roll_sides:
        return baseline, arm

    # A freely rotatable FK control and Rain's counter-rotating upper-arm
    # deform bone cannot share a pose matrix. Share the actual Bone datablock,
    # with two independent poses. Only the skin pose is exported.
    skin = bpy.data.objects.new("WrapFit skin", arm.data)
    collection.objects.link(skin)
    bpy.context.view_layer.update()
    skin.hide_set(True)
    for pb in skin.pose.bones:
        n = pb.name
        c = pb.constraints.new("COPY_TRANSFORMS")
        c.target, c.subtarget = arm, n
        c.target_space = c.owner_space = "WORLD"
        if not any(n in ("UpperArm" + side, "UpperArm2" + side) for side in roll_sides):
            continue
        fk = control_for["UpperArm" + n[-2:]]
        raw = str(h["raw"][bi(n)])
        bind = pb.bone.matrix_local
        reference = empty(n + " | FK frame", r, fk, (W @ p[fk].matrix).inverted())
        value = empty(n + " | native roll", r, raw, (W @ p[raw].matrix).inverted() @ bind)
        target = empty(n + " | target frame", arm, n, bind.inverted())
        delta = empty(n + " | roll", target)
        c = delta.constraints.new("COPY_ROTATION")
        c.target, c.space_object = value, reference
        c.target_space, c.owner_space = "CUSTOM", "LOCAL"
        c = pb.constraints.new("COPY_ROTATION")
        c.target = delta
        c.target_space = c.owner_space = "WORLD"
    bpy.context.view_layer.update()
    return baseline, skin
