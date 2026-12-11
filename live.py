# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
import bpy, numpy as np
from mathutils import Matrix, Vector


def attach(sc, arm, o, h, cal, baseP, cfg, roll_sides):
    rain = cfg["rain"]
    bn = h["names"].tolist()
    bi = bn.index
    B = h["mat"]
    s = o.data.shape_keys
    with bpy.data.libraries.load(rain, link=False) as (src, dst):
        dst.objects = ["RIG-rain", "GEO-rain-body"]
    r, ref = dst.objects
    collection = bpy.data.collections.new("Rain | Corrective drivers")
    sc.collection.children.link(collection)
    collection.objects.link(r)
    r.hide_render = True
    r.hide_set(True)
    r.hide_viewport = False
    p = r.pose.bones
    b = p["Properties_IKFK"]
    for k in b.keys():
        if k == "ik_spine" or k.startswith(("ik_arm_", "ik_leg_", "ik_fingers_")):
            b[k] = 0.0
    for n in [
        "FK-Upperarm_Parent.L",
        "FK-Thigh_Parent.L",
        "FK-Upperarm_Parent.R",
        "FK-Thigh_Parent.R",
    ]:
        p[n].matrix_basis = Matrix.Identity(4)

    def origin(n, k, A):
        ob = bpy.data.objects.new(n, None)
        collection.objects.link(ob)
        ob.parent = arm
        ob.parent_type = "BONE"
        ob.parent_bone = k
        B = arm.data.bones[k].matrix_local.to_3x3()
        ob.matrix_basis = (B.inverted() @ Matrix(cal[bi(k)]) @ A).to_4x4()
        ob.empty_display_size = 0.012
        ob.hide_render = True
        ob.hide_set(True)
        return ob

    for n, v, u in h["ctrl"].tolist():
        pb = p[n]
        pb.matrix_basis = Matrix.Identity(4)
        A = pb.bone.matrix_local.to_3x3()
        frame = origin(n + " | parent", u, A)
        eff = origin(n + " | child", v, A)
        c = pb.constraints.new("COPY_ROTATION")
        c.name = "WrapFit FK"
        c.target = eff
        c.target_space = "CUSTOM"
        c.space_object = frame
        c.owner_space = "LOCAL"
        c.mix_mode = "REPLACE"
    r.update_tag()
    bpy.context.view_layer.update()

    # Sample Rain in the actual target bind, before inserting animation.
    neutral = np.stack([np.array(p[n].matrix) for n in h["raw"]])
    control_for = {driven: ctrl for ctrl, driven, _ in h["ctrl"].tolist()}
    baseline = {}
    if cfg["shape_keys"]:
        ad = s.animation_data_create()
        for f in ref.data.shape_keys.animation_data.drivers:
            fc = ad.drivers.from_existing(src_driver=f)
            fc.data_path = f.data_path.replace('key_blocks["', 'key_blocks["Rain_')
        for k, m in zip(h["keys"], h["mute"]):
            key = s.key_blocks["Rain_" + k]
            key.mute = bool(m and k not in ["Thigh_Fwd.L", "Thigh_Fwd.R"])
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
            basis = Matrix.Translation((0, -parent.data.bones[bone].length, 0)) @ basis
        if basis is not None:
            ob.matrix_parent_inverse = basis
        ob.empty_display_size = 0.012
        ob.hide_render = True
        ob.hide_set(True)
        return ob

    def size(v):
        return float(np.linalg.norm(v))

    for k, n in enumerate(bn):
        if not n.startswith("COR-"):
            continue
        m = (
            bi("UpperLeg" + n[-2:])
            if "Shin_Top" in n
            else bi(arm.data.bones[n].parent.name)
        )
        Q = np.eye(3)
        side = n[-2:]
        a1, a2 = (
            ("UpperLeg", "LowerLeg")
            if "Thigh" in n or "Shin_Top" in n
            else ("LowerLeg", "Foot")
            if "Shin" in n
            else ("UpperArm", "LowerArm")
            if "Upperarm" in n or "Clavicle" in n
            else ("Hand", "Middle Proximal")
        )
        l, rr = bi(a1 + side), bi(a2 + side)
        ratio = size(baseP[rr] - baseP[l]) / size(B[rr, :3, 3] - B[l, :3, 3])
        am = arm.data.bones[bn[m]].matrix_local
        ak = arm.data.bones[n].matrix_local
        # The anchor on our armature follows the animator's joint rotation.
        # Rain's deform parent can counter-rotate or stretch independently.
        # Comparing against that deform parent would cancel the very motion
        # the target helper must inherit (particularly upper-arm twist).
        motion_parent = control_for.get(bn[m], str(h["raw"][m]))
        motion_bind = p[motion_parent].matrix.copy()
        refn = empty(
            n + " | origin",
            r,
            motion_parent,
            motion_bind.inverted() @ frame(Q.T, neutral[k, :3, 3]),
        )
        valn = empty(
            n + " | result",
            r,
            str(h["raw"][k]),
            Matrix(neutral[k]).inverted()
            @ frame(Q.T @ np.array(ak)[:3, :3], neutral[k, :3, 3]),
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
        c.name = "Live Rain helper"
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
        reference = empty(n + " | FK frame", r, fk, p[fk].matrix.inverted())
        value = empty(n + " | native roll", r, raw, p[raw].matrix.inverted() @ bind)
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
