# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
import json, re
from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix
from mathutils.kdtree import KDTree

RAIN_CREDIT = "Rain Rig (CC) Blender Foundation | studio.blender.org | CC BY 4.0 | https://studio.blender.org/characters/rain/v4/ | Adapted body rig and skinning via WrapFit"
GENERAL_CREDIT = "Adapted body rig and skinning via WrapFit"

REQUIRED_BONES = [
    "Hips",
    "Head",
    "UpperArm.L",
    "LowerArm.L",
    "Hand.L",
    "UpperLeg.L",
    "LowerLeg.L",
    "Foot.L",
    "UpperArm.R",
    "LowerArm.R",
    "Hand.R",
    "UpperLeg.R",
    "LowerLeg.R",
    "Foot.R",
]

NOISE_TOKENS = {
    "mixamorig",
    "def",
    "org",
    "mch",
    "bip",
    "bip01",
    "bip001",
    "valvebiped",
    "j",
    "bn",
    "jnt",
    "joint",
    "sk",
    "bone",
    "rig",
    "cc",
    "base",
    "genesis",
    "g8f",
    "g8m",
    "character1",
    "avatar",
    "arp",
    "stretch",
    "master",
    "drv",
}

HELPER_TOKENS = {
    "cor",
    "corr",
    "corrective",
    "helper",
    "hlp",
    "aux",
    "ltc",
    "lattice",
    "twist",
    "roll",
    "cap",
    "bulge",
    "volume",
    "muscle",
    "support",
    "end",
    "nub",
    "tip",
    "eye",
    "jaw",
    "tongue",
    "ear",
    "hair",
    "brow",
    "lid",
    "lip",
    "cheek",
    "nose",
    "chin",
    "teeth",
    "breast",
    "boob",
    "butt",
    "skirt",
    "cloth",
    "tail",
    "wing",
    "weapon",
    "prop",
    "top",
    "bot",
    "bottom",
    "front",
    "back",
    "heel",
}

LEFT_TOKENS = {"l", "left", "lt", "lft", "hidari"}
RIGHT_TOKENS = {"r", "right", "rt", "rgt", "migi"}

ROLE_KEYWORDS = {
    "Hips": ({"hips", "hip", "pelvis", "koshi", "cog"}, {"center", "waist", "lowerbody"}),
    "Head": ({"head", "atama"}, set()),
    "Neck": ({"neck", "kubi"}, set()),
    "Shoulder": ({"clavicle", "collar", "kata"}, {"shoulder", "shldr"}),
    "UpperArm": ({"upperarm", "uparm", "arm", "shldrbend", "humerus", "bicep", "ude"}, {"shldr"}),
    "LowerArm": ({"lowerarm", "forearm", "forearmbend", "loarm", "elbow", "ulna", "radius", "hiji"}, set()),
    "Hand": ({"hand", "wrist", "te"}, set()),
    "UpperLeg": ({"upperleg", "upleg", "thigh", "thighbend", "femur", "momo"}, set()),
    "LowerLeg": ({"lowerleg", "loleg", "shin", "calf", "knee", "tibia", "sune"}, {"leg"}),
    "Foot": ({"foot", "ankle", "ashi"}, set()),
    "Toe": ({"toe", "toebase", "ball", "toes", "tsumasaki"}, set()),
}

JP_KEYWORDS = {
    "Hips": ("腰", "下半身"),
    "Head": ("頭",),
    "Neck": ("首",),
    "Shoulder": ("肩",),
    "UpperArm": ("腕",),
    "LowerArm": ("ひじ", "肘"),
    "Hand": ("手首", "手"),
    "UpperLeg": ("太もも", "足"),
    "LowerLeg": ("ひざ", "膝", "すね"),
    "Foot": ("足首",),
    "Toe": ("つま先",),
}

FINGER_KEYWORDS = {
    "Thumb": ("thumb", "pollex", "oyayubi", "親指"),
    "Index": ("index", "forefinger", "pointer", "hitosashiyubi", "人差指", "人差し指"),
    "Middle": ("middle", "midfinger", "nakayubi", "中指"),
    "Ring": ("ring", "kusuriyubi", "薬指"),
    "Little": ("little", "pinky", "pinkie", "small", "koyubi", "小指"),
}


def _neck_patch(arm, head, points, faces, lookup, keys, neck_raw="DEF-Neck", flip=None):
    """Extend the body's open neck with complete, body-skinned rings from a separate head."""
    seam_group = head.vertex_groups.get("NeckSeam")
    if seam_group is None or neck_raw not in lookup:
        return None
    mesh = head.data
    mesh.calc_loop_triangles()
    xform = flip @ head.matrix_world if flip is not None else head.matrix_world
    head_points = np.array([xform @ vertex.co for vertex in mesh.vertices])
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
    neck = lookup[neck_raw]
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
    linear = xform.to_3x3()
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
                linear
                @ (key.data[idx].co - key.relative_key.data[idx].co)
                * weight
            )
    return head_points[ids], patch_faces, weights[ids], delta


def _extract_rain(out, shapes):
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

    mapping = {raw: names[idx] for raw, idx in lookup.items()}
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
        prefix="Rain_",
        credit=RAIN_CREDIT,
        src_arm=arm.name,
        src_body=o.name,
        src_world=np.array(arm.matrix_world, dtype=np.float64),
        mapping=json.dumps(mapping),
    )
    return mesh


def _parse_bone_name(raw):
    """Split a bone name into normalized tokens, detected side, and helper flags."""
    text = re.sub(r"\.\d{3}$", "", raw)
    side = ""
    if "左" in text:
        side = ".L"
    elif "右" in text:
        side = ".R"
    m = re.match(r"^([lr])([A-Z].*)$", text)
    if m and not side:
        side = ".L" if m.group(1) == "l" else ".R"
        text = m.group(2)
    parts = re.split(r"[^a-zA-Z0-9\u3040-\u30ff\u4e00-\u9fff]+", text)
    raw_tokens = []
    for part in parts:
        if not part:
            continue
        sub = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", part)
        sub = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", sub)
        sub = re.sub(r"([a-zA-Z])([0-9])", r"\1 \2", sub)
        sub = re.sub(r"([0-9])([a-zA-Z])", r"\1 \2", sub)
        raw_tokens.extend(t.lower() for t in sub.split() if t)
    tokens = []
    for tok in raw_tokens:
        if not side and tok in LEFT_TOKENS:
            side = ".L"
            continue
        if not side and tok in RIGHT_TOKENS:
            side = ".R"
            continue
        if tok in LEFT_TOKENS or tok in RIGHT_TOKENS:
            continue
        if tok in NOISE_TOKENS:
            continue
        tokens.append(tok)
    alpha = [t for t in tokens if not t.isdigit()]
    joined = "".join(alpha)
    is_helper = any(t in HELPER_TOKENS for t in alpha)
    return tokens, alpha, joined, side, is_helper


def _role_score(raw, parsed, role, want_side):
    tokens, alpha, joined, side, is_helper = parsed
    if want_side and side and side != want_side:
        return -100.0
    if not want_side and side:
        return -100.0
    score = 0.0
    strong, weak = ROLE_KEYWORDS[role]
    token_set = set(alpha)
    if role == "UpperArm" and (token_set & {"lower", "fore", "lo", "elbow"}):
        return -10.0
    if role == "LowerLeg" and (token_set & {"upper", "up", "thigh", "hip"}):
        return -10.0
    pairs = {alpha[i] + alpha[i + 1] for i in range(len(alpha) - 1)}
    candidates = token_set | pairs | ({joined} if joined else set())
    if candidates & strong:
        score += 10.0
        if joined in strong:
            score += 2.0
    elif candidates & weak:
        score += 5.0
        if joined in weak:
            score += 1.0
    elif any(k in raw for k in JP_KEYWORDS.get(role, ())):
        score += 10.0
    else:
        return -10.0
    if want_side and side == want_side:
        score += 3.0
    if is_helper:
        score -= 7.0
    if "mid" in token_set:
        score -= 2.5
    # Penalize finger names when matching arm joints (e.g. LeftHandIndex1 contains "hand").
    if role == "Hand" and any(
        k in token_set or k in raw.lower()
        for keys in FINGER_KEYWORDS.values()
        for k in keys
    ):
        score -= 12.0
    # Prefer the first segment when a limb is split (Upperarm1 vs Upperarm2).
    nums = [int(t) for t in tokens if t.isdigit()]
    if nums and nums[-1] > 1:
        score -= 1.5
    if re.search(r"\.\d{3}$", raw):
        score -= 1.5
    return score


def _ancestors(bone):
    chain = []
    cur = bone.parent
    while cur is not None:
        chain.append(cur)
        cur = cur.parent
    return chain


def _hops_between(ancestor, descendant):
    steps = 0
    cur = descendant.parent
    while cur is not None:
        steps += 1
        if cur == ancestor:
            return steps
        cur = cur.parent
    return None


def _deform_between(ancestor, descendant):
    between = []
    cur = descendant.parent
    while cur is not None and cur != ancestor:
        if cur.use_deform:
            between.append(cur)
        cur = cur.parent
    if cur != ancestor:
        return []
    between.reverse()
    return between


def _lca(bones):
    chains = [list(reversed([b] + _ancestors(b))) for b in bones]
    common = None
    for items in zip(*chains):
        if len({x.name for x in items}) == 1:
            common = items[0]
        else:
            break
    return common


def _pick_limb_pair(deform_bones, parsed, pos, roles, x_mid, height, leg=False):
    """Find the best disjoint left/right 3-joint chains (direct hierarchy or detached deform)."""
    r1, r2, r3 = roles
    by_name = {b.name: b for b in deform_bones}
    z_mid = pos_z_mid(pos, height)
    chains = {".L": [], ".R": []}
    for side in (".L", ".R"):
        c1 = [b for b in deform_bones if _role_score(b.name, parsed[b.name], r1, side) > 0]
        c2 = [b for b in deform_bones if _role_score(b.name, parsed[b.name], r2, side) > 0]
        c3 = [b for b in deform_bones if _role_score(b.name, parsed[b.name], r3, side) > 0]
        # Geometric fallback only if a role has zero keyword matches.
        has_kw = bool(c1 and c2 and c3)
        if not has_kw:
            c1 = c2 = c3 = deform_bones
        if has_kw:
            # Keep top candidates per role so detached-deform rigs stay fast and accurate.
            c1 = sorted(c1, key=lambda b: _role_score(b.name, parsed[b.name], r1, side), reverse=True)[:12]
            c2 = sorted(c2, key=lambda b: _role_score(b.name, parsed[b.name], r2, side), reverse=True)[:12]
            c3 = sorted(c3, key=lambda b: _role_score(b.name, parsed[b.name], r3, side), reverse=True)[:12]
            c1_names = {b.name for b in c1}
            c2_names = {b.name for b in c2}
            for b1 in c1:
                s1 = _role_score(b1.name, parsed[b1.name], r1, side)
                if b1.parent and b1.parent.name in c1_names:
                    s1 -= 3.0
                for b2 in c2:
                    if b2 == b1:
                        continue
                    s2 = _role_score(b2.name, parsed[b2.name], r2, side)
                    if b2.parent and b2.parent.name in c2_names:
                        s2 -= 3.0
                    for b3 in c3:
                        if b3 == b1 or b3 == b2:
                            continue
                        s3 = _role_score(b3.name, parsed[b3.name], r3, side)
                        p1, p2, p3 = pos[b1.name], pos[b2.name], pos[b3.name]
                        d12 = float(np.linalg.norm(p2 - p1))
                        d23 = float(np.linalg.norm(p3 - p2))
                        d13 = float(np.linalg.norm(p3 - p1))
                        if d12 < 0.02 * height or d23 < 0.02 * height:
                            continue
                        geom = 0.0
                        if leg:
                            geom += 4.0 if (p1[2] > p2[2] > p3[2]) else -10.0
                            if p1[2] < z_mid + 0.1 * height:
                                geom += 1.0
                        else:
                            if p1[2] > z_mid:
                                geom += 2.0
                            if d13 >= max(d12, d23) * 0.85:
                                geom += 2.0
                            else:
                                geom -= 4.0
                        # Hierarchy bonus (direct deform parent chain, or shared control chain).
                        h12 = _hops_between(b1, b2)
                        h23 = _hops_between(b2, b3)
                        hier = 0.0
                        if h12 is not None and h12 <= 4 and h23 is not None and h23 <= 4:
                            hier = 5.0 - 0.35 * ((h12 - 1) + (h23 - 1))
                        else:
                            lca12 = _lca([b1, b2])
                            lca23 = _lca([b2, b3])
                            if lca12 is not None and lca23 is not None:
                                hier = 1.5
                        chains[side].append((s1 + s2 + s3 + geom + hier, b1, b2, b3))
        else:
            for b3 in c3:
                s3 = max(_role_score(b3.name, parsed[b3.name], r3, side), 0.0)
                anc = [a for a in _ancestors(b3) if a.name in by_name]
                for j, b2 in enumerate(anc[:4]):
                    s2 = max(_role_score(b2.name, parsed[b2.name], r2, side), 0.0)
                    for i in range(j + 1, min(len(anc), j + 5)):
                        b1 = anc[i]
                        s1 = max(_role_score(b1.name, parsed[b1.name], r1, side), 0.0)
                        p1, p2, p3 = pos[b1.name], pos[b2.name], pos[b3.name]
                        if np.linalg.norm(p2 - p1) < 0.02 * height or np.linalg.norm(p3 - p2) < 0.02 * height:
                            continue
                        geom = 0.0
                        if leg:
                            geom += 4.0 if (p1[2] > p2[2] > p3[2]) else -8.0
                            if p1[2] < z_mid:
                                geom += 1.0
                        else:
                            if p1[2] > z_mid:
                                geom += 2.0
                            if abs(p3[0] - x_mid) >= abs(p1[0] - x_mid) * 0.8:
                                geom += 1.0
                        hop_pen = 0.35 * (j + (i - j - 1))
                        chains[side].append((s1 + s2 + s3 + geom - hop_pen, b1, b2, b3))
        chains[side].sort(key=lambda item: item[0], reverse=True)
    best = None
    for sc_l, l1, l2, l3 in chains[".L"][:30]:
        set_l = {l1.name, l2.name, l3.name}
        for sc_r, r1b, r2b, r3b in chains[".R"][:30]:
            if set_l & {r1b.name, r2b.name, r3b.name}:
                continue
            dx_l = pos[l1.name][0] - x_mid
            dx_r = pos[r1b.name][0] - x_mid
            opp = 4.0 if dx_l * dx_r < 0 else -12.0
            total = sc_l + sc_r + opp
            if best is None or total > best[0]:
                best = (total, (l1, l2, l3), (r1b, r2b, r3b))
    return best[1:] if best else (None, None)


def pos_z_mid(pos, height):
    zs = [p[2] for p in pos.values()]
    return min(zs) + 0.55 * height


def _canonical_parent(std, present):
    """Return the canonical humanoid parent of a standard bone from the mapped set."""
    if std == "Hips":
        return None
    if std.endswith((".L", ".R")):
        side = std[-2:]
        stem = std[:-2]
        if " " in stem:
            finger, part = stem.split(" ", 1)
            order = {
                "Palm": ["Hand" + side],
                "Proximal": [finger + " Palm" + side, "Hand" + side],
                "Intermediate": [finger + " Proximal" + side, "Hand" + side],
                "Distal": [
                    finger + " Intermediate" + side,
                    finger + " Proximal" + side,
                    "Hand" + side,
                ],
            }
            for cand in order.get(part, ["Hand" + side]):
                if cand in present:
                    return cand
            return "Hand" + side
        chains = {
            "Shoulder": ["Chest", "Spine2", "Spine", "Hips"],
            "UpperArm": ["Shoulder" + side, "Chest", "Spine2", "Spine", "Hips"],
            "UpperArm2": ["UpperArm" + side],
            "LowerArm": ["UpperArm2" + side, "UpperArm" + side],
            "LowerArm2": ["LowerArm" + side],
            "Hand": ["LowerArm2" + side, "LowerArm" + side],
            "UpperLeg": ["Hips"],
            "UpperLeg2": ["UpperLeg" + side],
            "LowerLeg": ["UpperLeg2" + side, "UpperLeg" + side],
            "LowerLeg2": ["LowerLeg" + side],
            "Foot": ["LowerLeg2" + side, "LowerLeg" + side],
            "Toe": ["Foot" + side],
        }
        for cand in chains.get(stem, ["Hips"]):
            if cand in present:
                return cand
        return "Hips"
    center_chains = {
        "Spine": ["Hips"],
        "Spine2": ["Spine", "Hips"],
        "Chest": ["Spine2", "Spine", "Hips"],
        "Neck": ["Chest", "Spine2", "Spine", "Hips"],
        "Head": ["Neck", "Chest", "Spine2", "Spine", "Hips"],
    }
    for cand in center_chains.get(std, ["Hips"]):
        if cand in present:
            return cand
    return "Hips"


def _cor_name(raw, side, used):
    stem = re.sub(r"^(?:DEF|COR)[-_]+", "", raw, flags=re.IGNORECASE)
    stem = re.sub(r"^(?:DEF|COR)[-_]+", "", stem, flags=re.IGNORECASE)
    if side:
        stem = re.sub(r"[._\-]?(?:[LR]|left|right)$", "", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\s+", "_", stem).strip("._-") or "Helper"
    limit = 63 - len("COR-") - len(side)
    base = "COR-" + stem[:limit] + side
    if base not in used:
        used.add(base)
        return base
    index = 2
    while True:
        tag = f"_{index}"
        cand = "COR-" + stem[: limit - len(tag)] + tag + side
        if cand not in used:
            used.add(cand)
            return cand
        index += 1


def _skinned_meshes(arm):
    out = []
    for o in bpy.data.objects:
        if o.type != "MESH" or not len(o.data.vertices) or not len(o.data.polygons):
            continue
        if o.find_armature() == arm or any(
            m.type == "ARMATURE" and m.object == arm for m in o.modifiers
        ):
            out.append(o)
    return out


def _bone_weights(body, arm):
    groups = [g.name for g in body.vertex_groups]
    deform = {b.name for b in arm.data.bones if b.use_deform}
    wsum = {}
    for v in body.data.vertices:
        for g in v.groups:
            if g.weight > 0:
                name = groups[g.group]
                if name in deform:
                    wsum[name] = wsum.get(name, 0.0) + g.weight
    return wsum


def _driven_pose_keys(body, driver_arms, skip_bones=None):
    sk = body.data.shape_keys
    if not sk or not sk.animation_data:
        return []
    arm_ids = set()
    for a in driver_arms:
        arm_ids.add(a)
        arm_ids.add(a.data)
    skip_bones = skip_bones or set()
    driven = set()
    for fc in sk.animation_data.drivers:
        m = re.match(r'^key_blocks\["(.+)"\]\.value$', fc.data_path)
        if not m:
            continue
        kname = m.group(1)
        if kname.endswith(("InputPose.L", "InputPose.R")):
            continue
        arm_targets = [
            t
            for var in fc.driver.variables
            for t in var.targets
            if t.id in arm_ids
        ]
        if not arm_targets:
            continue
        if skip_bones:
            bones = []
            for t in arm_targets:
                if t.bone_target:
                    bones.append(t.bone_target)
                else:
                    bm = re.search(r'pose\.bones\["([^"]+)"\]', t.data_path or "")
                    if bm:
                        bones.append(bm.group(1))
            if bones and all(b in skip_bones for b in bones):
                continue
        driven.add(kname)
    return [k for k in list(sk.key_blocks)[1:] if k.name in driven]


RIGIFY_MARKER = (
    "upper_arm_fk.L",
    "upper_arm_fk.R",
    "forearm_fk.L",
    "forearm_fk.R",
    "thigh_fk.L",
    "thigh_fk.R",
    "shin_fk.L",
    "shin_fk.R",
)

ARP_MARKER = (
    "c_arm_fk.l",
    "c_arm_fk.r",
    "c_forearm_fk.l",
    "c_forearm_fk.r",
    "c_thigh_fk.l",
    "c_thigh_fk.r",
    "c_leg_fk.l",
    "c_leg_fk.r",
)


def _has_ancestor(bone, name):
    cur = bone.parent
    while cur is not None:
        if cur.name == name:
            return True
        cur = cur.parent
    return False


def _rigify_controls(by_name, std_to_raw):
    """Build Rigify FK driving rows and IK/FK + follow property overrides."""
    ctrl = []
    fk_props = {}

    def add(c_name, driven, parent_std):
        if c_name in by_name and driven in std_to_raw and parent_std in std_to_raw:
            ctrl.append((c_name, driven, parent_std))

    for side in (".L", ".R"):
        for parent_bone in ("upper_arm_parent" + side, "thigh_parent" + side):
            if parent_bone in by_name:
                fk_props[parent_bone] = {"IK_FK": 1.0, "FK_limb_follow": 0.0}
    if "torso" in by_name:
        fk_props["torso"] = {"neck_follow": 1.0, "head_follow": 1.0}

    # Rigify spines.basic_spine splits at torso: spine_fk.001 -> spine_fk goes downward
    # toward Hips, while spine_fk.002 -> spine_fk.003 goes upward toward Chest.
    mch_spine = by_name.get("MCH-spine")
    inverted_pelvis = (
        mch_spine is not None
        and mch_spine.parent is not None
        and mch_spine.parent.name == "spine_fk.001"
    )
    if inverted_pelvis:
        if "Spine" in std_to_raw:
            add("spine_fk.001", "Spine", "Hips")
            add("spine_fk", "Hips", "Spine")
        if "Spine2" in std_to_raw:
            add("spine_fk.002", "Spine2", "Hips")
            add("spine_fk.003", "Chest", "Spine2")
        else:
            add("spine_fk.003", "Chest", "Hips")
    else:
        add("spine_fk.001", "Spine", "Hips")
        add("spine_fk.002", "Spine2", "Spine")
        add(
            "spine_fk.003",
            "Chest",
            "Spine2" if "Spine2" in std_to_raw else "Spine",
        )

    chest_ref = next(
        (x for x in ("Chest", "Spine2", "Spine", "Hips") if x in std_to_raw), "Hips"
    )
    add("neck", "Neck", chest_ref)
    add("head", "Head", "Neck" if "Neck" in std_to_raw else chest_ref)

    for side in (".L", ".R"):
        sh_ref = "Shoulder" + side if ("Shoulder" + side) in std_to_raw else chest_ref
        add("shoulder" + side, "Shoulder" + side, chest_ref)
        add("upper_arm_fk" + side, "UpperArm" + side, sh_ref)
        add("forearm_fk" + side, "LowerArm" + side, "UpperArm" + side)
        add("hand_fk" + side, "Hand" + side, "LowerArm" + side)
        add("thigh_fk" + side, "UpperLeg" + side, "Hips")
        add("shin_fk" + side, "LowerLeg" + side, "UpperLeg" + side)
        add("foot_fk" + side, "Foot" + side, "LowerLeg" + side)
        toe_ctrl = "toe_fk" + side if ("toe_fk" + side) in by_name else "toe" + side
        add(toe_ctrl, "Toe" + side, "Foot" + side)
        for rig_f, std_f in (
            ("f_index", "Index"),
            ("f_middle", "Middle"),
            ("f_ring", "Ring"),
            ("f_pinky", "Little"),
            ("thumb", "Thumb"),
        ):
            u = "Hand" + side
            for idx, part in (
                ("01", "Proximal"),
                ("02", "Intermediate"),
                ("03", "Distal"),
            ):
                v = f"{std_f} {part}{side}"
                c_name = f"{rig_f}.{idx}{side}"
                if c_name in by_name and v in std_to_raw and u in std_to_raw:
                    ctrl.append((c_name, v, u))
                    u = v
    return ctrl, fk_props


def _arp_controls(by_name, std_to_raw):
    """Build Auto-Rig Pro FK driving rows and IK/FK + head-follow property overrides."""
    ctrl = []
    fk_props = {}

    def add(c_name, driven, parent_std):
        if c_name in by_name and driven in std_to_raw and parent_std in std_to_raw:
            ctrl.append((c_name, driven, parent_std))

    for side in (".l", ".r"):
        for ik_bone in ("c_hand_ik" + side, "c_foot_ik" + side):
            if ik_bone in by_name:
                fk_props[ik_bone] = {"ik_fk_switch": 1.0}
    if "c_head.x" in by_name:
        fk_props["c_head.x"] = {"head_free": 1}

    add("c_spine_01.x", "Spine", "Hips")
    if "Spine2" in std_to_raw and "c_spine_03.x" in by_name:
        add("c_spine_02.x", "Spine2", "Spine")
        add("c_spine_03.x", "Chest", "Spine2")
    else:
        add("c_spine_02.x", "Chest", "Spine" if "Spine" in std_to_raw else "Hips")

    chest_ref = next(
        (x for x in ("Chest", "Spine2", "Spine", "Hips") if x in std_to_raw), "Hips"
    )
    add("c_neck.x", "Neck", chest_ref)
    add("c_head.x", "Head", "Neck" if "Neck" in std_to_raw else chest_ref)

    for std_s, arp_s in ((".L", ".l"), (".R", ".r")):
        add("c_shoulder" + arp_s, "Shoulder" + std_s, chest_ref)
        arm_fk = by_name.get("c_arm_fk" + arp_s)
        arm_follows_shoulder = (
            arm_fk is not None
            and arm_fk.parent is not None
            and "shoulder" in arm_fk.parent.name.lower()
            and ("Shoulder" + std_s) in std_to_raw
        )
        arm_ref = "Shoulder" + std_s if arm_follows_shoulder else chest_ref
        add("c_arm_fk" + arp_s, "UpperArm" + std_s, arm_ref)
        add("c_forearm_fk" + arp_s, "LowerArm" + std_s, "UpperArm" + std_s)
        add("c_hand_fk" + arp_s, "Hand" + std_s, "LowerArm" + std_s)
        add("c_thigh_fk" + arp_s, "UpperLeg" + std_s, "Hips")
        add("c_leg_fk" + arp_s, "LowerLeg" + std_s, "UpperLeg" + std_s)
        add("c_foot_fk" + arp_s, "Foot" + std_s, "LowerLeg" + std_s)
        toe_ctrl = (
            "c_toes_fk" + arp_s
            if ("c_toes_fk" + arp_s) in by_name
            else "c_toes" + arp_s
        )
        add(toe_ctrl, "Toe" + std_s, "Foot" + std_s)
        for arp_f, std_f in (
            ("c_index", "Index"),
            ("c_middle", "Middle"),
            ("c_ring", "Ring"),
            ("c_pinky", "Little"),
            ("c_thumb", "Thumb"),
        ):
            u = "Hand" + std_s
            for idx, part in (("1", "Proximal"), ("2", "Intermediate"), ("3", "Distal")):
                v = f"{std_f} {part}{std_s}"
                c_name = f"{arp_f}{idx}{arp_s}"
                if c_name in by_name and v in std_to_raw and u in std_to_raw:
                    ctrl.append((c_name, v, u))
                    u = v
    return ctrl, fk_props


def _extract_general(out, shapes, overrides):
    arms = [
        o
        for o in bpy.data.objects
        if o.type == "ARMATURE"
        and any(b.use_deform for b in o.data.bones)
        and _skinned_meshes(o)
    ]
    if not arms:
        raise ValueError("No armature with skinned deform meshes in source")
    arm = max(arms, key=lambda a: sum(1 for b in a.data.bones if b.use_deform))
    ctrl_arm = next(
        (
            o
            for o in bpy.data.objects
            if o.type == "ARMATURE" and o != arm and o.data == arm.data
        ),
        arm,
    )
    driver_col = next(
        (c for c in bpy.data.collections if " | Corrective drivers" in c.name),
        None,
    )
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()

    skinned = _skinned_meshes(arm)
    if not skinned:
        raise ValueError("No mesh skinned to source armature " + arm.name)

    def world_pts(obj):
        return np.array([obj.matrix_world @ v.co for v in obj.data.vertices])

    spans = {o: world_pts(o) for o in skinned}
    body = max(skinned, key=lambda o: float(np.ptp(spans[o][:, 2])))
    body_pts = spans[body]
    height = float(np.ptp(body_pts[:, 2]))
    if height < 1e-4:
        raise ValueError("Source body mesh has zero height")

    pieces = [body]
    skip_head = (
        "hair",
        "ear",
        "hat",
        "lash",
        "brow",
        "eye",
        "teeth",
        "tongue",
        "cloth",
        "shirt",
        "jacket",
        "glasses",
        "acc",
    )
    for o in skinned:
        if o == body or len(o.data.vertices) < 100:
            continue
        x = spans[o]
        if (
            x[:, 2].max() > body_pts[:, 2].max() + 0.02 * height
            and x[:, 2].min() > body_pts[:, 2].min() + 0.6 * height
            and not any(k in o.name.casefold() for k in skip_head)
        ):
            pieces.append(o)

    deform_bones = [b for b in arm.data.bones if b.use_deform]
    by_name = {b.name: b for b in arm.data.bones}
    is_rigify = ctrl_arm == arm and all(n in by_name for n in RIGIFY_MARKER)
    is_arp = (
        not is_rigify
        and ctrl_arm == arm
        and all(n in by_name for n in ARP_MARKER)
    )
    face_bones = set()
    fold_to_head = set()
    if is_rigify and "ORG-face" in by_name:
        face_bones = {b.name for b in arm.data.bones if _has_ancestor(b, "ORG-face")}
        fold_to_head = {b.name for b in deform_bones if b.name in face_bones}
    elif is_arp and "head.x" in by_name:
        face_bones = {b.name for b in arm.data.bones if _has_ancestor(b, "head.x")}
        fold_to_head = {b.name for b in deform_bones if b.name in face_bones}
    if fold_to_head:
        deform_bones = [b for b in deform_bones if b.name not in fold_to_head]
    pos = {b.name: np.array(arm.matrix_world @ b.head_local) for b in arm.data.bones}
    wsum = _bone_weights(body, arm)
    parsed = {b.name: _parse_bone_name(b.name) for b in deform_bones}
    x_mid = float(np.median([pos[b.name][0] for b in deform_bones]))

    # Parse --map overrides (accept standard->raw or raw->standard).
    std_to_raw = {}
    for k, v in (overrides or {}).items():
        if k in by_name and v not in by_name:
            std_to_raw[v] = k
        elif v in by_name:
            std_to_raw[k] = v
        else:
            raise ValueError(f"Mapped bone not found in source armature: {k} -> {v}")
    used_raw = set(std_to_raw.values())

    def assign(std, bone):
        if std in std_to_raw or bone is None or bone.name in used_raw:
            return
        std_to_raw[std] = bone.name
        used_raw.add(bone.name)

    def _def_at_ctrl(ctrl_name, weighted_only=False, tol=0.02):
        if ctrl_name not in by_name:
            return None
        pool = [
            b
            for b in deform_bones
            if b.name not in used_raw and (not weighted_only or wsum.get(b.name, 0.0) > 1e-6)
        ]
        if not pool:
            return None
        target_p = pos[ctrl_name]
        cand = min(pool, key=lambda b: float(np.linalg.norm(pos[b.name] - target_p)))
        return cand if float(np.linalg.norm(pos[cand.name] - target_p)) < tol * height else None

    if is_rigify:
        if "DEF-spine" in by_name and by_name["DEF-spine"].use_deform:
            assign("Hips", by_name["DEF-spine"])
        assign("Head", _def_at_ctrl("head"))
        assign("Neck", _def_at_ctrl("neck"))
        for side in (".L", ".R"):
            for idx, std_f in (
                ("01", "Index"),
                ("02", "Middle"),
                ("03", "Ring"),
                ("04", "Little"),
            ):
                pname = f"DEF-palm.{idx}{side}"
                if pname in by_name and by_name[pname].use_deform and wsum.get(pname, 0.0) > 1e-6:
                    assign(f"{std_f} Palm{side}", by_name[pname])
    elif is_arp:
        def _first_def(cands, weighted_only=True):
            for cname in cands:
                b = by_name.get(cname)
                if (
                    b is not None
                    and b.use_deform
                    and b.name not in used_raw
                    and (not weighted_only or wsum.get(cname, 0.0) > 1e-6)
                ):
                    return b
            return None

        assign("Hips", _first_def(("c_root_bend.x", "root.x")) or _first_def(("c_root_bend.x", "root.x"), False))
        assign("Spine", _first_def(("c_spine_01_bend.x", "spine_01.x")))
        if _first_def(("c_spine_03_bend.x", "spine_03.x")) is not None:
            assign("Spine2", _first_def(("c_spine_02_bend.x", "spine_02.x")))
            assign("Chest", _first_def(("c_spine_03_bend.x", "spine_03.x")))
        else:
            assign("Chest", _first_def(("c_spine_02_bend.x", "spine_02.x")))
        assign("Neck", _first_def(("neck.x", "c_neck_01.x")))
        assign("Head", _first_def(("head.x",), False))
        for std_s, arp_s in ((".L", ".l"), (".R", ".r")):
            assign("Shoulder" + std_s, _first_def(("shoulder" + arp_s,)))
            assign(
                "UpperArm" + std_s,
                _first_def(("c_arm_twist" + arp_s, "arm_twist" + arp_s, "arm_stretch" + arp_s))
                or _def_at_ctrl("c_arm_fk" + arp_s, weighted_only=True)
                or _first_def(("c_arm_twist" + arp_s, "arm_twist" + arp_s, "arm_stretch" + arp_s), False),
            )
            assign(
                "UpperArm2" + std_s,
                _first_def(("c_arm_twist_3" + arp_s, "c_arm_twist_2" + arp_s, "arm_stretch" + arp_s)),
            )
            assign(
                "LowerArm" + std_s,
                _first_def(("c_forearm_stretch" + arp_s, "forearm_stretch" + arp_s))
                or _def_at_ctrl("c_forearm_fk" + arp_s, weighted_only=True)
                or _first_def(("c_forearm_stretch" + arp_s, "forearm_stretch" + arp_s), False),
            )
            # Only map LowerArm2 for 2-segment ARP (multi-twist stays as live COR-* helpers).
            if ("c_forearm_twist_2" + arp_s) not in by_name or not by_name["c_forearm_twist_2" + arp_s].use_deform:
                assign("LowerArm2" + std_s, _first_def(("forearm_twist" + arp_s, "c_forearm_twist" + arp_s)))
            assign("Hand" + std_s, _first_def(("hand" + arp_s,), False))
            assign(
                "UpperLeg" + std_s,
                _first_def(("c_thigh_twist" + arp_s, "thigh_twist" + arp_s, "thigh_stretch" + arp_s))
                or _def_at_ctrl("c_thigh_fk" + arp_s, weighted_only=True)
                or _first_def(("c_thigh_twist" + arp_s, "thigh_twist" + arp_s, "thigh_stretch" + arp_s), False),
            )
            if ("c_thigh_twist_2" + arp_s) not in by_name or not by_name["c_thigh_twist_2" + arp_s].use_deform:
                assign("UpperLeg2" + std_s, _first_def(("thigh_stretch" + arp_s, "thigh_twist" + arp_s)))
            assign(
                "LowerLeg" + std_s,
                _first_def(("c_leg_stretch" + arp_s, "leg_stretch" + arp_s))
                or _def_at_ctrl("c_leg_fk" + arp_s, weighted_only=True)
                or _first_def(("c_leg_stretch" + arp_s, "leg_stretch" + arp_s), False),
            )
            if ("c_leg_twist_2" + arp_s) not in by_name or not by_name["c_leg_twist_2" + arp_s].use_deform:
                assign("LowerLeg2" + std_s, _first_def(("leg_twist" + arp_s, "c_leg_twist" + arp_s)))
            assign("Foot" + std_s, _first_def(("foot" + arp_s,), False))
            assign("Toe" + std_s, _first_def(("toes_01" + arp_s, "toes" + arp_s)))
            for arp_f, std_f in (
                ("index", "Index"),
                ("middle", "Middle"),
                ("ring", "Ring"),
                ("pinky", "Little"),
            ):
                assign(f"{std_f} Palm{std_s}", _first_def((f"c_{arp_f}1_base{arp_s}",)))
            for arp_f, std_f in (
                ("index", "Index"),
                ("middle", "Middle"),
                ("ring", "Ring"),
                ("pinky", "Little"),
                ("thumb", "Thumb"),
            ):
                assign(f"{std_f} Proximal{std_s}", _first_def((f"{arp_f}1{arp_s}", f"c_{arp_f}1{arp_s}")))
                assign(f"{std_f} Intermediate{std_s}", _first_def((f"c_{arp_f}2{arp_s}", f"{arp_f}2{arp_s}")))
                assign(f"{std_f} Distal{std_s}", _first_def((f"c_{arp_f}3{arp_s}", f"{arp_f}3{arp_s}")))

    # 1. Head
    if "Head" not in std_to_raw:
        head_cands = []
        for b in deform_bones:
            if b.name in used_raw:
                continue
            sc = _role_score(b.name, parsed[b.name], "Head", "")
            if sc > 0:
                center_bonus = 2.0 if abs(pos[b.name][0] - x_mid) < 0.08 * height else -3.0
                z_bonus = (pos[b.name][2] - body_pts[:, 2].min()) / height
                head_cands.append((sc + center_bonus + z_bonus, b))
        if head_cands:
            head_cands.sort(key=lambda x: x[0], reverse=True)
            assign("Head", head_cands[0][1])
        else:
            center = [
                b
                for b in deform_bones
                if b.name not in used_raw
                and abs(pos[b.name][0] - x_mid) < 0.06 * height
                and not parsed[b.name][4]
            ]
            if center:
                target_z = body_pts[:, 2].min() + 0.85 * height
                assign(
                    "Head",
                    min(center, key=lambda b: abs(pos[b.name][2] - target_z)),
                )

    # 2. Arms and Legs
    arm_l, arm_r = _pick_limb_pair(
        deform_bones, parsed, pos, ("UpperArm", "LowerArm", "Hand"), x_mid, height, leg=False
    )
    if arm_l and arm_r:
        for side, trio in ((".L", arm_l), (".R", arm_r)):
            for role, b in zip(("UpperArm", "LowerArm", "Hand"), trio):
                assign(role + side, b)

    leg_l, leg_r = _pick_limb_pair(
        deform_bones, parsed, pos, ("UpperLeg", "LowerLeg", "Foot"), x_mid, height, leg=True
    )
    if leg_l and leg_r:
        for side, trio in ((".L", leg_l), (".R", leg_r)):
            for role, b in zip(("UpperLeg", "LowerLeg", "Foot"), trio):
                assign(role + side, b)

    # 3. Check Z-up and Left = +X facing convention.
    for req in ("Head", "UpperArm.L", "UpperArm.R", "UpperLeg.L", "UpperLeg.R", "Foot.L", "Foot.R"):
        if req not in std_to_raw:
            raise ValueError("Missing required bones: " + req)
    foot_mid = 0.5 * (pos[std_to_raw["Foot.L"]] + pos[std_to_raw["Foot.R"]])
    up_vec = pos[std_to_raw["Head"]] - foot_mid
    if up_vec[2] <= 0 or up_vec[2] <= max(abs(up_vec[0]), abs(up_vec[1])):
        raise ValueError("Source rig must be Z-up")

    named_side_arms = (
        parsed[std_to_raw["UpperArm.L"]][3] == ".L"
        and parsed[std_to_raw["UpperArm.R"]][3] == ".R"
    )
    dx_arm = pos[std_to_raw["UpperArm.L"]][0] - pos[std_to_raw["UpperArm.R"]][0]
    dx_leg = pos[std_to_raw["UpperLeg.L"]][0] - pos[std_to_raw["UpperLeg.R"]][0]
    flip_z = False
    if named_side_arms:
        if dx_arm < 0 and dx_leg < 0:
            flip_z = True
    else:
        low_pts = body_pts[body_pts[:, 2] < body_pts[:, 2].min() + 0.08 * height]
        if len(low_pts) and np.median(low_pts[:, 1]) > foot_mid[1] + 0.01 * height:
            flip_z = True

    flip_mat = Matrix.Rotation(np.pi, 4, "Z") if flip_z else Matrix.Identity(4)
    if flip_z:
        pos = {name: np.array(flip_mat @ arm.matrix_world @ b.head_local) for name, b in by_name.items()}
        body_pts = (np.array(flip_mat.to_3x3()) @ body_pts.T).T
        x_mid = float(np.median([pos[b.name][0] for b in deform_bones]))

    # Ensure Left is on +X and Right is on -X.
    for group in (("UpperArm", "LowerArm", "Hand"), ("UpperLeg", "LowerLeg", "Foot")):
        if pos[std_to_raw[group[0] + ".L"]][0] < pos[std_to_raw[group[0] + ".R"]][0]:
            for role in group:
                std_to_raw[role + ".L"], std_to_raw[role + ".R"] = (
                    std_to_raw[role + ".R"],
                    std_to_raw[role + ".L"],
                )

    # 4. Hips: lowest common ancestor of Head and both thighs, with keyword/proximity fallback.
    if "Hips" not in std_to_raw:
        mid_thigh = 0.5 * (pos[std_to_raw["UpperLeg.L"]] + pos[std_to_raw["UpperLeg.R"]])
        lca = _lca(
            [
                by_name[std_to_raw["Head"]],
                by_name[std_to_raw["UpperLeg.L"]],
                by_name[std_to_raw["UpperLeg.R"]],
            ]
        )
        if lca is not None and lca.use_deform and lca.name not in used_raw:
            assign("Hips", lca)
        else:
            hip_cands = []
            for b in deform_bones:
                if b.name in used_raw:
                    continue
                sc = _role_score(b.name, parsed[b.name], "Hips", "")
                if sc > 0:
                    dist_pen = float(np.linalg.norm(pos[b.name] - mid_thigh)) / height * 5.0
                    hip_cands.append((sc - dist_pen, b))
            if hip_cands:
                hip_cands.sort(key=lambda x: x[0], reverse=True)
                assign("Hips", hip_cands[0][1])
            else:
                center = [
                    b
                    for b in deform_bones
                    if b.name not in used_raw
                    and abs(pos[b.name][0] - x_mid) < 0.08 * height
                    and not parsed[b.name][4]
                ]
                if center:
                    assign("Hips", min(center, key=lambda b: np.linalg.norm(pos[b.name] - mid_thigh)))

    missing = [req for req in REQUIRED_BONES if req not in std_to_raw]
    if missing:
        raise ValueError("Missing required bones: " + ", ".join(missing))

    # 5. Spine chain & Neck between Hips and Head.
    hips_bone = by_name[std_to_raw["Hips"]]
    head_bone = by_name[std_to_raw["Head"]]
    spine_chain = _deform_between(hips_bone, head_bone)
    if not spine_chain:
        # Detached-deform fallback (e.g. CloudRig / ARP): center deform bones between Hips and Head.
        z_lo = pos[hips_bone.name][2]
        z_hi = pos[head_bone.name][2]
        spine_chain = sorted(
            [
                b
                for b in deform_bones
                if b.name not in used_raw
                and not parsed[b.name][4]
                and not parsed[b.name][3]
                and abs(pos[b.name][0] - x_mid) < 0.05 * height
                and z_lo - 0.01 * height < pos[b.name][2] < z_hi - 0.01 * height
                and (
                    wsum.get(b.name, 0.0) > 0
                    or _role_score(b.name, parsed[b.name], "Neck", "") > 0
                )
            ],
            key=lambda b: pos[b.name][2],
        )
    arm_lca = _lca([by_name[std_to_raw["UpperArm.L"]], by_name[std_to_raw["UpperArm.R"]]])
    arm_z = 0.5 * (pos[std_to_raw["UpperArm.L"]][2] + pos[std_to_raw["UpperArm.R"]][2])
    neck_bones = []
    torso_bones = []
    for b in spine_chain:
        if b.name in used_raw:
            continue
        is_neck = _role_score(b.name, parsed[b.name], "Neck", "") > 0
        above_arms = (
            arm_lca is not None
            and arm_lca.use_deform
            and _hops_between(arm_lca, b) is not None
        ) or pos[b.name][2] > arm_z + 0.02 * height
        if is_neck or above_arms:
            neck_bones.append(b)
        else:
            torso_bones.append(b)
    if neck_bones and "Neck" not in std_to_raw:
        assign("Neck", neck_bones[0])
    if not (is_arp and ("Spine" in std_to_raw or "Chest" in std_to_raw)):
        if len(torso_bones) == 1:
            assign("Spine", torso_bones[0])
        elif len(torso_bones) == 2:
            assign("Spine", torso_bones[0])
            assign("Chest", torso_bones[1])
        elif len(torso_bones) >= 3:
            assign("Spine", torso_bones[0])
            assign("Spine2", torso_bones[-2])
            assign("Chest", torso_bones[-1])

    # 6. Optional Shoulder (clavicle), Toe, split "*2" bones, and Fingers.
    head_ancestors = {b.name for b in _ancestors(head_bone)} | {head_bone.name}
    for side in (".L", ".R"):
        ua = by_name[std_to_raw["UpperArm" + side]]
        cur = ua.parent
        while cur is not None and not cur.use_deform:
            cur = cur.parent
        if (
            "Shoulder" + side not in std_to_raw
            and cur is not None
            and cur.name not in used_raw
            and cur.name not in head_ancestors
            and cur.name != std_to_raw["Hips"]
        ):
            side_sign = 1.0 if side == ".L" else -1.0
            if (
                _role_score(cur.name, parsed[cur.name], "Shoulder", side) > 0
                or (pos[cur.name][0] - pos[hips_bone.name][0]) * side_sign > 0
            ):
                assign("Shoulder" + side, cur)
        if "Shoulder" + side not in std_to_raw:
            sh_cands = [
                (_role_score(b.name, parsed[b.name], "Shoulder", side), b)
                for b in deform_bones
                if b.name not in used_raw
                and not parsed[b.name][4]
                and _role_score(b.name, parsed[b.name], "Shoulder", side) > 0
                and np.linalg.norm(pos[b.name] - pos[ua.name]) < 0.25 * height
            ]
            if sh_cands:
                sh_cands.sort(key=lambda x: x[0], reverse=True)
                assign("Shoulder" + side, sh_cands[0][1])

        ft = by_name[std_to_raw["Foot" + side]]
        if "Toe" + side not in std_to_raw:
            toe_cands = [
                b
                for b in deform_bones
                if b.name not in used_raw
                and not any(t in ("end", "nub", "heel") for t in parsed[b.name][1])
                and (
                    _hops_between(ft, b) in (1, 2)
                    or (
                        _role_score(b.name, parsed[b.name], "Toe", side) > 0
                        and np.linalg.norm(pos[b.name] - pos[ft.name]) < 0.25 * height
                    )
                )
            ]
            if toe_cands:
                scored = [
                    (
                        _role_score(b.name, parsed[b.name], "Toe", side)
                        + (3.0 if wsum.get(b.name, 0.0) > 0 else -5.0)
                        + (1.5 if pos[b.name][1] < pos[ft.name][1] else -1.0),
                        b,
                    )
                    for b in toe_cands
                ]
                scored.sort(key=lambda x: x[0], reverse=True)
                if scored[0][0] > 0:
                    assign("Toe" + side, scored[0][1])

        for a, b_role in (
            ("UpperArm", "LowerArm"),
            ("LowerArm", "Hand"),
            ("UpperLeg", "LowerLeg"),
            ("LowerLeg", "Foot"),
        ):
            mid_name = a + "2" + side
            if mid_name in std_to_raw:
                continue
            ba = by_name[std_to_raw[a + side]]
            bb = by_name[std_to_raw[b_role + side]]
            between = [
                x
                for x in _deform_between(ba, bb)
                if x.name not in used_raw
            ]
            if len(between) == 1:
                assign(mid_name, between[0])
            elif not between:
                # Detached-deform split bone: direct deform child of A near midpoint(A, B).
                mid = 0.5 * (pos[ba.name] + pos[bb.name])
                seg = float(np.linalg.norm(pos[bb.name] - pos[ba.name]))
                kids = [
                    x
                    for x in deform_bones
                    if x.parent == ba
                    and x.name not in used_raw
                    and not parsed[x.name][4]
                    and np.linalg.norm(pos[x.name] - mid) < 0.35 * seg
                ]
                if len(kids) == 1:
                    assign(mid_name, kids[0])

        hand = by_name[std_to_raw["Hand" + side]]
        hand_desc = [
            b
            for b in deform_bones
            if b.name not in used_raw
            and not parsed[b.name][4]
            and (
                _hops_between(hand, b) is not None
                or (
                    parsed[b.name][3] in ("", side)
                    and np.linalg.norm(pos[b.name] - pos[hand.name]) < 0.22 * height
                )
            )
        ]
        for finger, keys_f in FINGER_KEYWORDS.items():
            matched = [
                b
                for b in hand_desc
                if b.name not in used_raw
                and any(k in parsed[b.name][1] or k in b.name.lower() for k in keys_f)
            ]
            if not matched:
                continue
            matched_set = {b.name for b in matched}
            roots = [
                b
                for b in matched
                if not any(a.name in matched_set for a in _ancestors(b))
            ]
            if len(roots) == 1:
                chain = [roots[0]]
                while True:
                    kids = [
                        b
                        for b in matched
                        if b.parent == chain[-1]
                        or (_hops_between(chain[-1], b) == 2 and not b.parent.use_deform)
                    ]
                    if not kids:
                        break
                    kids.sort(key=lambda b: wsum.get(b.name, 0.0), reverse=True)
                    chain.append(kids[0])
            else:
                # Detached finger deform bones: sort from hand outward.
                chain = sorted(
                    matched, key=lambda b: float(np.linalg.norm(pos[b.name] - pos[hand.name]))
                )
            # Drop trailing unweighted tip bone (e.g. Mixamo Index4 / Thumb4).
            while len(chain) > 3 and wsum.get(chain[-1].name, 0.0) <= 1e-6:
                chain.pop()
            if finger == "Thumb":
                labels = ["Proximal", "Intermediate", "Distal"]
            else:
                has_palm = len(chain) >= 4 or any(
                    k in parsed[chain[0].name][1] for k in ("palm", "meta", "metacarpal", "carpal")
                )
                labels = (["Palm"] if has_palm else []) + ["Proximal", "Intermediate", "Distal"]
            for bone_f, part in zip(chain, labels):
                assign(f"{finger} {part}{side}", bone_f)

    # 7. Build ordered standard list (Hips first, canonical humanoid hierarchy), then COR-* helpers.
    raw_to_std = {raw: std for std, raw in std_to_raw.items()}
    present = set(std_to_raw)
    std_parent = {std: _canonical_parent(std, present) for std in std_to_raw}

    names = []
    pa = []
    raw_list = []
    added = set()

    def emit(std):
        if std in added:
            return
        parent = std_parent[std]
        if parent is not None and parent not in added:
            emit(parent)
        added.add(std)
        pa.append(names.index(parent) if parent is not None else -1)
        names.append(std)
        raw_list.append(std_to_raw[std])

    emit("Hips")
    for std in std_to_raw:
        emit(std)

    arp_anc_map = {}
    if is_arp:
        for std_s, arp_s in ((".L", ".l"), (".R", ".r")):
            for raw_anc, std_p in (
                ("arm_twist" + arp_s, "UpperArm" + std_s),
                ("arm_stretch" + arp_s, "UpperArm" + std_s),
                ("forearm_stretch" + arp_s, "LowerArm" + std_s),
                ("forearm_twist" + arp_s, "LowerArm" + std_s),
                ("thigh_twist" + arp_s, "UpperLeg" + std_s),
                ("thigh_stretch" + arp_s, "UpperLeg" + std_s),
                ("leg_stretch" + arp_s, "LowerLeg" + std_s),
                ("leg_twist" + arp_s, "LowerLeg" + std_s),
            ):
                if std_p in present:
                    arp_anc_map[raw_anc] = std_p
        for raw_anc, std_p in (
            ("c_subneck_1.x", "Neck"),
            ("spine_03.x", "Chest"),
            ("spine_02.x", "Chest" if "Chest" in present else "Spine2"),
            ("spine_01.x", "Spine"),
            ("root.x", "Hips"),
        ):
            if std_p in present:
                arp_anc_map[raw_anc] = std_p

    def helper_parent(bone, side):
        cur = bone.parent
        while cur is not None:
            if cur.name in raw_to_std:
                return raw_to_std[cur.name]
            if cur.name in arp_anc_map:
                return arp_anc_map[cur.name]
            if cur.name.startswith(("ORG-", "MCH-")):
                def_cand = "DEF-" + cur.name[4:]
                if def_cand in raw_to_std:
                    return raw_to_std[def_cand]
            cur = cur.parent
        # Detached-deform helper: pick same-side mapped standard bone with deepest LCA, then nearest.
        cands = [
            std
            for std in present
            if not side or std.endswith(side) or not std.endswith((".L", ".R"))
        ]
        if side and any(std.endswith(side) for std in cands):
            cands = [std for std in cands if std.endswith(side)]

        def rank(std):
            anc = _lca([bone, by_name[std_to_raw[std]]])
            depth = len(_ancestors(anc)) + 1 if anc is not None else 0
            dist = float(np.linalg.norm(pos[bone.name] - pos[std_to_raw[std]]))
            return (depth, -dist)

        return max(cands, key=rank) if cands else "Hips"

    # Remaining weighted deform bones become COR-* helpers under their nearest mapped ancestor.
    used_names = set(names)
    for b in deform_bones:
        if b.name in raw_to_std or wsum.get(b.name, 0.0) <= 1e-6:
            continue
        side = parsed[b.name][3]
        parent = helper_parent(b, side)
        if not side and parent.endswith((".L", ".R")):
            side = parent[-2:]
        elif not side and abs(pos[b.name][0] - pos[hips_bone.name][0]) > 0.01 * height:
            side = ".L" if pos[b.name][0] > pos[hips_bone.name][0] else ".R"
        cname = _cor_name(b.name, side, used_names)
        pa.append(names.index(parent))
        names.append(cname)
        raw_list.append(b.name)

    lookup = {raw: i for i, raw in enumerate(raw_list)}
    src_world = flip_mat @ arm.matrix_world
    mat = np.array([np.array(src_world @ by_name[raw].matrix_local) for raw in raw_list])
    mat[:, :3, :3] /= np.linalg.norm(mat[:, :3, :3], axis=1, keepdims=True)

    # Extract body mesh points, faces, normalized weights, and driven pose shape keys.
    me = body.data
    me.calc_loop_triangles()
    body_xform = flip_mat @ body.matrix_world
    points = np.array([body_xform @ v.co for v in me.vertices])
    faces = np.array([list(t.vertices) for t in me.loop_triangles])
    weights = np.zeros((len(points), len(names)), np.float32)
    groups = [x.name for x in body.vertex_groups]
    driver_arms = [arm, ctrl_arm]
    if driver_col is not None:
        driver_arms.extend(o for o in driver_col.all_objects if o.type == "ARMATURE")
    keys = _driven_pose_keys(body, driver_arms, skip_bones=face_bones) if shapes else []
    masks = {k.vertex_group: np.zeros(len(points), "f") for k in keys if k.vertex_group}
    head_col = lookup.get(std_to_raw.get("Head", ""))
    for v in me.vertices:
        for g in v.groups:
            n = groups[g.group]
            if n in masks:
                masks[n][v.index] = g.weight
            if n in lookup and g.weight > 0:
                weights[v.index, lookup[n]] += g.weight
            elif n in fold_to_head and head_col is not None and g.weight > 0:
                weights[v.index, head_col] += g.weight

    row_sum = weights.sum(1)
    weighted = np.flatnonzero(row_sum > 1e-6)
    if not len(weighted):
        raise ValueError("Incomplete donor skin")
    unweighted = np.flatnonzero(row_sum <= 1e-6)
    if len(unweighted):
        kd = KDTree(len(weighted))
        for idx in weighted:
            kd.insert(points[idx], int(idx))
        kd.balance()
        for idx in unweighted:
            _, nearest, _ = kd.find(points[idx])
            weights[idx] = weights[nearest]
    weights /= weights.sum(1, keepdims=True)

    def coords(key):
        x = np.empty((len(points), 3), "f")
        key.data.foreach_get("co", x.ravel())
        return x

    linear = np.array(body_xform.to_3x3(), dtype=np.float32)
    delta = (
        np.array(
            [
                ((coords(k) - coords(k.relative_key)) @ linear.T)
                * (masks[k.vertex_group][:, None] if k.vertex_group else 1)
                for k in keys
            ],
            dtype=np.float32,
        )
        if keys
        else np.empty((0, len(points), 3), dtype=np.float32)
    )

    if len(pieces) > 1 and "Neck" in std_to_raw:
        patch = _neck_patch(
            arm,
            pieces[1],
            points,
            faces,
            lookup,
            keys,
            neck_raw=std_to_raw["Neck"],
            flip=flip_mat,
        )
        if patch is not None:
            extra_points, extra_faces, extra_weights, extra_delta = patch
            points = np.concatenate((points, extra_points))
            faces = np.concatenate((faces, extra_faces))
            weights = np.concatenate((weights, extra_weights))
            if keys:
                delta = np.concatenate((delta, extra_delta), axis=1)
            print(
                "Donor neck continuation",
                len(extra_points),
                "vertices,",
                len(extra_faces),
                "triangles",
                flush=True,
            )

    # Apply the same Z-180 flip to scene meshes returned to landmark extraction.
    if flip_z:
        for obj in pieces:
            old_world = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = flip_mat @ old_world
        bpy.context.view_layer.update()

    if is_rigify:
        ctrl, fk_props = _rigify_controls(by_name, std_to_raw)
        rig_kind = "rigify"
    elif is_arp:
        ctrl, fk_props = _arp_controls(by_name, std_to_raw)
        rig_kind = "arp"
    else:
        ctrl, fk_props = [], {}
        rig_kind = "general"
    mapping = {raw: names[idx] for raw, idx in lookup.items()}
    credit = str(bpy.context.scene.get("attribution") or GENERAL_CREDIT)
    print(
        "Source rig",
        arm.name,
        rig_kind,
        "body",
        body.name,
        "bones",
        len(names),
        "helpers",
        sum(1 for n in names if n.startswith("COR-")),
        "ctrl",
        len(ctrl),
        "keys",
        len(keys),
        "flipped" if flip_z else "",
        flush=True,
    )
    np.savez(
        out / "donor.npz",
        p=points,
        f=faces,
        w=weights,
        names=names,
        pa=pa,
        mat=mat,
        raw=raw_list,
        ctrl=ctrl if ctrl else np.empty((0, 3), dtype="<U1"),
        fk_props=json.dumps(fk_props) if fk_props else "",
        keys=[k.name for k in keys],
        mute=[k.mute for k in keys],
        delta=delta,
        prefix="Source_",
        credit=credit,
        src_arm=arm.name,
        src_ctrl_arm=ctrl_arm.name,
        src_driver_col=driver_col.name if driver_col is not None else "",
        src_body=body.name,
        src_world=np.array(src_world, dtype=np.float64),
        mapping=json.dumps(mapping),
    )
    return pieces


def extract(out, shapes, map_path=None):
    overrides = json.loads(Path(map_path).read_text(encoding="utf8")) if map_path else {}
    if (
        "RIG-rain" in bpy.data.objects
        and "GEO-rain-body" in bpy.data.objects
        and not overrides
    ):
        return _extract_rain(out, shapes)
    return _extract_general(out, shapes, overrides)

