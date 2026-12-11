# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Register surfaces, recover joint axes and transfer weights and local displacements."""

from pathlib import Path
import json, sys
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import eye, coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from wrapfit import fit_surface, SurfaceQuery
from geometry import edges, bary, vnormals, swing, follow_lift
from joint_refine import solve as silhouette
from shoulder_position import locate_shoulders
from shoulder_sections import anchor_surface, paired_sections


def graph(f, n):
    e = edges(f)
    a = coo_matrix((np.ones(len(e)), e.T), shape=(n, n)).tocsr()
    return a + a.T


def weld(p, f):
    _, idx, inv = np.unique(p.round(6), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    u = p[idx]
    g = inv[f]
    a, b, c = u[g].transpose(1, 0, 2)
    return u, g[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-12], inv


def ring(v, f, fit, pivot, radius, axis):
    e = edges(f)
    d = v[:, axis] - pivot[axis]
    a, b = e[(d[e[:, 0]] > 0) != (d[e[:, 1]] > 0)].T
    t = (d[a] / (d[a] - d[b]))[:, None]
    near = np.linalg.norm(v[a] + t * (v[b] - v[a]) - pivot, axis=1) < radius
    return (fit[a] + t * (fit[b] - fit[a]))[near]


SPLIT = [
    ("UpperLeg", "LowerLeg"),
    ("LowerLeg", "Foot"),
    ("UpperArm", "LowerArm"),
    ("LowerArm", "Hand"),
]


def align(v, f, res, u, g, src, mat, names, dst, probe, parents=None, is_rain=True):
    ix = names.index
    notes = {}
    x = np.array([dst[s + "_hip"][0] for s in ("Left", "Right")])
    # Exclude hanging wrists without assuming a particular avatar size.
    keep = (abs(u[g, 0] - x.mean()) < 1.35 * np.ptp(x)).all(1)
    try:
        pivots, _ = silhouette(u, g[keep], dst)
    except ValueError as err:
        notes["fallback"] = str(err)
        pivots = {}
    rest = src[:, :3, 3]
    for side, tag in [("Left", ".L"), ("Right", ".R")]:
        for joint, end, axis in [("UpperArm", "LowerArm", 0), ("LowerLeg", "Foot", 2)]:
            k = ix(joint + tag)
            j = ix(end + tag)
            span = np.linalg.norm(rest[k] - rest[j])
            band = ring(v, f, res, rest[k], span * 0.32, axis)
            if len(band) < 6:
                continue
            notes[joint + tag] = dict(
                band_center=np.median(band, 0).tolist(), initial=mat[k, :3, 3].tolist()
            )
            if joint != "LowerLeg" or joint + tag not in pivots:
                continue
            info = notes[joint + tag]
            p = pivots[joint + tag]
            z = np.median(band[:, 2])
            seed = dst[side + "_knee"][2]
            radius = np.median(
                np.linalg.norm(band[:, :2] - np.median(band[:, :2], axis=0), axis=1)
            )
            info.update(
                silhouette=float(p[2]), landmark=float(seed), radius=float(radius)
            )
            # Use a three-way median only when the cross-section supports a local adjustment.
            agree = max(abs(z - p[2]), abs(seed - p[2])) < radius * 0.5
            if agree:
                p[2] = np.median([p[2], seed, z])
                # Apply the residual on the surface as well. A compact, smooth field
                # keeps the foot, opposite leg and upper thigh unchanged.
                distance = np.linalg.norm(v - rest[k], axis=1) / (0.65 * span)
                falloff = np.maximum(0, 1 - distance**2) ** 2
                opposite = (v[:, 0] - rest[ix("Hips"), 0]) * (
                    rest[k, 0] - rest[ix("Hips"), 0]
                ) <= 0
                falloff[opposite] = 0
                mask = falloff > 0
                shifted = res[mask].copy()
                shifted[:, 2] += (p[2] - z) * falloff[mask]
                moved = probe.probe(shifted).location
                orig = probe.probe(res[mask]).location
                trial = res.copy()
                trial[mask] += moved - orig

                def normal(a):
                    a, b, c = a[f].transpose(1, 0, 2)
                    return np.cross(b - a, c - a)

                normal0 = normal(res)
                normal1 = normal(trial)
                accepted = bool(np.all(np.sum(normal0 * normal1, axis=1) >= 0))
                if accepted:
                    res[:] = trial
                info.update(surface_adjusted=accepted)
            info.update(
                consensus=bool(agree),
                axis=float(p[2]),
                band_after=float(
                    np.median(ring(v, f, res, rest[k], span * 0.32, 2)[:, 2])
                ),
            )
    for n, p in pivots.items():
        k = ix(n)
        offset = p - mat[k, :3, 3]
        mat[k, :3, 3] = p
        for i, child in enumerate(names):
            if is_rain:
                move = child.endswith(n[-2:]) and (
                    (
                        n.startswith("LowerLeg")
                        and child.startswith(("COR-ShinCap", "COR-Shin_Top"))
                    )
                    or (n.startswith("Foot") and child.startswith("COR-Shin_Bot"))
                )
            else:
                move = child.startswith("COR-") and parents is not None and parents[i] == k
            if move:
                mat[i, :3, 3] += offset
    for tag in (".L", ".R"):
        for a, b in SPLIT:
            mid = a + "2" + tag
            if mid in names:
                mat[ix(mid), :3, 3] = (
                    mat[ix(a + tag), :3, 3] + mat[ix(b + tag), :3, 3]
                ) / 2
    return notes


def place(mat, names, parents, name, point):
    """Put a joint on an artist's point and carry its helper bones with it."""
    k = names.index(name)
    offset = point - mat[k, :3, 3]
    mat[k, :3, 3] = point
    for i, child in enumerate(names):
        if child.startswith("COR-") and (
            parents[i] == k
            or child.endswith(name[-2:])
            and (
                name.startswith("LowerLeg")
                and child.startswith(("COR-ShinCap", "COR-Shin_Top"))
                or name.startswith("Foot")
                and child.startswith("COR-Shin_Bot")
            )
        ):
            mat[i, :3, 3] += offset
    for tag in (".L", ".R"):
        for a, b in SPLIT:
            mid = a + "2" + tag
            if mid in names:
                mat[names.index(mid), :3, 3] = (
                    mat[names.index(a + tag), :3, 3] + mat[names.index(b + tag), :3, 3]
                ) / 2


def transport(v, f, res, delta):
    a = graph(f, len(v))
    k = (a @ a + a).tocsr()
    k.data[:] = 1
    k = diags(1 / np.maximum(1, k.sum(1).A1)) @ k

    def cov(y, x):
        return (k @ (y[:, :, None] * x[:, None, :]).reshape(len(x), 9)).reshape(
            -1, 3, 3
        ) - (k @ y)[:, :, None] * (k @ x)[:, None, :]

    U, S, V = np.linalg.svd(cov(res, v))
    U[:, :, 2] *= np.sign(np.linalg.det(U @ V))[:, None]
    ratio = S.sum(1) / np.maximum(1e-15, np.trace(cov(v, v), axis1=1, axis2=2))
    typical = np.median(ratio)
    transform = (U @ V) * np.clip(ratio, 0.5 * typical, 2 * typical)[:, None, None]
    return (transform @ delta.transpose(0, 2, 1)).swapaxes(1, 2).reshape(len(v), -1)


def main(out):
    def data(n):
        return dict(np.load(out / (n + ".npz")))

    def read(n):
        return json.loads((out / (n + ".json")).read_text())

    d, t = data("donor"), data("target")
    cfg = read("config")
    src, dst = read("source"), read("target")
    names = d["names"].tolist()
    ix = names.index
    keys = [k for k in src if k in dst and not ("normal" in k or "thumb_side" in k)]
    s, x = [np.array([m[k] for k in keys]) for m in [src, dst]]
    warp = RBFInterpolator(s, x, kernel="thin_plate_spline", smoothing=0.00015)
    ids = t["idx"]
    p = t["p"]
    size = np.ptp(p[ids, 2])
    center = p[ids].mean(0)
    v, f, a = weld(d["p"], d["f"])
    u, g, b = weld((p[ids] - center) / size, np.searchsorted(ids, t["f"]))
    w = np.zeros((len(v), len(names)))
    np.add.at(w, a, d["w"])
    w /= w.sum(1)[:, None]
    init = (warp(v) - center) / size
    mat = d["mat"].copy()
    mat[:, :3, 3] = warp(mat[:, :3, 3])
    world = u * size + center
    positions, shoulder_info = locate_shoulders(
        v, f, world, g, src, dst, d["mat"], mat, names
    )
    if (out / "pivots.json").exists():
        # The second lift turned the arm about the fitted joint; keep that point.
        for side, pivot in read("pivots").items():
            name = "UpperArm" + {"Left": ".L", "Right": ".R"}[side]
            if "target_axilla" in shoulder_info[name]:
                positions[name] = np.array(pivot["pivot"])
                shoulder_info[name]["pinned_to_lift_pivot"] = True
    pins = {}
    parent = {n: names[d["pa"][k]] for k, n in enumerate(names) if k}
    if (out / "joints.json").exists():
        # Joints an artist placed on the finished rig, kept in the input pose.
        # Raise them with this pass's lift; they are final and the fit follows.
        pins = follow_lift(read("joints"), parent, read("rest_pose"))
        for name, point in pins.items():
            if "target_axilla" in shoulder_info.get(name, {}):
                positions[name] = point
                shoulder_info[name]["placed_by_artist"] = True
    held = {}
    if (out / "keep.json").exists():
        # Joints the artist left alone on the finished rig. They return to where
        # they were after the fit and do not steer it.
        held = follow_lift(read("keep"), parent, read("rest_pose"))
    pairs, radii = [], []
    for name, position in positions.items():
        side = name[-2:]
        joint, elbow = ix(name), ix("LowerArm" + side)
        info = shoulder_info[name]
        mat[joint, :3, 3] = position
        source_axis = d["mat"][elbow, :3, 3] - d["mat"][joint, :3, 3]
        target_axis = mat[elbow, :3, 3] - position
        rotation = swing(source_axis, target_axis)
        ratio = info["target_radius"] / info["source_radius"]
        is_rain = str(d["prefix"]) == "Rain_" if "prefix" in d else True
        src_len = float(np.linalg.norm(source_axis))
        dst_len = float(np.linalg.norm(target_axis))
        unit_src = source_axis / src_len if src_len > 1e-6 else np.zeros(3)
        len_ratio = dst_len / src_len if src_len > 1e-6 else ratio
        for child in np.flatnonzero(d["pa"] == joint):
            if names[child].startswith("COR-"):
                offset = d["mat"][child, :3, 3] - d["mat"][joint, :3, 3]
                if is_rain:
                    mat[child, :3, 3] = position + ratio * (rotation @ offset)
                else:
                    axial = float(np.dot(offset, unit_src)) * unit_src
                    radial = offset - axial
                    mat[child, :3, 3] = position + rotation @ (
                        len_ratio * axial + ratio * radial
                    )
        source_section = (
            v,
            f,
            np.array(info["source_axilla"]),
            d["mat"][joint, :3, 3],
            d["mat"][elbow, :3, 3],
            np.asarray(src["neck"]),
            info["source_radius"],
        )
        target_section = (
            world,
            g,
            np.array(info["target_axilla"]),
            position,
            mat[elbow, :3, 3],
            np.asarray(dst["neck"]),
            info["target_radius"],
        )
        landmarks = paired_sections(source_section, target_section)
        info["surface_handles"] = len(landmarks)
        pairs.extend(landmarks)
        radii.extend([info["source_radius"]] * len(landmarks))
    if pins:
        # Slide the starting surface with the placed joints so the weight borders
        # arrive with them. Every other main joint holds its neighbourhood still.
        split = {a + "2" + tag for a, _ in SPLIT for tag in (".L", ".R")}
        order = sorted(
            (n for n in names if not n.startswith("COR-") and n not in split),
            key=lambda n: n not in pins,
        )
        base = np.array([mat[ix(n), :3, 3] for n in order])
        move = np.array([pins[n] - mat[ix(n), :3, 3] if n in pins else 0 * base[0] for n in order])
        _, first = np.unique(base.round(6), axis=0, return_index=True)
        field = RBFInterpolator(base[first], move[first], kernel="thin_plate_spline")
        init = init + field(init * size + center) / size
    constraints = eye(len(v), format="csr")
    destinations = init
    if pairs:
        init, constraints, destinations = anchor_surface(
            init, constraints, pairs, v, radii, center, size
        )
    q = SurfaceQuery(u, g, candidates=16)
    print("Registration", len(keys), len(v), len(u), size, flush=True)
    res, hist = fit_surface(
        v,
        f,
        init,
        constraints,
        destinations,
        lambda y: q.probe(y).location,
        iterations=12,
        smoothness=3.5,
        landmark_weight=0.012,
        attraction=0.65,
    )
    u = u * size + center
    res = res * size + center
    is_rain = (str(d["prefix"]) if "prefix" in d else "Rain_") == "Rain_"
    report = align(
        v, f, res, u, g, d["mat"], mat, names, dst, SurfaceQuery(u, g), d["pa"], is_rain
    )
    report["shoulder_position"] = shoulder_info
    for name, point in {**held, **pins}.items():
        place(mat, names, d["pa"], name, point)
    report["placed_joints"] = sorted(pins)
    pr = SurfaceQuery(res, f, candidates=24).probe(u)
    tri = f[pr.face]
    B = np.clip(bary(res[tri], pr.location), 0, 1)
    B /= np.maximum(1e-12, B.sum(1)[:, None])

    def interpolate(array):
        return sum(B[:, k, None] * array[tri[:, k]] for k in range(3))

    weights = interpolate(w)
    cos = np.sum(vnormals(u, g) * interpolate(vnormals(res, f)), 1)
    bad = (pr.distance > 0.006 * size) | (cos < -0.05)
    # Detect abrupt changes across short edges using the mapped rest surface,
    # independent of a particular pose, joint name or animation.
    e = edges(g)
    corr = interpolate(v)

    def length(x):
        return np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)

    lengths = length(u)
    stretch = length(corr) * size / np.ptp(v[:, 2])
    outliers = (stretch > 3 * np.maximum(lengths, np.median(lengths) * 0.5)) & (
        length(weights) > 0.15
    )
    bad[e[outliers].ravel()] = True
    adj = graph(g, len(u))
    L = diags(adj.sum(1).A1) - adj
    if bad.all():
        raise ValueError("No trusted correspondences")
    if bad.any():
        solver = splu((L[bad][:, bad] + eye(bad.sum()) * 0.003).tocsc())

        def repair(y):
            y[bad] = solver.solve(-(L[bad][:, ~bad] @ y[~bad]) + 0.003 * y[bad])

        repair(weights)
    weights = np.maximum(weights, 0)
    weights /= weights.sum(1)[:, None]
    report["target_rest_pose"] = read("rest_pose")
    morph = np.empty((0, len(ids), 3), dtype="f")
    if cfg["shape_keys"] and len(d["keys"]):
        delta = np.zeros((len(v), len(d["keys"]), 3))
        np.add.at(delta, a, d["delta"].transpose(1, 0, 2))
        delta /= np.bincount(a)[:, None, None]
        raw = interpolate(transport(v, f, res, delta))
        if bad.any():
            repair(raw)
        morph = raw.reshape(len(u), -1, 3)[b].transpose(1, 0, 2).astype("f")
    # Bind other mesh objects to the registered body. Head attachments stay rigid.
    dest = np.zeros((len(p), len(names)), dtype="f")
    dest[ids] = weights[b]
    extra = np.setdiff1d(np.arange(len(p)), ids)
    if len(extra):
        dist, nearest = cKDTree(u).query(p[extra])
        dest[extra] = weights[nearest]
        # An object lying mostly above the neck is a head attachment. In any other
        # object a sleeve on a raised arm can reach neck height; it stays on the arm.
        above = p[:, 2] > dst["neck"][2]
        owner = np.repeat(np.arange(len(t["counts"])), t["counts"])
        mostly = np.bincount(owner, above) > t["counts"] / 2
        limb = np.zeros(len(names), bool)
        for i in range(len(names)):
            j = i
            while j >= 0 and not names[j].startswith("UpperArm"):
                j = d["pa"][j]
            limb[i] = j >= 0
        on_arm = dest[extra][:, limb].sum(1) > dest[extra][:, ~limb].sum(1)
        rigid = above[extra] & (mostly[owner[extra]] | ~on_arm)
        head = extra[rigid & (dist > size * 1e-6)]
        dest[head] = 0
        dest[head, ix("Head")] = 1
    if not cfg["helpers"]:
        for i, n in enumerate(names):
            if n.startswith("COR-"):
                # Shin_Top hangs under the shin but turns with the thigh.
                j = (
                    ix("UpperLeg" + n[-2:])
                    if is_rain and "Shin_Top" in n and n.endswith((".L", ".R"))
                    else d["pa"][i]
                )
                dest[:, j] += dest[:, i]
                dest[:, i] = 0
    dest[dest < 1e-6] = 0
    dest /= dest.sum(1)[:, None]
    if not np.isfinite(morph).all() or not np.allclose(dest.sum(1), 1):
        raise ValueError("Invalid transfer")
    cal = np.tile(np.eye(3), (len(names), 1, 1))
    for side in (".L", ".R"):
        for start, end in [("UpperArm", "LowerArm"), ("LowerArm", "Hand")]:
            i, j = ix(start + side), ix(end + side)

            def vec(m):
                return m[j, :3, 3] - m[i, :3, 3]

            cal[i] = swing(vec(d["mat"]), vec(mat))
            if (start + "2" + side) in names:
                cal[ix(start + "2" + side)] = cal[i]
        for i, n in enumerate(names):
            if n.endswith(side) and (n.startswith("Hand") or " " in n):
                cal[i] = cal[ix("LowerArm" + side)]
    report.update(
        helpers=cfg["helpers"],
        shape_keys=cfg["shape_keys"],
        landmarks=len(keys),
        body_vertices=len(ids),
        uncertain=int(bad.sum()),
        discontinuous_edges=int(outliers.sum()),
        surface_mm_p50_p95_p99=np.percentile(pr.distance * 1000, [50, 95, 99]).tolist(),
        arm_angles_rad=Rotation.from_matrix(cal[[ix("UpperArm.L"), ix("UpperArm.R")]])
        .magnitude()
        .tolist(),
    )
    print(json.dumps(report), flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    np.savez(out / "rig.npz", weights=dest, morph=morph, cal=cal, mat=mat)


if __name__ == "__main__":
    main(Path(sys.argv[-1]))
