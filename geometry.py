# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
import numpy as np


def edges(F):
    e = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1)
    return np.unique(e, axis=0)


def vnormals(P, F):
    t = P[F]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)


def bary(tri, x):
    """barycentric of points x in triangles tri (n,3,3)."""
    v0 = tri[:, 1] - tri[:, 0]
    v1 = tri[:, 2] - tri[:, 0]
    v2 = x - tri[:, 0]
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1)
    d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    b1 = (d11 * d20 - d01 * d21) / den
    b2 = (d00 * d21 - d01 * d20) / den
    return np.c_[1 - b1 - b2, b1, b2]


def un(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def swing(a, b):
    """minimal rotation taking a to b, (F,3) -> (F,3,3)"""
    a, b = un(a), un(b)
    ax = np.cross(a, b)
    s = np.linalg.norm(ax, axis=-1)
    ang = np.arctan2(s, (a * b).sum(-1))
    from scipy.spatial.transform import Rotation as Rot

    return Rot.from_rotvec(
        ax / np.maximum(s, 1e-12)[..., None] * ang[..., None]
    ).as_matrix()


def follow_lift(joints, parent, lift, inverse=False):
    """Carry arm joints with the surface that the rest-pose lift raised.

    joints maps bone names to points, parent maps each bone to its parent's name.
    The shoulder joint is the pivot and stays. With inverse, return raised joints
    to the input pose.
    """
    moved = {}
    for name, point in joints.items():
        point = np.asarray(point, dtype=float)
        info = lift.get({".L": "Left", ".R": "Right"}.get(name[-2:]), {})
        above, j = [], name
        while j in parent:
            j = parent[j]
            above.append(j)
        if info.get("adjusted") and "LowerArm" + name[-2:] in above:
            turn = np.array(info["forearm_rotation"])
            start, end = np.array(info["elbow_pivot"]), np.array(info["raised_elbow"])
        elif info.get("adjusted") and "UpperArm" + name[-2:] in above:
            turn = np.array(info["upper_rotation"])
            start = end = np.array(info["pivot"])
        else:
            moved[name] = point
            continue
        moved[name] = (
            start + turn.T @ (point - end) if inverse else end + turn @ (point - start)
        )
    return moved
