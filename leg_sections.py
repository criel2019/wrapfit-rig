# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
import numpy as np


def sections(v, f, hip, side):
    # Leg in normalized Z-up coordinates. Sample exact triangle edges, independent of mesh density.
    edge = np.unique(
        np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
    )
    a, b = v[edge].transpose(1, 0, 2)
    ok = ((a[:, 0] * side >= 0) | (b[:, 0] * side >= 0)) & (
        abs(a[:, 2] - b[:, 2]) > 1e-10
    )
    a, b = a[ok], b[ok]
    bot = v[:, 2].min()
    H = hip[2] - bot
    z = bot + H * np.linspace(0.01, 1.16, 231)
    vals = []
    for h in z:
        k = (a[:, 2] - h) * (b[:, 2] - h) <= 0
        t = (h - a[k, 2]) / (b[k, 2] - a[k, 2])
        q = a[k, :2] + t[:, None] * (b[k, :2] - a[k, :2])
        q[:, 0] *= side
        q = q[q[:, 0] >= 0]
        if not len(q):
            raise ValueError("no section")
        vals.append([*q.min(0), *q.max(0), len(q)])
    arr = np.array(vals)
    return z, arr
