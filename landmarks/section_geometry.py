# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Independent axial section geometry for an upright medial skeleton seed.

No anatomical ratio table is used. Sampling resolution follows the analysis
grid; persistence is measured against surface edge spacing (two-sample feature
resolution). This geometric model is not asserted to be a published anatomical
joint detector. The global optimizer remains Baran & Popovic (SIGGRAPH 2007).
"""

import numpy as np

try:
    from parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS


def neck_section(vertices, triangles):
    """Highest resolved interior width/depth bottleneck below the cranial bulge.

    Coordinates are (lateral, up, forward). The geometric mean of lateral/depth
    spans measures section size without treating long T-pose arms as neck width.
    A candidate must have a wider section on both sides, by more than two mean
    source-edge spacings. Failure leaves the public template as the sole seed.
    """
    v = np.asarray(vertices, float)
    f = np.asarray(triangles, int)
    edge = np.unique(
        np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1),
        axis=0,
    )
    spacing = float(np.median(np.linalg.norm(v[edge[:, 0]] - v[edge[:, 1]], axis=1)))
    a = v[edge[:, 0]]
    b = v[edge[:, 1]]
    dy = b[:, 1] - a[:, 1]
    low, high = float(v[:, 1].min()), float(v[:, 1].max())
    heights = np.linspace(low, high, DEFAULTS.analysis_grid_cells + 2)[1:-1]
    sizes = []
    for height in heights:
        crossed = (
            (np.minimum(a[:, 1], b[:, 1]) <= height)
            & (np.maximum(a[:, 1], b[:, 1]) > height)
            & (dy != 0)
        )
        if crossed.sum() < 3:
            sizes.append(0.0)
            continue
        fraction = (height - a[crossed, 1]) / dy[crossed]
        section = a[crossed] + fraction[:, None] * (b[crossed] - a[crossed])
        span = np.ptp(section[:, [0, 2]], axis=0)
        sizes.append(float(np.sqrt(np.prod(span))))
    taps = DEFAULTS.neck_smoothing_taps
    smooth = np.convolve(
        np.pad(sizes, (taps // 2, taps // 2), mode="edge"),
        np.ones(taps) / taps,
        mode="valid",
    )
    candidates = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] > 0 and smooth[i] <= smooth[i - 1] and smooth[i] < smooth[i + 1]:
            prominence = (
                min(float(max(smooth[:i])), float(max(smooth[i + 1 :]))) - smooth[i]
            )
            if prominence > 2 * spacing:
                candidates.append((i, float(prominence)))
    receipt = {
        "method": "highest_resolved_axial_bottleneck",
        "edge_spacing": spacing,
        "heights": heights.tolist(),
        "section_sizes": list(map(float, sizes)),
        "candidates": [
            {"height": float(heights[i]), "prominence": p} for i, p in candidates
        ],
    }
    if not candidates:
        return None, {**receipt, "status": "no_resolved_bottleneck"}
    i, prominence = candidates[-1]
    return float(heights[i]), {
        **receipt,
        "status": "measured",
        "height": float(heights[i]),
        "prominence": prominence,
    }


def adapt_public_template(
    public, canonical_vertices, canonical_triangles, *, measured_section=None
):
    height, receipt = (
        neck_section(canonical_vertices, canonical_triangles)
        if measured_section is None
        else measured_section
    )
    if height is None:
        return None, receipt
    q = {name: np.array(p, float) for name, p in public.items()}
    cloud = np.array(list(q.values()))
    native_span = float(np.ptp(cloud, axis=0).max())
    v = np.asarray(canonical_vertices, float)
    span = float(np.ptp(v, axis=0).max())
    # The library normalizes mesh and template about the same unit-cube centre.
    centre = (cloud.min(0) + cloud.max(0)) / 2
    normalized_height = (
        centre[1] + (height - (v[:, 1].min() + v[:, 1].max()) / 2) * native_span / span
    )
    neck = (q["shoulders"] + q["head"]) / 2
    bottom = min(q["lfoot"][1], q["rfoot"][1])
    ratio = float((normalized_height - bottom) / (neck[1] - bottom))
    if ratio <= 0:
        return None, {**receipt, "status": "invalid_body_extent"}
    for name, point in q.items():
        if name != "head":
            point[1] = bottom + (point[1] - bottom) * ratio
            point[[0, 2]] = centre[[0, 2]] + (point[[0, 2]] - centre[[0, 2]]) * ratio
    neck[1] = normalized_height
    q["neck"] = neck
    return q, {
        **receipt,
        "normalized_neck_height": float(normalized_height),
        "body_scale": ratio,
    }
