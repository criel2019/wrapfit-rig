# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Hip-socket and pelvic-root height from the observed crotch junction.

The global embedding and the proximal limb-axis refinement place each hip
socket laterally but keep the embedding's height. When the analysis volume
fuses the inner thighs, that height can lie below the crotch, inside the upper
thigh. The symmetry pass then rejects the off-midline pelvic root, because its
midline projection falls in the gap between the legs. Artist-rigged humanoid
references place the upper-leg pivots above the crotch apex by roughly one
leg-top section radius and keep the Hips root on the midline near that line.

This module measures the crotch apex and the two leg-top sections on the
ORIGINAL body surface. It raises hip sockets that sit below
``apex + hip_socket_above_crotch_radius * radius`` to that height, and it never
lowers them. It differs from the rejected trunk-morphology root relocation in
``anatomical_sections``. That relocation moved the root to a larger abdominal
clearance volume and carried the sockets with it. This rule is anchored to the
observed leg junction, requires two separate leg sections below the apex and
one body section across the midline above it, and leaves the input unchanged
when any gate or the original-surface containment check fails.
"""

import numpy as np

try:
    from .parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS


def _unresolved(receipt, reason, **detail):
    receipt.update(status="unresolved", reason=reason, **detail)
    return receipt


def _contained(points, surface, support_surface):
    """Same acceptance as the central symmetry projection.

    An open seam marks a whole component as ambiguous. A reliable outside view
    rejects; otherwise two enclosing original views plus the closed analysis
    volume, or all three original views without one, confirm the pivot.
    """
    audit = surface.audit(points)
    support = support_surface.audit(points) if support_surface is not None else None
    result = {}
    for name in points:
        joint = audit["joints"][name]
        views = joint["axes"].values()
        reliable_outside = any(
            not v["enclosed"] and not v["ambiguous_components"] for v in views
        )
        enclosed = sum(bool(v["enclosed"]) for v in views)
        supported = (
            support is not None and support["joints"][name]["status"] == "inside"
        )
        ok = joint["status"] == "inside" or (
            not reliable_outside
            and (enclosed >= 2 and supported if support is not None else enclosed == 3)
        )
        result[name] = {
            "original_status": joint["status"],
            "original_enclosed_axes": enclosed,
            "reliable_outside_view": reliable_outside,
            "analysis_volume_inside": supported if support is not None else None,
            "accepted": bool(ok),
        }
    return result


def place_pelvic_pivots(
    points,
    vertices,
    triangles,
    *,
    frame,
    symmetry,
    surface,
    support_surface=None,
    protected=(),
):
    """Return ``(points, receipt)``; unresolved inputs are returned unchanged.

    ``frame`` maps world to the solver's lateral(+left)/posterior/up frame,
    ``surface`` is the original-body ``JointSurface`` in world coordinates.
    """
    try:
        from .joint_surface import JointSurface
    except ImportError:
        from joint_surface import JointSurface
    names = (
        "Left_hip",
        "Right_hip",
        "Left_knee",
        "Right_knee",
        "pelvis",
        "spine",
        "chest",
    )
    receipt = {
        "method": "observed_crotch_apex_and_leg_top_sections",
        "coordinate_system": "lateral X (+left), posterior Y, up Z",
        "surface": "original body triangles",
        "moved": [],
        "original_mesh_changed": False,
        "anatomical_position_accepted": False,
        "parameters": {
            key: getattr(DEFAULTS, key)
            for key in (
                "hip_socket_above_crotch_radius",
                "hip_socket_inset_radius",
                "crotch_sweep_samples",
                "crotch_section_height_fraction",
                "crotch_section_radius_ratio",
            )
        },
    }
    if any(name not in points for name in names):
        return points, _unresolved(receipt, "missing_pelvic_or_leg_landmarks")
    fixed = sorted(set(protected) & {"Left_hip", "Right_hip", "pelvis"})
    if fixed:
        return points, _unresolved(
            receipt, "source_or_artist_joints_preserved", preserved=fixed
        )
    frame = np.asarray(frame, dtype=float)
    local_vertices = np.asarray(vertices, dtype=float) @ frame
    local_surface = (
        surface
        if np.allclose(frame, np.eye(3))
        else JointSurface(local_vertices, triangles)
    )
    P = {name: np.asarray(points[name], dtype=float) @ frame for name in names}
    height = float(np.ptp(local_vertices[:, 2]))
    section = DEFAULTS.crotch_section_height_fraction * height
    plane = symmetry.get("plane_estimation", {}).get("supported", False)
    # The symmetry normal is the solver's left axis, so the plane offset is the
    # local lateral coordinate of the midline.
    sweep_midline = (
        float(symmetry["offset"])
        if plane
        else float((P["Left_hip"][0] + P["Right_hip"][0]) / 2)
    )
    z0 = float(max(P["Left_knee"][2], P["Right_knee"][2]) + section)
    top = float(P["chest"][2])
    if top <= z0:
        return points, _unresolved(receipt, "chest_not_above_knees")
    band = local_vertices[(local_vertices[:, 2] > z0) & (local_vertices[:, 2] < top)]
    if not len(band):
        return points, _unresolved(receipt, "no_surface_between_knees_and_chest")
    # Lowest underside crossed by an upward ray from the inter-knee gap: the
    # crotch apex. Lines starting inside a body part are not between the legs.
    apex = None
    for y in np.linspace(
        band[:, 1].min(), band[:, 1].max(), DEFAULTS.crotch_sweep_samples
    ):
        intervals = local_surface.axis_intervals((sweep_midline, y, z0), 2)["intervals"]
        if any(
            lo - local_surface.tolerance <= z0 <= hi + local_surface.tolerance
            for lo, hi in intervals
        ):
            continue
        above = [lo for lo, hi in intervals if z0 < lo < top]
        if above and (apex is None or min(above) < apex[1]):
            apex = (float(y), float(min(above)))
    if apex is None:
        return points, _unresolved(receipt, "no_crotch_apex_between_the_legs")
    y_apex, z_apex = apex
    receipt["crotch_apex"] = [sweep_midline, y_apex, z_apex]
    below = local_surface.axis_intervals((sweep_midline, y_apex, z_apex - section), 0)[
        "intervals"
    ]
    left = [iv for iv in below if iv[0] >= sweep_midline]
    right = [iv for iv in below if iv[1] <= sweep_midline]
    if not left or not right:
        return points, _unresolved(
            receipt, "two_leg_sections_not_observed_below_apex", sections=below
        )
    (l0, l1), (r0, r1) = left[0], right[-1]
    rL, cL, rR, cR = (l1 - l0) / 2, (l0 + l1) / 2, (r1 - r0) / 2, (r0 + r1) / 2
    receipt["leg_top_sections"] = {
        "height": z_apex - section,
        "left": {"center": cL, "radius": rL},
        "right": {"center": cR, "radius": rR},
    }
    if min(rL, rR) <= local_surface.tolerance or max(
        rL, rR
    ) > DEFAULTS.crotch_section_radius_ratio * min(rL, rR):
        return points, _unresolved(receipt, "leg_top_sections_not_comparable")
    across = local_surface.axis_intervals(
        (sweep_midline, y_apex, z_apex + section / 2), 0
    )["intervals"]
    if not any(lo < sweep_midline < hi for lo, hi in across):
        # A skirt hem or a gap above the apex is not the leg junction.
        return points, _unresolved(
            receipt, "no_body_section_across_midline_above_apex", sections=across
        )
    radius = (rL + rR) / 2
    target = z_apex + DEFAULTS.hip_socket_above_crotch_radius * radius
    current = float((P["Left_hip"][2] + P["Right_hip"][2]) / 2)
    receipt.update(
        target_hip_height=target,
        hip_height_before=current,
        hip_height_before_per_radius=(current - z_apex) / radius,
    )
    if current >= target:
        receipt.update(status="unchanged", reason="hip_sockets_already_above_junction")
        return points, receipt
    midline = sweep_midline if plane else (cL + cR) / 2
    Q = {
        "Left_hip": np.array(
            (cL - DEFAULTS.hip_socket_inset_radius * rL, P["Left_hip"][1], target)
        ),
        "Right_hip": np.array(
            (cR + DEFAULTS.hip_socket_inset_radius * rR, P["Right_hip"][1], target)
        ),
    }
    if target <= max(P["Left_knee"][2], P["Right_knee"][2]):
        return points, _unresolved(receipt, "raised_hips_not_above_knees")
    pz, sz, cz = P["pelvis"][2], P["spine"][2], P["chest"][2]
    if pz < target:
        Q["pelvis"] = np.array((midline, P["pelvis"][1], target))
        if "spine" not in protected:
            # Keep the spine's fraction of the pelvis-chest span.
            fraction = (sz - pz) / (cz - pz) if pz < sz < cz else None
            if fraction is None:
                return points, _unresolved(
                    receipt, "spine_not_between_pelvis_and_chest"
                )
            Q["spine"] = P["spine"] + (0.0, 0.0, target + fraction * (cz - target) - sz)
        spine_z = Q["spine"][2] if "spine" in Q else sz
        if not target < spine_z < cz:
            return points, _unresolved(receipt, "raised_pelvis_breaks_trunk_order")
    world = {name: p @ frame.T for name, p in Q.items()}
    containment = _contained(world, surface, support_surface)
    receipt["containment"] = containment
    rejected = [name for name, row in containment.items() if not row["accepted"]]
    if rejected:
        return points, _unresolved(
            receipt, "moved_pivot_not_confirmed_inside", rejected=rejected
        )
    result = dict(points)
    for name, p in world.items():
        receipt.setdefault("before", {})[name] = np.asarray(
            points[name], dtype=float
        ).tolist()
        result[name] = p
    receipt.update(
        status="resolved",
        moved=sorted(world),
        after={n: p.tolist() for n, p in world.items()},
        hip_height_after_per_radius=DEFAULTS.hip_socket_above_crotch_radius,
        midline_source="body_symmetry_plane" if plane else "leg_top_section_centres",
    )
    return result, receipt
