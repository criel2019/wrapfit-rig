# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Open-hand geodesic branches and editable equal-arc-length joint proposals.

Merge-tree elder rule: Edelsbrunner, Letscher & Zomorodian (2002),
Topological Persistence and Simplification, doi:10.1007/s00454-002-2885-2.
Edge Dijkstra distances approximate intrinsic distance; this is not Crane's
Heat Method. Equal thirds, midpoint thumb joints and one-radius base extension
are our geometric initialization, not a paper's anatomical joint detector.
"""

try:
    from parameters import DEFAULTS
except ImportError:
    from parameters import DEFAULTS
import heapq
import numpy as np


def extract(
    vertices,
    faces,
    wrist,
    palm,
    thumb_anchor=None,
    *,
    reach=None,
    adaptive=False,
    hand_only=False,
):
    v = np.asarray(vertices, float)
    f = np.asarray(faces, int)
    wrist = np.asarray(wrist, float)
    palm = np.asarray(palm, float)
    anchor = None if thumb_anchor is None else np.asarray(thumb_anchor, float)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("Finite N x 3 immutable vertex geometry required")
    original_faces = np.asarray(faces)
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or not np.array_equal(original_faces, f)
        or f.min() < 0
        or f.max() >= len(v)
    ):
        raise ValueError("Valid integer triangular topology required")
    if any(
        x.shape != (3,) or not np.isfinite(x).all()
        for x in [wrist, palm] + ([] if anchor is None else [anchor])
    ):
        raise ValueError(
            "Finite wrist, palm and optional thumb-side world points required"
        )
    direction = palm - wrist
    length = np.linalg.norm(direction)
    if length <= 0:
        raise ValueError("Distinct wrist/palm required")
    direction /= length
    if anchor is not None:
        transverse = anchor - palm
        transverse -= direction * (transverse @ direction)
        if np.linalg.norm(transverse) <= np.finfo(float).eps * max(1.0, length):
            raise ValueError("Thumb-side anchor must identify transverse radial side")
    # Connect coincident UV duplicates computationally; original mesh is untouched.
    scale = np.linalg.norm(np.ptp(v, axis=0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Nonzero mesh extent required")
    tolerance = scale * DEFAULTS.guide_weld_relative_tolerance
    _, first, inverse = np.unique(
        np.round(v / tolerance).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    if adaptive:
        # Coordinate rounding has cell-boundary cracks. Weld by distance for
        # UV splits, without modifying any exported vertex or triangle.
        from scipy.spatial import cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        pairs = cKDTree(v).query_pairs(tolerance, output_type="ndarray")
        rows = np.r_[pairs[:, 0], pairs[:, 1]]
        cols = np.r_[pairs[:, 1], pairs[:, 0]]
        _, inverse = connected_components(
            coo_matrix(
                (np.ones(len(rows)), (rows, cols)), shape=(len(v), len(v))
            ).tocsr(),
            directed=False,
        )
        _, first = np.unique(inverse, return_index=True)
    p = v[first]
    faces_w = inverse[f]
    projection = (p - wrist) @ direction
    reach = length * 4 if reach is None else float(reach)
    if not np.isfinite(reach) or reach <= length:
        raise ValueError("Hand analysis reach must exceed wrist-to-palm length")
    region = (projection >= -tolerance) & (np.linalg.norm(p - wrist, axis=1) < reach)
    # Only edges incident to the actual wrist domain can affect its paths or
    # cut detection. Keep the adjacent outside vertices for exact plane seeds.
    edges = np.concatenate([faces_w[:, [0, 1]], faces_w[:, [1, 2]], faces_w[:, [2, 0]]])
    edges = edges[(edges[:, 0] != edges[:, 1]) & np.any(region[edges], axis=1)]
    codes = np.unique(
        np.min(edges, axis=1).astype(np.int64) * len(p) + np.max(edges, axis=1)
    )
    edges = np.column_stack((codes // len(p), codes % len(p)))
    lengths = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
    graph = [{} for _ in p]
    for (a, b), weight in zip(edges, lengths):
        graph[a][b] = float(weight)
        graph[b][a] = float(weight)
    # A hand near the thigh may share the spatial ROI with another limb.
    # Follow the connected distal surface nearest the palm, never all seeds.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    inner = edges[np.all(region[edges], axis=1)]
    _, labels = connected_components(
        coo_matrix(
            (np.ones(len(inner)), (inner[:, 0], inner[:, 1])), shape=(len(p), len(p))
        ),
        directed=False,
    )
    ids = np.flatnonzero(region)
    if not len(ids):
        raise ValueError("No source surface in the hand domain")
    nearest = ids[np.argmin(np.linalg.norm(p[ids] - palm, axis=1))]
    region &= labels == labels[nearest]
    outward_cut = {
        i
        for i, row in enumerate(graph)
        if region[i]
        and projection[i] > 0
        and any(not region[j] and projection[j] >= 0 for j in row)
    }
    edge_lengths = [
        w
        for i, row in enumerate(graph)
        if region[i]
        for j, w in row.items()
        if region[j]
    ]
    if not edge_lengths:
        raise ValueError("No connected hand surface in wrist/palm domain")
    spacing = float(np.median(edge_lengths))
    # The wrist plane cuts triangle edges, not necessarily mesh vertices. Seed
    # the exact cut with fractional edge distances; a vertex-width band moves
    # the geodesic origin and can disappear on an otherwise valid coarse mesh.
    seeds = {
        int(i): 0.0 for i in np.flatnonzero(region & (abs(projection) <= tolerance))
    }
    for i, row in enumerate(graph):
        if not region[i] or projection[i] < 0:
            continue
        for j, weight in row.items():
            if projection[j] < 0 and np.linalg.norm(p[j] - wrist) < reach:
                step = float(weight * projection[i] / (projection[i] - projection[j]))
                seeds[i] = min(seeds.get(i, np.inf), step)
    if len(seeds) < 3:
        if not adaptive:
            raise ValueError(
                "Wrist plane does not cut an enclosed hand surface; edit wrist/palm keys in X/Y/Z views."
            )
        # A separate hand mesh may start beyond the wrist plane. Use its
        # measured proximal boundary as the intrinsic origin, not an invented
        # closed cap or a new wrist position.
        proximal = np.flatnonzero(region)
        if not len(proximal):
            raise ValueError("No source surface in the hand domain")
        minimum = float(projection[proximal].min())
        proximal = proximal[projection[proximal] <= minimum + spacing]
        seeds = {int(i): float(np.linalg.norm(p[i] - wrist)) for i in proximal}
    distance = np.full(len(p), np.inf)
    queue = []
    for root, step in seeds.items():
        distance[root] = step
        heapq.heappush(queue, (step, root))
    while queue:
        d, i = heapq.heappop(queue)
        if d != distance[i]:
            continue
        for j, w in graph[i].items():
            if region[j] and d + w < distance[j]:
                distance[j] = d + w
                heapq.heappush(queue, (d + w, j))
    finite = np.isfinite(distance)

    def aggregate_hand(reason):
        # A connected distal hand remains usable without classifiable digits.
        # Its source segment reaches the last resolved intrinsic cross-section,
        # one measured mesh edge before the tip (bounded by half its length).
        # This is a geometric envelope, not a claim to locate hidden knuckles.
        ids = np.flatnonzero(finite & region)
        if len(ids) < 3:
            raise ValueError("No usable connected distal hand surface")
        if np.any(finite[list(outward_cut)]):
            # Joined clothing or a touching surface may continue beyond the
            # digit ROI. Keep the already embedded hand segment in that case;
            # following the distant boundary would move it into the garment.
            # This accepts Hand articulation only, never certifies digits.
            radial = np.linalg.norm(p[ids] - palm, axis=1)
            local_ids = ids[radial <= radial.min() + max(length, spacing)]
            if len(local_ids) < 3:
                raise ValueError("No surface supporting the embedded palm")
            return {}, {
                "mode": "aggregate_hand",
                "digit_capability": "unresolved_individual_digits",
                "reason": reason,
                "branches": [],
                "spacing": spacing,
                "weld_tolerance": tolerance,
                "hand_front_center": palm.tolist(),
                "retained_embedded_palm": True,
                "analysis_surface_continues_outside_hand_roi": True,
                "hand_surface_vertex_domain": np.flatnonzero(
                    np.isin(inverse, local_ids)
                ).tolist(),
                "joint_contract": "Retain embedded wrist/palm articulation for the whole hand; adjoining surface prevents isolated digit analysis.",
            }
        maximum = float(distance[ids].max())
        level = maximum - min(spacing, maximum / 2)
        d0 = distance[edges[:, 0]]
        d1 = distance[edges[:, 1]]
        crosses = (
            np.isfinite(d0)
            & np.isfinite(d1)
            & (np.minimum(d0, d1) <= level)
            & (np.maximum(d0, d1) >= level)
        )
        delta = np.zeros_like(d0)
        np.subtract(d1, d0, out=delta, where=np.isfinite(d0) & np.isfinite(d1))
        crosses &= np.abs(delta) > tolerance
        contour_edges = edges[crosses]
        if not len(contour_edges):
            raise ValueError("No resolved distal hand cross-section")
        t = (level - d0[crosses]) / (d1[crosses] - d0[crosses])
        contour = p[contour_edges[:, 0]] + t[:, None] * (
            p[contour_edges[:, 1]] - p[contour_edges[:, 0]]
        )
        front = contour.mean(axis=0)
        if (
            np.linalg.norm(front - wrist) <= tolerance
            or (front - wrist) @ direction <= 0
        ):
            raise ValueError("Hand front does not extend beyond the wrist")
        return {}, {
            "mode": "aggregate_hand",
            "digit_capability": "unresolved_individual_digits",
            "reason": reason,
            "branches": [],
            "spacing": spacing,
            "weld_tolerance": tolerance,
            "hand_front_center": front.tolist(),
            "hand_surface_vertex_domain": np.flatnonzero(
                finite[inverse] & region[inverse]
            ).tolist(),
            "joint_contract": "Wrist articulation drives the whole hand through its front; no independent digit joints.",
        }

    if hand_only:
        return aggregate_hand("Individual digit classification was unavailable")
    # Descending superlevel merge tree, elder rule; no forced top-five peaks.
    parent = np.arange(len(p))
    members = {}
    peaks = {}
    active = np.zeros(len(p), bool)
    branches = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    for i in sorted(np.flatnonzero(finite), key=lambda i: (-distance[i], int(i))):
        i = int(i)
        active[i] = True
        members[i] = {i}
        peaks[i] = i
        neighbours = {find(j) for j in graph[i] if active[j]}
        roots_now = neighbours | {i}
        elder = max(roots_now, key=lambda j: (distance[peaks[j]], -peaks[j]))
        for other in sorted(roots_now):
            if other == elder:
                continue
            if distance[peaks[other]] > distance[i]:
                branches.append(
                    {
                        "peak": peaks[other],
                        "saddle": float(distance[i]),
                        "ids": set(members[other]),
                    }
                )
            parent[other] = elder
            members[elder].update(members.pop(other))
            peaks.pop(other)
    for component, ids in members.items():
        branches.append({"peak": peaks[component], "saddle": 0.0, "ids": ids})
    inventory = []
    surviving = []
    for b in branches:
        # A long transverse/diagonal triangle edge is not longitudinal digit
        # resolution. Measure steps of the actual intrinsic distance field.
        steps = [
            abs(distance[j] - distance[k])
            for j in b["ids"]
            for k in graph[j]
            if k in b["ids"]
        ]
        # Boolean intersections can introduce tiny facets. Their local edge
        # steps do not improve the sampling resolution of the source surface.
        resolution = 2 * max(spacing, max(steps, default=spacing))
        if adaptive:
            positive = [step for step in steps if step > tolerance]
            resolution = 2 * float(np.median(positive)) if positive else 2 * spacing
        persistence = float(distance[b["peak"]] - b["saddle"])
        inventory.append(
            {
                "peak": b["peak"],
                "saddle": b["saddle"],
                "persistence": persistence,
                "resolution": resolution,
                "vertices": len(b["ids"]),
            }
        )
        # A single triangular facet cannot establish a volumetric digit. This
        # rejects Boolean slivers without discarding coarse, long-edge fingers.
        supported = len(b["ids"]) >= 4
        if (
            persistence > resolution
            and supported
            and projection[b["peak"]] > (0 if adaptive else length)
        ):
            surviving.append(b)
    if adaptive and len(surviving) < 2:
        output, receipt = aggregate_hand("No separate digit branches")
        receipt["peak_inventory"] = inventory
        return output, receipt
    if adaptive and len(surviving) > 5:
        # The validated hand domain is already available. Reuse it instead of
        # rebuilding its weld/graph merely to discover the same hand envelope.
        output, receipt = aggregate_hand(
            "Individual digits unresolved: excess persistent surface branches"
        )
        receipt["peak_inventory"] = inventory
        return output, receipt
    if (not adaptive and len(surviving) != 5) or len(surviving) > 5:
        dominant = sorted(inventory, key=lambda item: -item["persistence"])[:12]
        for item in dominant:
            item.update(
                position=p[item["peak"]].tolist(),
                projection=float(projection[item["peak"]]),
            )
        raise ValueError(
            "Persistent branch count " + str(len(surviving)) + " !=5; "
            "edit wrist/palm placement or separated finger geometry; dominant inventory="
            + str(dominant)
        )
    for b in surviving:
        descendants = set().union(
            *(c["ids"] for c in surviving if c is not b and c["ids"] < b["ids"])
        )
        b["ids"] = b["ids"] - descendants
        if b["saddle"] == 0:
            b["saddle"] = max(c["saddle"] for c in surviving)
            b["ids"] = {j for j in b["ids"] if distance[j] >= b["saddle"]}
    components = [b["ids"] for b in surviving]
    for b in surviving:
        cut = b["ids"] & outward_cut
        if cut:
            raise ValueError(
                "Distal branch intersects computational ROI cut; truncated topology; boundary vertices="
                + str(sorted(cut))
            )
    classification = "artist_thumb_side"
    if anchor is None:
        rays = np.asarray([p[b["peak"]] - palm for b in surviving])
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        angles = np.arccos(np.clip(rays @ direction, -1, 1))
        order = np.argsort(-angles)
        resolution = np.arctan2(
            spacing, min(np.linalg.norm(p[b["peak"]] - palm) for b in surviving)
        )
        if angles[order[0]] - angles[order[1]] < resolution:
            if not adaptive:
                raise ValueError(
                    "Thumb branch is ambiguous; supply an explicit thumb-side marker."
                )
            # The thumb separates proximally from the metacarpal fan. This
            # intrinsic saddle criterion is invariant to a curled hand's roll.
            thumb = min(range(len(surviving)), key=lambda i: surviving[i]["saddle"])
            classification = "proximal_intrinsic_branch"
        else:
            thumb = int(order[0])
            classification = "distinct_radial_branch"
        anchor = p[surviving[thumb]["peak"]]
    else:
        thumb = int(
            np.argmin(
                [
                    np.min(np.linalg.norm(p[list(c)] - anchor, axis=1))
                    for c in components
                ]
            )
        )
    transverse = anchor - palm
    transverse -= direction * (transverse @ direction)
    transverse /= np.linalg.norm(transverse)
    others = sorted(
        [i for i in range(len(surviving)) if i != thumb],
        key=lambda i: float(p[surviving[i]["peak"]] @ transverse),
        reverse=True,
    )
    output = {}
    details = []
    for name, i in zip(
        ["thumb", "index", "middle", "ring", "little"], [thumb] + others
    ):
        branch = surviving[i]
        level = branch["saddle"]
        ids = np.array(sorted(components[i]))
        tip = int(ids[np.argmax(distance[ids])])
        maximum = distance[tip]
        local_edges = np.asarray(
            sorted(
                {
                    tuple(sorted((int(j), int(k))))
                    for j in ids
                    for k in graph[j]
                    if np.isfinite(distance[k])
                }
            ),
            dtype=int,
        )

        def section(fraction):
            target = level + (maximum - level) * fraction
            if fraction == 0:
                target = np.nextafter(level, maximum)
            d0 = distance[local_edges[:, 0]]
            d1 = distance[local_edges[:, 1]]
            crosses = (
                (np.minimum(d0, d1) <= target)
                & (np.maximum(d0, d1) >= target)
                & (abs(d1 - d0) > DEFAULTS.absolute_length_floor)
            )
            edges = local_edges[crosses]
            if not len(edges):
                # The maximum is a real surface tip, not a missing vertex band.
                if fraction == 1:
                    return p[tip : tip + 1]
                raise ValueError("No intrinsic iso-contour through digit branch")
            t = (target - d0[crosses]) / (d1[crosses] - d0[crosses])
            return p[edges[:, 0]] + t[:, None] * (p[edges[:, 1]] - p[edges[:, 0]])

        centers = []
        radii = []
        for fraction in np.linspace(0, 1, 4):
            contour = section(fraction)
            center = contour.mean(0)
            centers.append(center)
            radii.append(
                float(np.sqrt(np.mean(np.sum((contour - center) ** 2, axis=1))))
            )
        # A surface bump shorter than its own base radius does not establish
        # a longitudinal digit. This scale-free aspect check also prevents
        # three sub-facet joints being invented on a closed/fused fist.
        if maximum - level <= radii[0]:
            reason = "Unresolved digit aspect: intrinsic length does not exceed base RMS radius"
            if adaptive:
                return aggregate_hand(reason)
            raise ValueError(reason)
        centers = np.array(centers)
        if name == "thumb":
            # A thumb has a metacarpal plus two phalanges. Its CMC is in the
            # proximal palm, rather than at the distal branch saddle (MCP).
            mcp = centers[0].copy()
            cmc = (wrist + mcp) / 2
            centers = np.asarray([cmc, mcp, section(1 / 2).mean(0), centers[-1]])
        else:
            # The interdigit web lies distal to the MCP pivot. Extend the
            # centreline into the palm by its measured base cross-section radius.
            axis = centers[1] - centers[0]
            axis /= np.linalg.norm(axis)
            centers[0] -= axis * radii[0]
        if not adaptive and np.min(np.diff(centers @ direction)) <= 0:
            raise ValueError("Curled/non-monotone branch outside open-hand contract")
        if np.any(np.linalg.norm(np.diff(centers, axis=0), axis=1) <= tolerance):
            raise ValueError("Unresolved zero-length intrinsic finger segment")
        delta = np.diff(centers, axis=0)
        segment_lengths = np.linalg.norm(delta, axis=1)
        unit = delta / segment_lengths[:, None]
        turning = np.degrees(
            np.arccos(np.clip(np.sum(unit[:-1] * unit[1:], axis=1), -1, 1))
        )
        output[name] = centers.tolist()
        details.append(
            {
                "digit": name,
                "vertices": len(ids),
                "source_vertex_domain": np.flatnonzero(np.isin(inverse, ids)).tolist(),
                "intrinsic_length": float(maximum - level),
                "segment_turning_degrees": turning.tolist(),
                "chord_path_ratio": float(
                    np.linalg.norm(centers[-1] - centers[0]) / sum(segment_lengths)
                ),
                "cross_section_rms_radius_m": radii,
            }
        )
    return output, {
        "mode": "editable_anatomical_initialization",
        "open_hand_automatically_certified": False,
        "thumb_classification": classification,
        "peak_inventory": inventory,
        "spacing": spacing,
        "branches": details,
        "joint_contract": "Thumb CMC/MCP/IP and tip; other MCP/PIP/DIP and tip. Topology and measured base radius initialize joints; featureless phalanges use equal intrinsic intervals, not anatomical ratio priors. Artist edits remain authoritative.",
        "weld_tolerance": tolerance,
    }
