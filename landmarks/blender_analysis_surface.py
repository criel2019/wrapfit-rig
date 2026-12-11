# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Temporary volume unions for joint detection; never modifies source meshes."""

from parameters import DEFAULTS
import numpy as np
import bpy
import bmesh

try:
    from ...surface_coverage import body_span_coverage
except ImportError:
    from surface_coverage import body_span_coverage


def _analysis_topology(vertices, triangles):
    """Weld coincident UV splits and remove duplicate faces on disposable data."""
    v = np.asarray(vertices, dtype=float)
    scale = float(np.ptp(v, axis=0).max())
    if scale <= DEFAULTS.absolute_geometry_tolerance:
        raise ValueError("Body has no spatial extent.")
    _, representatives, inverse = np.unique(
        np.round(v / (scale * DEFAULTS.topology_relative_tolerance)).astype(np.int64),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    welded = v[representatives]
    faces = inverse[np.asarray(triangles, dtype=np.int64)]
    faces = faces[
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 2] != faces[:, 0])
    ]
    _, ids = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(ids)]
    if not len(faces):
        raise ValueError("Body has no valid surface triangles.")
    return welded, faces


def _component_probe(vertices, triangles, *, return_surface=False):
    """Decide whether the original main surface already encloses the whole body."""
    v = np.asarray(vertices, dtype=float)
    welded, faces = _analysis_topology(v, triangles)
    edges = np.sort(
        np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1
    )
    codes, counts = np.unique(
        edges[:, 0] * len(welded) + edges[:, 1], return_counts=True
    )
    edges = np.column_stack((codes // len(welded), codes % len(welded)))
    parent = np.arange(len(welded))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in edges:
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[rb] = ra
    labels = np.asarray([root(i) for i in range(len(welded))])
    areas = (
        np.linalg.norm(
            np.cross(
                welded[faces[:, 1]] - welded[faces[:, 0]],
                welded[faces[:, 2]] - welded[faces[:, 0]],
            ),
            axis=1,
        )
        / 2
    )
    component_areas = np.bincount(labels[faces[:, 0]], weights=areas)
    selected = int(np.argmax(component_areas))
    selected_surface = welded[np.unique(faces[labels[faces[:, 0]] == selected])]
    ratios, axes = body_span_coverage(v, selected_surface)
    selected_counts = counts[labels[edges[:, 0]] == selected]
    complete = bool(
        np.all(selected_counts == 2)
        and np.all(ratios[axes] >= DEFAULTS.body_span_coverage)
    )
    receipt = {
        "original_vertices": len(v),
        "components": int(np.count_nonzero(component_areas)),
        "main_component_span_coverage": ratios.tolist(),
        "main_component_closed": bool(np.all(selected_counts == 2)),
        "all_components_closed": bool(np.all(counts == 2)),
        "original_mesh_changed": False,
    }
    return (complete, receipt, welded, faces) if return_surface else (complete, receipt)


def _voxel_union(vertices, triangles, voxel_size, *, precleaned=False, closed=False):
    """Evaluate installed Blender OpenVDB on disposable geometry in world units."""
    mesh = bpy.data.meshes.new("MotionRoomAnalysisSurface")
    proxy = None
    evaluated = None
    try:
        if not precleaned:
            vertices, triangles = _analysis_topology(vertices, triangles)
        mesh.from_pydata(
            np.asarray(vertices).tolist(), [], np.asarray(triangles).tolist()
        )
        mesh.update()
        bm = None if closed else bmesh.new()
        cap_receipt = {"source_boundary_edges": 0, "remaining_boundary_edges": 0}
        try:
            if bm is not None:
                bm.from_mesh(mesh)
                boundary = [edge for edge in bm.edges if edge.is_boundary]
                if boundary:
                    bmesh.ops.holes_fill(bm, edges=boundary, sides=0)
                remaining = [edge for edge in bm.edges if edge.is_boundary]
                if remaining:
                    bmesh.ops.edgenet_fill(bm, edges=remaining)
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
                bmesh.ops.triangulate(bm, faces=list(bm.faces))
                cap_receipt = {
                    "source_boundary_edges": len(boundary),
                    "remaining_boundary_edges": sum(
                        edge.is_boundary for edge in bm.edges
                    ),
                }
                bm.to_mesh(mesh)
        finally:
            if bm is not None:
                bm.free()
        proxy = bpy.data.objects.new("MotionRoomAnalysisSurface", mesh)
        bpy.context.scene.collection.objects.link(proxy)
        modifier = proxy.modifiers.new("Analysis volume union", "REMESH")
        modifier.mode = "VOXEL"
        modifier.voxel_size = float(voxel_size)
        modifier.adaptivity = 0
        modifier.use_remove_disconnected = False
        bpy.context.view_layer.update()
        evaluated = proxy.evaluated_get(bpy.context.evaluated_depsgraph_get())
        surface = evaluated.to_mesh()
        surface.calc_loop_triangles()
        v = np.asarray([tuple(vertex.co) for vertex in surface.vertices], dtype=float)
        f = np.asarray(
            [tuple(face.vertices) for face in surface.loop_triangles], dtype=np.int64
        )
        if not len(v) or not len(f):
            raise ValueError("Analysis volume union produced no surface.")
        return (
            v,
            f,
            {
                "mode": "temporary_blender_openvdb_union",
                "voxel_size_world": float(voxel_size),
                "vertices": len(v),
                "triangles": len(f),
                "original_mesh_changed": False,
                "boundary_caps": "analysis only; original open edges preserved",
                "topology_preparation": cap_receipt,
            },
        )
    finally:
        if evaluated is not None:
            evaluated.to_mesh_clear()
        if proxy is not None:
            bpy.data.objects.remove(proxy, do_unlink=True)
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def prepare_body_surface(vertices, triangles):
    complete, receipt, clean_vertices, clean_triangles = _component_probe(
        vertices, triangles, return_surface=True
    )
    # Two triangles per cell on a square spanning the configured body grid.
    # This is a computational analysis budget, not an anatomical threshold.
    triangle_budget = 2 * DEFAULTS.analysis_grid_cells**2
    if complete and len(clean_triangles) <= triangle_budget:
        receipt["mode"] = "original_closed_whole_body"
        return None, None, receipt
    # Body embedding uses the .003 normalized native field. A 192-cell longest
    # dimension resolves its volume without remeshing the exported skin.
    voxel_size = float(np.ptp(vertices, axis=0).max()) / DEFAULTS.analysis_grid_cells
    v, f, volume = _voxel_union(
        clean_vertices,
        clean_triangles,
        voxel_size,
        precleaned=True,
        closed=receipt["all_components_closed"],
    )
    return v, f, {**receipt, "mode": "whole_body_analysis_volume", "volume": volume}


def _exact_hand_union(vertices, triangles):
    """Union source parts without dilating narrow spaces between fingers."""
    bm = bmesh.new()
    meshes, objects = [], []
    collection = evaluated = None
    try:
        source = bpy.data.meshes.new("MotionRoomHandSource")
        meshes.append(source)
        source.from_pydata(
            np.asarray(vertices).tolist(), [], np.asarray(triangles).tolist()
        )
        source.update()
        bm.from_mesh(source)
        bmesh.ops.remove_doubles(
            bm,
            verts=list(bm.verts),
            dist=float(np.ptp(vertices, axis=0).max())
            * DEFAULTS.topology_relative_tolerance,
        )
        boundary = [edge for edge in bm.edges if edge.is_boundary]
        if boundary:
            bmesh.ops.holes_fill(bm, edges=boundary, sides=0)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        if not bm.faces or not all(edge.is_manifold for edge in bm.edges):
            raise ValueError(
                "Hand parts cannot form closed analysis surfaces; edit or repair the source geometry."
            )
        bm.verts.index_update()
        bm.faces.index_update()
        remaining = set(bm.verts)
        components = []
        while remaining:
            first = min(remaining, key=lambda vertex: vertex.index)
            remaining.remove(first)
            component, queue = {first}, [first]
            while queue:
                vertex = queue.pop()
                for edge in vertex.link_edges:
                    other = edge.other_vert(vertex)
                    if other in remaining:
                        remaining.remove(other)
                        component.add(other)
                        queue.append(other)
            faces = {face for vertex in component for face in vertex.link_faces}
            components.append(
                (sum(face.calc_area() for face in faces), component, faces)
            )
        components.sort(
            key=lambda item: (-item[0], min(vertex.index for vertex in item[1]))
        )
        collection = bpy.data.collections.new("MotionRoomHandOperands")
        bpy.context.scene.collection.children.link(collection)
        for number, (_, component, faces) in enumerate(components):
            ordered = sorted(component, key=lambda vertex: vertex.index)
            ids = {vertex: i for i, vertex in enumerate(ordered)}
            mesh = bpy.data.meshes.new("MotionRoomHandPart")
            meshes.append(mesh)
            mesh.from_pydata(
                [tuple(vertex.co) for vertex in ordered],
                [],
                [
                    [ids[vertex] for vertex in face.verts]
                    for face in sorted(faces, key=lambda face: face.index)
                ],
            )
            mesh.update()
            obj = bpy.data.objects.new("MotionRoomHandPart", mesh)
            objects.append(obj)
            (bpy.context.scene.collection if number == 0 else collection).objects.link(
                obj
            )
        if len(objects) > 1:
            modifier = objects[0].modifiers.new("SourcePreservingHandUnion", "BOOLEAN")
            modifier.operation = "UNION"
            modifier.operand_type = "COLLECTION"
            modifier.collection = collection
            modifier.solver = "EXACT"
            modifier.use_self = True
        evaluated = objects[0].evaluated_get(bpy.context.evaluated_depsgraph_get())
        result = evaluated.to_mesh()
        result.calc_loop_triangles()
        v = np.asarray([tuple(vertex.co) for vertex in result.vertices], dtype=float)
        f = np.asarray(
            [tuple(face.vertices) for face in result.loop_triangles], dtype=np.int64
        )
        if not len(f) or not np.isfinite(v).all():
            raise ValueError("Exact hand union produced no usable finite surface.")
        return (
            v,
            f,
            {
                "method": "blender_exact_source_union",
                "source_components": len(components),
                "vertices": len(v),
                "triangles": len(f),
                "original_mesh_changed": False,
                "voxel_dilation": False,
                "boundary_caps": "analysis ROI only",
            },
        )
    finally:
        bm.free()
        if evaluated is not None:
            evaluated.to_mesh_clear()
        for obj in objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        if collection is not None:
            bpy.data.collections.remove(collection)
        for mesh in meshes:
            if mesh.users == 0:
                bpy.data.meshes.remove(mesh)


def prepare_hand_surfaces(
    vertices, triangles, body_points, *, single_closed_surface=False
):
    v = np.asarray(vertices, dtype=float)
    f = np.asarray(triangles, dtype=np.int64)
    surfaces, receipts = {}, {}
    for side in ("Left", "Right"):
        wrist = np.asarray(body_points[side + "_wrist"])
        palm = np.asarray(body_points[side + "_palm"])
        forearm = float(
            np.linalg.norm(wrist - np.asarray(body_points[side + "_elbow"]))
        )
        palm_length = float(np.linalg.norm(palm - wrist))
        if min(forearm, palm_length) <= DEFAULTS.absolute_geometry_tolerance:
            raise ValueError(
                "Cannot prepare an analysis hand from zero-length arm joints."
            )
        direction = (palm - wrist) / palm_length
        reach = max(4 * palm_length, DEFAULTS.hand_forearm_reach_ratio * forearm)
        relative = v - wrist
        projection = relative @ direction
        distance = np.linalg.norm(relative, axis=1)
        keep = projection[f].min(axis=1) > -DEFAULTS.hand_roi_proximal_ratio * forearm
        keep &= distance[f].min(axis=1) < reach * DEFAULTS.hand_roi_radial_margin
        local_faces = f[keep]
        if not len(local_faces):
            raise ValueError(
                "The body proposal did not select a usable hand surface: " + side
            )
        ids = np.unique(local_faces)
        remap = np.full(len(v), -1, dtype=np.int64)
        remap[ids] = np.arange(len(ids))
        if single_closed_surface:
            # A connected, already watertight skin needs no volume repair.
            # Intrinsic traversal selects the palm's connected distal region,
            # including when a nearby leg also intersects this spatial crop.
            surfaces[side] = (v[ids], remap[local_faces])
            receipts[side] = {
                "method": "original_connected_skin_roi",
                "source_vertices": len(ids),
                "analysis_reach_world": reach,
                "original_mesh_changed": False,
            }
            continue
        # Even a hand-sized voxel grid can fill sub-voxel interdigit gaps.
        # Exact CSG preserves those source separations without remeshing skin.
        try:
            hv, hf, receipt = _exact_hand_union(v[ids], remap[local_faces])
        except ValueError as error:
            # Open seams and intersecting clothing are valid render geometry.
            # Repair the analysis volume only; preserve original skin topology.
            cell = (
                float(np.ptp(v[ids], axis=0).max()) / DEFAULTS.hand_analysis_grid_cells
            )
            hv, hf, receipt = _voxel_union(v[ids], remap[local_faces], cell)
            receipt = {
                **receipt,
                "method": "hand_analysis_volume",
                "exact_surface_rejection": str(error),
            }
        surfaces[side] = (hv, hf)
        receipts[side] = {
            **receipt,
            "source_vertices": len(ids),
            "analysis_reach_world": reach,
            "source_vertex_domain": "temporary hand analysis surface, not original skin",
        }
    return surfaces, receipts
