# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
from __future__ import annotations

from parameters import DEFAULTS

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import bpy
import numpy as np


MARKERS = "MotionRoom Rig Landmarks"
BODY_CHAINS = [
    ("Hips", "pelvis", "spine", None),
    ("Spine", "spine", "chest", "Hips"),
    ("Chest", "chest", "neck", "Spine"),
    ("Neck", "neck", "head", "Chest"),
    ("Head", "head", "head_top", "Neck"),
]
for side in ("Left", "Right"):
    BODY_CHAINS += [
        (side + "Shoulder", side + "_clavicle", side + "_shoulder", "Chest"),
        (side + "UpperArm", side + "_shoulder", side + "_elbow", side + "Shoulder"),
        (side + "LowerArm", side + "_elbow", side + "_wrist", side + "UpperArm"),
        (side + "Hand", side + "_wrist", side + "_palm", side + "LowerArm"),
        (side + "UpperLeg", side + "_hip", side + "_knee", "Hips"),
        (side + "LowerLeg", side + "_knee", side + "_ankle", side + "UpperLeg"),
        (side + "Foot", side + "_ankle", side + "_toe", side + "LowerLeg"),
        (side + "Toes", side + "_toe", side + "_toe_tip", side + "Foot"),
    ]


def world_geometry(obj, *, oriented_normals=False):
    """Original bind geometry; optional solver winding follows transformed normals."""
    obj.data.calc_loop_triangles()
    local = np.empty((len(obj.data.vertices), 3), dtype=np.float32)
    obj.data.vertices.foreach_get("co", local.ravel())
    matrix = np.asarray(obj.matrix_world, dtype=float)
    vertices = local @ matrix[:3, :3].T + matrix[:3, 3]
    triangles = np.empty((len(obj.data.loop_triangles), 3), dtype=np.int32)
    obj.data.loop_triangles.foreach_get("vertices", triangles.ravel())
    triangles = triangles.astype(np.int64)
    if oriented_normals:
        determinant = obj.matrix_world.to_3x3().determinant()
        if not math.isfinite(determinant) or determinant == 0:
            raise ValueError(
                "Signed-normal transfer requires an invertible finite mesh transform: "
                + obj.name
            )
        if determinant < 0:
            triangles = triangles[:, [0, 2, 1]]
    return vertices, triangles


def _anatomical_analysis_parts(objects):
    parts = []
    for obj in objects:
        vertices, triangles = world_geometry(obj)
        material_ids = np.empty(len(obj.data.loop_triangles), dtype=np.int32)
        obj.data.loop_triangles.foreach_get("material_index", material_ids)
        for index in np.unique(material_ids):
            material = (
                obj.data.materials[index] if index < len(obj.data.materials) else None
            )
            role = obj.get("rig_analysis_role", "auto")
            if role == "auto" and material is not None:
                role = material.get("rig_analysis_role", "auto")
            parts.append(
                dict(
                    vertices=vertices,
                    triangles=triangles[material_ids == index],
                    name=obj.name,
                    material=material.name if material else "",
                    role=role,
                )
            )
    return parts


def propose_landmarks(
    objects,
    neck_point=None,
    *,
    host_python=None,
    work_directory=None,
    fingers=False,
    allow_incomplete=False,
    body_points=None,
):
    """Globally embedded editable draft, optionally preserving an artist neck pivot."""
    from progress import report_progress

    report_progress("body_surface")
    collection = bpy.data.collections.get(MARKERS)
    if collection and len(collection.objects):
        raise ValueError(
            "Existing editable landmarks are preserved. Edit them or remove their collection explicitly."
        )
    neck = None if neck_point is None else np.asarray(neck_point, dtype=float)
    if neck is not None and (neck.shape != (3,) or not np.isfinite(neck).all()):
        raise ValueError("Neck point must be a finite world XYZ point.")
    if not objects:
        raise ValueError("Select the body meshes")
    from analysis_parts import select_analysis_parts

    analysis_parts = _anatomical_analysis_parts(objects)
    body_vertices, body_triangles, part_receipt = select_analysis_parts(analysis_parts)
    original_path = list(sys.path)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from blender_analysis_surface import prepare_body_surface, prepare_hand_surfaces

        analysis_vertices, analysis_triangles, analysis_receipt = prepare_body_surface(
            body_vertices, body_triangles
        )
    finally:
        sys.path[:] = original_path
    python = (
        host_python or os.environ.get("MOTIONROOM_RIG_PYTHON") or shutil.which("python")
    )
    if not python:
        raise ValueError("Set an existing Python with NumPy and SciPy")
    with tempfile.TemporaryDirectory(
        prefix="motionroom_landmarks_", dir=work_directory
    ) as folder:
        folder = Path(folder)
        authored = {} if neck is None else {"neck_point": neck}
        analysis = (
            {}
            if analysis_vertices is None
            else {
                "analysis_body_vertices": analysis_vertices,
                "analysis_body_triangles": analysis_triangles,
            }
        )
        np.savez(
            folder / "body.npz",
            body_vertices=body_vertices,
            body_triangles=body_triangles,
            **authored,
            **analysis,
        )
        command = [
            python,
            str((Path(__file__).resolve().parent / "landmark_worker.py")),
            "--input",
            str(folder / "body.npz"),
            "--output",
            str(folder / "points.json"),
            "--diagnostics",
            str(folder / "diagnostics.json"),
        ]
        if body_points is None:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if result.returncode:
                raise ValueError(
                    "Body landmark proposal failed: " + result.stderr[-4000:]
                )
        else:
            (folder / "points.json").write_text(
                json.dumps(body_points), encoding="utf-8"
            )
            (folder / "diagnostics.json").write_text(
                json.dumps({"status": "complete", "artist_body_preserved": True}),
                encoding="utf-8",
            )
        points = json.loads((folder / "points.json").read_text(encoding="utf-8"))
        diagnostics = json.loads(
            (folder / "diagnostics.json").read_text(encoding="utf-8")
        )
        if diagnostics.get("status") != "complete":
            raise ValueError(
                "Incomplete body landmark worker result; no markers created"
            )
        report_progress("body_joints_ready", landmarks=points)
        if fingers:
            try:
                report_progress("hand_surface")
                hand_vertices, hand_triangles, hand_part_receipt = (
                    select_analysis_parts(analysis_parts, for_hands=True)
                )
                same_surface = (
                    hand_vertices.shape == body_vertices.shape
                    and hand_triangles.shape == body_triangles.shape
                    and np.array_equal(hand_vertices, body_vertices)
                    and np.array_equal(hand_triangles, body_triangles)
                )
                surfaces, hand_analysis_receipt = prepare_hand_surfaces(
                    hand_vertices,
                    hand_triangles,
                    points,
                    single_closed_surface=(
                        same_surface
                        and analysis_receipt["components"] == 1
                        and analysis_receipt["main_component_closed"]
                    ),
                )
                hand_data = {
                    side + "_hand_" + kind: value
                    for side, pair in surfaces.items()
                    for kind, value in zip(("vertices", "triangles"), pair)
                }
                hand_data.update(
                    {
                        side + "_hand_original_roi": np.asarray(
                            hand_analysis_receipt[side].get("method")
                            == "original_connected_skin_roi"
                        )
                        for side in ("Left", "Right")
                    }
                )
                np.savez(
                    folder / "hands.npz",
                    body_vertices=hand_vertices,
                    body_triangles=hand_triangles,
                    **analysis,
                    **hand_data,
                )
                hand_command = [
                    python,
                    str((Path(__file__).resolve().parent / "landmark_worker.py")),
                    "--input",
                    str(folder / "hands.npz"),
                    "--output",
                    str(folder / "hand_points.json"),
                    "--diagnostics",
                    str(folder / "hand_diagnostics.json"),
                    "--fingers",
                    "--body-proposal",
                    str(folder / "points.json"),
                    "--body-diagnostics",
                    str(folder / "diagnostics.json"),
                ]
                report_progress("hand_joints")
                hand_result = subprocess.run(
                    hand_command,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if hand_result.returncode:
                    raise ValueError(
                        "Hand landmark proposal failed: " + hand_result.stderr[-4000:]
                    )
                points = json.loads(
                    (folder / "hand_points.json").read_text(encoding="utf-8")
                )
                diagnostics = json.loads(
                    (folder / "hand_diagnostics.json").read_text(encoding="utf-8")
                )
                diagnostics["hand_analysis_surface_preparation"] = hand_analysis_receipt
                diagnostics["hand_analysis_parts"] = hand_part_receipt
            except ValueError as error:
                if not allow_incomplete:
                    raise
                diagnostics["hand_proposal_error"] = str(error)
                diagnostics["requires_manual_hand_placement"] = True
        required = {point for _, start, end, _ in BODY_CHAINS for point in (start, end)}
        if (
            not required <= set(points)
            or (not fingers and set(points) != required)
            or any(
                np.asarray(p).shape != (3,) or not np.isfinite(p).all()
                for p in points.values()
            )
        ):
            raise ValueError("Invalid body landmark worker result; no markers created")
        if neck is not None and not np.allclose(
            points["neck"], neck, rtol=0, atol=DEFAULTS.absolute_length_floor
        ):
            raise ValueError("Worker changed the artist neck pivot; no markers created")
        if diagnostics.get("status") != "complete":
            raise ValueError(
                "Incomplete body landmark worker result; no markers created"
            )
        if body_points is not None:
            points.update(body_points)
        diagnostics["analysis_surface_preparation"] = analysis_receipt
        diagnostics["analysis_parts"] = part_receipt
    bpy.context.scene["mr_landmark_proposal_receipt"] = json.dumps(diagnostics)
    report_progress("joints_ready", landmarks=points)
    return points
