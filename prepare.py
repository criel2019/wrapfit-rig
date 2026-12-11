# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Extract the source rig, then import a geometry-only target in a separate clean scene."""

import sys, json, subprocess
from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root / "landmarks")]
from proposal import propose_landmarks, world_geometry
from donor import extract

out = Path(sys.argv[-1])
cfg = json.loads((out / "config.json").read_text())


def landmarks(label, objects):
    print(
        "Landmarks",
        label,
        [(o.name, len(o.data.vertices)) for o in objects],
        flush=True,
    )
    result = propose_landmarks(
        objects, host_python=cfg["python"], work_directory=str(out), fingers=True
    )
    (out / (label + ".json")).write_text(json.dumps(result))
    print("Completed", label, len(result), flush=True)


def import_source(source_path, source_blend):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = source_path.suffix.lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(source_path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(source_path))
    else:
        raise ValueError("Unsupported source format: " + source_path.suffix)
    bpy.ops.wm.save_as_mainfile(filepath=str(source_blend), compress=True)


# The source rig and the unlifted target do not change between passes or refits.
source_path = Path(cfg.get("source") or cfg["rain"])
source_blend = Path(cfg.get("source_blend") or source_path)
if not ((out / "donor.npz").exists() and (out / "source.json").exists()):
    if source_path.suffix.lower() != ".blend":
        import_source(source_path, source_blend)
    landmarks("source", extract(out, cfg["shape_keys"], cfg.get("map")))
elif source_path.suffix.lower() != ".blend" and not source_blend.is_file():
    import_source(source_path, source_blend)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(out / "mesh.glb"), import_pack_images=True)
objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if any(o.vertex_groups or o.find_armature() for o in objects):
    raise ValueError("Target still has a skin")
for o in objects:
    if o.data.users > 1:
        o.data = o.data.copy()
    mat = o.matrix_world.copy()
    if cfg["flip"]:
        mat = Matrix.Rotation(np.pi, 4, "Z") @ mat
    if mat.determinant() <= 0:
        raise ValueError("Apply mirrored transforms first")
    o.data.transform(mat, shape_keys=True)
    o.parent = None
    o.matrix_world = Matrix.Identity(4)
bpy.context.view_layer.update()
geometry = {o: world_geometry(o) for o in objects}
body = (
    bpy.data.objects[cfg["body"]]
    if cfg["body"]
    else max(objects, key=lambda o: np.ptp(geometry[o][0][:, 2]))
)
objects.remove(body)
objects.insert(0, body)
p, f = geometry[body]
height = np.ptp(p[:, 2])
# Use tall skin materials for registration. Include small co-located skin patches.
materials = np.array([t.material_index for t in body.data.loop_triangles])
spans = {i: np.ptp(p[f[materials == i].ravel()], axis=0) for i in np.unique(materials)}
primary = max(spans, key=lambda i: spans[i][2])
use = [
    i
    for i, s in spans.items()
    if i == primary or s[2] >= 0.35 * height or s[0] >= 0.75 * spans[primary][0]
]
faces = f[np.isin(materials, use)]
ids = np.unique(faces)
pieces = [body]
# Include a separate head for body-only exports.
for o in objects[1:]:
    x = geometry[o][0]
    if (
        x[:, 2].max() > p[:, 2].max() + 0.02 * height
        and x[:, 2].min() > p[:, 2].min() + 0.6 * height
        and not any(k in o.name.casefold() for k in ("hair", "ear", "hat", "lash"))
    ):
        pieces.append(o)
print("Target geometry", len(objects), len(ids), len(faces), use, flush=True)
if (out / "target_input.json").exists():
    (out / "target.json").write_text((out / "target_input.json").read_text())
else:
    landmarks("target", pieces)
    (out / "target_input.json").write_text((out / "target.json").read_text())
if cfg.get("body_only"):
    for accessory in objects[1:]:
        bpy.data.objects.remove(accessory, do_unlink=True)
    objects = [body]
np.savez(
    out / "target.npz",
    p=np.vstack([geometry[o][0] for o in objects]),
    f=faces,
    idx=ids,
    objects=[o.name for o in objects],
    counts=[len(geometry[o][0]) for o in objects],
)
# Keep the input surface. After the rig exists, build.py restores this exact
# shape at the input arm pose.
np.savez(out / "input.npz", p=np.vstack([geometry[o][0] for o in objects]))
# Convert the actual target surface and every existing morph into the donor rest
# pose before storing the bind mesh. This stage has no target armature or weights.
subprocess.run([cfg["python"], str(root / "rest_pose.py"), str(out)], check=True)
posed = np.load(out / "target.npz")["p"]
rotations = np.load(out / "rest_transform.npz")["rotation"]
offset = 0
for obj in objects:
    original = geometry[obj][0]
    block = slice(offset, offset + len(original))
    transformed = posed[block]
    if obj.data.shape_keys:
        for key in obj.data.shape_keys.key_blocks:
            values = np.empty((len(original), 3), dtype=np.float32)
            key.data.foreach_get("co", values.ravel())
            values[:] = transformed + np.einsum(
                "nij,nj->ni", rotations[block], values - original
            )
            key.data.foreach_set("co", values.ravel())
    obj.data.vertices.foreach_set("co", transformed.astype(np.float32).ravel())
    obj.data.update()
    offset += len(original)
bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"), compress=True)
