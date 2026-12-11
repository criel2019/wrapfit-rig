# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Command line driver for WrapFit source rig body transfer."""

import argparse, json, os, shutil, struct, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE_SUFFIXES = {".blend", ".fbx", ".glb", ".gltf"}


def strip(source, dest):
    # Discard joint graphs before import. Never decode skin or animation buffers.
    with source.open("rb") as f, dest.open("wb") as out:
        magic, version, size, length, kind = struct.unpack("<4s4I", f.read(20))
        if (magic, version, kind) != (
            b"glTF",
            2,
            0x4E4F534A,
        ) or size != source.stat().st_size:
            raise ValueError("Expected a GLB 2.0 file")
        d = json.loads(f.read(length))
        if any(
            "uri" in item
            for group in ("buffers", "images")
            for item in d.get(group, [])
        ):
            raise ValueError("Embed all textures and buffers in the GLB")
        nodes = d["nodes"]
        joints = {i for skin in d.pop("skins", []) for i in skin["joints"]}
        parents = {j: i for i, n in enumerate(nodes) for j in n.get("children", [])}
        clean = []
        for i, n in enumerate(nodes):
            if "mesh" not in n:
                continue
            parent = i
            seen = set()
            while parent in parents:
                parent = parents[parent]
                if (
                    parent in seen
                    or parent in joints
                    or any(
                        k in nodes[parent]
                        for k in ("rotation", "translation", "scale", "matrix")
                    )
                ):
                    raise ValueError(
                        "Apply parent transforms on mesh objects before transfer"
                    )
                seen.add(parent)
            clean.append(
                {
                    k: v
                    for k, v in n.items()
                    if k
                    in (
                        "mesh",
                        "name",
                        "weights",
                        "rotation",
                        "translation",
                        "matrix",
                        "scale",
                    )
                }
            )
        for mesh in d["meshes"]:
            for prim in mesh["primitives"]:
                if prim.get("mode", 4) != 4 or "KHR_draco_mesh_compression" in prim.get(
                    "extensions", {}
                ):
                    raise ValueError("Provide uncompressed triangles")
                prim["attributes"] = {
                    k: v
                    for k, v in prim["attributes"].items()
                    if not k.startswith(("JOINTS_", "WEIGHTS_"))
                }
        d.pop("animations", None)
        d.pop("extensions", None)
        d.update(nodes=clean, scene=0, scenes=[{"nodes": list(range(len(clean)))}])
        chunk = json.dumps(d, separators=(",", ":")).encode()
        chunk += b" " * (-len(chunk) % 4)
        out.write(
            struct.pack("<4s4I", magic, 2, size - length + len(chunk), len(chunk), kind)
        )
        out.write(chunk)
        shutil.copyfileobj(f, out)


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("target", "out", "motion", "joints", "cache", "map"):
        parser.add_argument("--" + n, type=Path)
    parser.add_argument(
        "--source",
        "--rain",
        dest="source",
        type=Path,
        help="Source humanoid rig (.blend, .fbx, .glb, .gltf)",
    )
    parser.add_argument("--blender", default=os.getenv("BLENDER", "blender"))
    parser.add_argument(
        "--body-only",
        action="store_true",
        help="Export only the primary body mesh for a skinning study",
    )
    parser.add_argument("--body", help="Exact name of primary mesh object")
    parser.add_argument(
        "--helpers", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--shape-keys", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--flip", action="store_true", help="Rotate a -Z facing GLB 180 degrees"
    )
    parser.add_argument(
        "--glb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also export and verify rig.glb",
    )
    parser.add_argument("--doctor", action="store_true")
    args = parser.parse_args()
    exe = shutil.which(args.blender)
    if not exe:
        parser.error("Set --blender to the Blender executable")
    import numpy, scipy
    from landmarks.native_embedding import build_embedding

    print(
        "Python",
        sys.version.split()[0],
        "numpy",
        numpy.__version__,
        "scipy",
        scipy.__version__,
        flush=True,
    )
    print(
        subprocess.check_output([exe, "--version"], text=True).splitlines()[0],
        flush=True,
    )
    if not args.doctor:
        if not args.target or not args.out:
            parser.error("Supply --target and --out")
        if not args.source:
            candidate = os.getenv("WRAPFIT_SOURCE") or os.getenv("WRAPFIT_RAIN")
            args.source = (
                Path(candidate)
                if candidate
                else next(
                    (
                        d / "Rain_v4.blend"
                        for d in (args.target.resolve().parent, ROOT)
                        if (d / "Rain_v4.blend").is_file()
                    ),
                    None,
                )
            )
        if not args.source:
            parser.error(
                "Specify a source rig file (.blend, .fbx, .glb, .gltf) via --source or WRAPFIT_SOURCE"
            )
        if args.source.suffix.lower() not in SOURCE_SUFFIXES:
            parser.error("Unsupported source format: " + args.source.suffix)
        for file in (
            [args.target, args.source]
            + ([args.motion] if args.motion else [])
            + ([args.map] if args.map else [])
        ):
            if not file.is_file():
                parser.error("Input missing: " + str(file))
        if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
            parser.error("Use a new or empty output directory")
    native, receipt = build_embedding()
    print("Landmark solver", native.name, "rebuilt", receipt.get("rebuilt"), flush=True)
    if args.doctor:
        __import__("solve")
        print("Ready. Native client and Python imports verified.")
        return
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
    }
    cfg["rain"] = cfg["source"]
    cfg["python"] = sys.executable
    with tempfile.TemporaryDirectory(dir=out, prefix="work-") as folder:
        work = Path(folder)
        source_blend = (
            args.source.resolve()
            if args.source.suffix.lower() == ".blend"
            else work / "source.blend"
        )
        cfg["source_blend"] = str(source_blend)
        (work / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        print("01 Geometry only", flush=True)
        strip(args.target, work / "mesh.glb")
        known = False
        if args.joints:
            # Joints placed on a finished rig return to the input pose, where
            # they hold while the arms are lifted again.
            from geometry import follow_lift

            placed = json.loads(args.joints.read_text(encoding="utf8"))
            # The lift is returned about the shoulder and elbow as they are now,
            # so a joint below one that moved comes back to where it was left.
            import numpy as np

            now = {**placed.get("keep", {}), **placed.get("joints", {})}
            for side, tag in (("Left", ".L"), ("Right", ".R")):
                info = placed["lift"].get(side, {})
                if info.get("adjusted") and {"UpperArm" + tag, "LowerArm" + tag} <= set(now):
                    pivot = np.array(now["UpperArm" + tag])
                    elbow = np.array(now["LowerArm" + tag])
                    turn = np.array(info["upper_rotation"])
                    info["pivot"] = pivot.tolist()
                    info["raised_elbow"] = elbow.tolist()
                    info["elbow_pivot"] = (pivot + turn.T @ (elbow - pivot)).tolist()
            # "joints" were moved and carry the surface; "keep" only stay put.
            for group in ("joints", "keep"):
                (work / (group + ".json")).write_text(
                    json.dumps(
                        {
                            name: point.tolist()
                            for name, point in follow_lift(
                                placed.get(group, {}),
                                placed["parents"],
                                placed["lift"],
                                True,
                            ).items()
                        }
                    )
                )
            # The first fit only finds the shoulder and elbow the arms are lifted
            # about. A finished rig already has both, so that fit is not run.
            at = {
                name: point
                for group in ("keep", "joints")
                for name, point in json.loads((work / (group + ".json")).read_text()).items()
            }
            pivots = {
                side: {"pivot": at["UpperArm" + tag], "elbow": at["LowerArm" + tag]}
                for side, tag in (("Left", ".L"), ("Right", ".R"))
                if placed["lift"].get(side, {}).get("adjusted")
                and {"UpperArm" + tag, "LowerArm" + tag} <= set(at)
            }
            if pivots:
                (work / "pivots.json").write_text(json.dumps(pivots))
                known = True
        # The source rig and the unlifted target give the same landmarks on every run.
        stored = {}
        if args.cache:
            import hashlib

            def key(*parts):
                text = json.dumps(
                    [
                        [str(x.resolve()), x.stat().st_size, x.stat().st_mtime_ns]
                        if isinstance(x, Path)
                        else x
                        for x in parts
                    ]
                )
                return hashlib.sha1(text.encode()).hexdigest()[:16]

            map_text = args.map.read_text(encoding="utf8") if args.map else ""
            source = args.cache.resolve() / (
                "source-" + key(args.source, args.shape_keys, map_text, ROOT / "donor.py")
            )
            target = args.cache.resolve() / (
                "target-" + key(args.target, args.flip, args.body)
            )
            stored = {
                "donor.npz": source,
                "source.json": source,
                "target_input.json": target,
            }
            if args.source.suffix.lower() != ".blend":
                stored["source.blend"] = source
            for name, folder in stored.items():
                if (folder / name).is_file():
                    shutil.copy2(folder / name, work / name)
        stages = [("prepare", source_blend), ("solve", None)]
        refit = True
        for i, (script, scene) in enumerate(
            stages + stages + [("build", work / "scene.blend")], 2
        ):
            if known and i in (2, 3):
                continue
            if i == 4 and not known:
                refit = fitted_pivots(work)
            if i in (4, 5) and not refit:
                continue
            print(i, script, round(time.monotonic() - start, 2), flush=True)
            if script in ("prepare", "build"):
                command = [exe, "-b", "--factory-startup", "--disable-autoexec"]
                if scene and scene.is_file():
                    command.append(str(scene))
                command += [
                    "-t",
                    "8",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(ROOT / (script + ".py")),
                    "--",
                ]
            else:
                command = [sys.executable, str(ROOT / (script + ".py"))]
            subprocess.run(command + [str(work)], check=True)
            if script == "prepare":
                for name, folder in stored.items():
                    if not (folder / name).is_file() and (work / name).is_file():
                        folder.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(work / name, folder / name)
        results = ["rig.blend", "report.json"] + ["rig.glb"] * args.glb
        for name in results:
            if not (work / name).stat().st_size:
                raise ValueError("Empty " + name)
        for name in results:
            (work / name).rename(out / name)
    print("Complete", out, round(time.monotonic() - start, 2), "seconds")


def fitted_pivots(work):
    """Write the first fit's arm joints as the pivots of a second lift."""
    import numpy as np

    lift = json.loads((work / "report.json").read_text())["target_rest_pose"]
    names = np.load(work / "donor.npz")["names"].tolist()
    head = np.load(work / "rig.npz")["mat"][:, :3, 3]
    placed = {}
    for group in ("keep", "joints"):
        if (work / (group + ".json")).exists():
            placed.update(json.loads((work / (group + ".json")).read_text()))
    pivots = {}
    for side, suffix in (("Left", ".L"), ("Right", ".R")):
        if not lift[side].get("adjusted"):
            continue
        pivot = np.array(lift[side]["pivot"])
        upper = np.array(lift[side]["upper_rotation"])
        elbow = head[names.index("LowerArm" + suffix)]
        joint = head[names.index("UpperArm" + suffix)]
        # The arm carries its fitted axis down with it, but the trunk that located
        # the joint along that axis stays in place. Keep the lowered axis and take
        # the point on it nearest to the joint as the trunk still holds it.
        low_joint = pivot + upper.T @ (joint - pivot)
        low_elbow = pivot + upper.T @ (elbow - pivot)
        axis = (low_elbow - low_joint) / np.linalg.norm(low_elbow - low_joint)
        pivots[side] = {
            # A shoulder the artist placed is the pivot as it stands.
            "pivot": placed.get(
                "UpperArm" + suffix,
                (low_joint + axis * np.dot(joint - low_joint, axis)).tolist(),
            ),
            "elbow": low_elbow.tolist(),
        }
    if pivots:
        (work / "pivots.json").write_text(json.dumps(pivots))
    return bool(pivots)


if __name__ == "__main__":
    main()
