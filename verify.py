# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""Consolidate the scene export and check the actual binary tracks."""

import json, struct
import numpy as np


def check(path, samples, report, bn, prefix="Rain_"):
    with path.open("rb") as f:
        magic, version, _, size, kind = struct.unpack("<4s4I", f.read(20))
        doc = json.loads(f.read(size))
        binary = bytearray(f.read())

    def read(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        offset = 8 + v.get("byteOffset", 0) + a.get("byteOffset", 0)
        if a["componentType"] != 5126 or "byteStride" in v:
            raise ValueError("Expected packed float animation")
        return np.frombuffer(
            binary,
            dtype="<f4",
            count=a["count"] * {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]],
            offset=offset,
        )

    joints = [doc["nodes"][i]["name"] for i in doc["skins"][0]["joints"]]
    if set(joints) != {n for n in bn if report["helpers"] or not n.startswith("COR-")}:
        raise ValueError("Skin membership changed")
    combined = {"name": "WrapFit", "samplers": [], "channels": []}
    seen = set()
    morphs = 0
    peak = 0.0
    helper_motion = 0
    for anim in doc["animations"]:
        for ch in anim["channels"]:
            tag = ch["target"]
            node = doc["nodes"][tag["node"]]
            key = (tag["node"], tag["path"])
            if key in seen:
                raise ValueError("Overlapping scene tracks")
            seen.add(key)
            sam = anim["samplers"][ch["sampler"]]
            values = read(sam["output"])
            times = read(sam["input"])
            if not np.isfinite(values).all() or not np.all(np.diff(times) > 0):
                raise ValueError("Invalid animation data")
            if (
                node["name"].startswith("COR-")
                and np.ptp(values.reshape(len(times), -1), axis=0).max() > 1e-5
            ):
                helper_motion += 1
            if tag["path"] == "weights":
                names = doc["meshes"][node["mesh"]]["extras"]["targetNames"]
                indices = [j for j, n in enumerate(names) if n.startswith(prefix)]
                if indices:
                    morphs += len(indices)
                    actual = values.reshape(len(times), len(names))[:, indices]
                    if len(times) != len(samples):
                        # The exporter stores a track that never changes as its ends.
                        if np.ptp(actual, axis=0).max() > 0:
                            raise ValueError(
                                "Corrective track not sampled at scene rate"
                            )
                        actual = np.repeat(actual[:1], len(samples), axis=0)
                    expected = np.array(
                        [[s.get(names[i], 0.0) for i in indices] for s in samples]
                    )
                    for col, idx in enumerate(indices):
                        if names[idx] in report.get("glb_weight_ranges", {}):
                            lo, span = report["glb_weight_ranges"][names[idx]]
                            actual[:, col] = actual[:, col] * span + lo
                    peak = float(np.max(abs(actual - expected)))
                    if peak > 1e-4:
                        raise ValueError(
                            "Corrective playback differs from live keys: " + str(peak)
                        )
            combined["channels"].append(
                dict(target=tag, sampler=len(combined["samplers"]))
            )
            combined["samplers"].append(sam)
    if morphs != report["correctives"]:
        raise ValueError("Missing corrective targets")
    doc["animations"] = [combined]
    chunk = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    chunk += b" " * (-len(chunk) % 4)
    with path.open("wb") as f:
        f.write(
            struct.pack(
                "<4s4I", magic, version, 20 + len(chunk) + len(binary), len(chunk), kind
            )
        )
        f.write(chunk)
        f.write(binary)
    return dict(
        joints=len(joints),
        correctives=morphs,
        peak_weight_error=peak,
        moving_helper_tracks=helper_motion,
        animations=1,
    )
