# Copyright 2026 criel2019
# SPDX-License-Identifier: MPL-2.0
"""WrapFit Rig in the 3D view sidebar.

Runs the transfer in rig.py beside this file, brings the finished rig into the
open scene, and runs it again with the joints the animator moved held in place.
"""

import atexit
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import blf
import bpy
import gpu
from bpy_extras.view3d_utils import location_3d_to_region_2d
from gpu_extras.batch import batch_for_shader
from mathutils import Vector

TOOL = Path(__file__).parent
MIDDLE = {"UpperLeg2", "LowerLeg2", "UpperArm2", "LowerArm2"}
# The joint at the start of each bone, by the name an animator calls it.
JOINTS = {
    "Hips": "골반",
    "Spine": "허리",
    "Spine2": "등",
    "Chest": "가슴",
    "Neck": "목",
    "Head": "머리",
    "Shoulder": "쇄골",
    "UpperArm": "어깨",
    "LowerArm": "팔꿈치",
    "Hand": "손목",
    "UpperLeg": "고관절",
    "LowerLeg": "무릎",
    "Foot": "발목",
    "Toe": "발가락",
}
FINGERS = {"Thumb": "엄지", "Index": "검지", "Middle": "중지", "Ring": "약지", "Little": "소지"}
KNUCKLES = {"Palm": "손바닥", "Proximal": "첫 마디", "Intermediate": "둘째 마디", "Distal": "끝 마디"}
CIRCLE = [(math.cos(i * math.pi / 8), math.sin(i * math.pi / 8)) for i in range(16)]
STAGES = {
    1: "캐릭터 읽기",
    2: "기준점 찾기",
    3: "표면 맞추기",
    4: "팔을 올려 다시 준비",
    5: "다시 맞추기",
    6: "리그 조립",
}
# Seconds each stage took on the last run, until this machine has its own.
TYPICAL = {"1": 2, "2": 50, "3": 11, "4": 7, "5": 10, "6": 10}
KNOWN = [
    ("No module named", "이 Python 에 NumPy 또는 SciPy 가 없습니다. 설정에서 다른 Python 을 고르세요"),
    ("Specify a source rig", "설정에서 원본 리그 파일을 정하세요"),
    ("Specify a trusted Rain", "설정에서 원본 리그 파일을 정하세요"),
    ("Input missing", "입력 파일이 없습니다"),
    ("Visual Studio", "C++ 빌드 도구(Visual Studio Build Tools)가 필요합니다"),
    ("Set --blender", "Blender 실행 파일을 찾지 못했습니다"),
    ("Unsupported source format", "지원하지 않는 원본 리그 형식입니다 (.blend, .fbx, .glb, .gltf)"),
    ("No armature with skinned deform meshes", "원본 파일에 스키닝된 사람형 리그가 없습니다"),
    ("Apply parent transforms", "대상 메시의 상위 오브젝트 변환을 먼저 적용(Apply)하세요"),
    ("Unknown deform group", "원본 리그의 변형 본 구성을 읽지 못했습니다"),
    ("Incomplete donor skin", "원본 리그의 몸 스키닝이 비어 있습니다"),
    ("Missing required bones", "원본 리그에서 필수 사람형 본을 찾지 못했습니다"),
    ("must be Z-up", "원본 리그는 Z축이 위를 향해야 합니다"),
    ("No usable wrist", "캐릭터에서 손을 찾지 못했습니다"),
    ("no knee contour", "캐릭터에서 무릎을 찾지 못했습니다"),
    ("missing inter-leg bridge", "캐릭터의 두 다리 사이를 찾지 못했습니다"),
    ("No anatomical analysis surface", "고른 메시에서 몸을 찾지 못했습니다. 몸 메시를 함께 고르세요"),
    ("Body has no", "몸 메시가 비어 있습니다"),
]
job = {}
dots = []


def settings():
    return bpy.context.preferences.addons[__package__].preferences


def python_path():
    return settings().python or shutil.which("python") or shutil.which("py") or ""


def source_path():
    return (
        bpy.path.abspath(settings().rain)
        or os.environ.get("WRAPFIT_SOURCE")
        or os.environ.get("WRAPFIT_RAIN", "")
    )


def finished_rig(context=None):
    """The WrapFit armature the user is working on, the active one first."""
    context = context or bpy.context
    ob = context.object
    while ob:
        if "wrapfit_heads" in ob:
            return ob
        ob = ob.parent
    return next((o for o in context.scene.objects if "wrapfit_heads" in o), None)


def joint_heads(ob):
    """Joints an animator may place, in the armature's own space."""
    editing = ob.mode == "EDIT"
    return {
        b.name: list(b.head if editing else b.head_local)
        for b in (ob.data.edit_bones if editing else ob.data.bones)
        if not b.name.startswith("COR-") and b.name.rsplit(".", 1)[0] not in MIDDLE
    }


def is_finger(name):
    return name.split(" ")[0] in FINGERS


def joint_label(name, side=True):
    """'LowerArm.L' -> '왼쪽 팔꿈치', 'Index Distal.R' -> '오른쪽 검지 끝 마디'."""
    base, _, end = name.partition(".")
    words = base.split(" ")
    if words[0] in FINGERS:
        label = FINGERS[words[0]] + " " + KNUCKLES.get(words[-1], words[-1])
    else:
        label = JOINTS.get(base, base)
    where = {"L": "왼쪽 ", "R": "오른쪽 "}.get(end, "") if side else ""
    return where + label


def show_joints(ob):
    """In edit mode, leave only the joints to place: the body, and the fingers when asked."""
    fingers = bpy.context.window_manager.wrapfit_fingers
    placeable = joint_heads(ob)
    for bone in ob.data.edit_bones:
        bone.hide = bone.name not in placeable or (is_finger(bone.name) and not fingers)
        if bone.hide:
            bone.select = bone.select_head = bone.select_tail = False


def fingers_changed(self, context):
    ob = finished_rig(context)
    if ob and ob.mode == "EDIT":
        show_joints(ob)


def draw_joints():
    """Each joint of the rig being edited as a named dot: orange once moved, white when selected."""
    context = bpy.context
    ob = context.object
    if not ob or ob.mode != "EDIT" or "wrapfit_heads" not in ob:
        return
    fitted = json.loads(ob["wrapfit_heads"])
    scale = context.preferences.system.ui_scale
    spots = {}
    for bone in ob.data.edit_bones:
        if not bone.hide and bone.name in fitted:
            at = location_3d_to_region_2d(context.region, context.region_data, ob.matrix_world @ bone.head)
            if at is not None:
                spots[bone.name] = at
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    # One line from each joint to the joint above it, so the limbs read as a stick figure.
    limbs = []
    for bone in ob.data.edit_bones:
        above = bone.parent
        while above and above.name not in spots:
            above = above.parent
        if above and bone.name in spots:
            limbs += [spots[above.name], spots[bone.name]]
    gpu.state.line_width_set(2 * scale)
    shader.uniform_float("color", (0.25, 0.75, 1, 0.55))
    batch_for_shader(shader, "LINES", {"pos": limbs}).draw(shader)
    gpu.state.line_width_set(1)
    blf.size(0, 14 * scale)
    blf.enable(0, blf.SHADOW)
    blf.shadow(0, 3, 0, 0, 0, 1)
    blf.shadow_offset(0, 1, -1)
    order = sorted(spots, key=lambda name: not ob.data.edit_bones[name].select_head)
    sizes, taken = {}, []
    for name in reversed(order):  # selected dots last, so they sit on top
        bone, at = ob.data.edit_bones[name], spots[name]
        moved = (bone.head - Vector(fitted[name])).length > 1e-4
        size = sizes[name] = (3.5 if is_finger(name) else 6) * scale
        color = (1, 1, 1, 1) if bone.select_head else (1, 0.5, 0.1, 1) if moved else (0.25, 0.75, 1, 1)
        for radius, fill in ((size + 2 * scale, (0, 0, 0, 0.85)), (size, color)):
            ring = [(at.x + x * radius, at.y + y * radius) for x, y in CIRCLE]
            shader.uniform_float("color", fill)
            batch_for_shader(shader, "TRI_FAN", {"pos": ring}).draw(shader)
        taken.append((at.x - size - 2 * scale, at.y - size - 2 * scale, 2 * size + 4 * scale, 2 * size + 4 * scale))
    # Names go on after every dot, each in the first place beside its dot that covers no dot and no other name.
    # Selected joints first: their names always show, and the others give way.
    high = 16 * scale
    for name in order:
        chosen = ob.data.edit_bones[name].select_head
        if not chosen and (is_finger(name) or name.endswith(".R")):
            continue
        at, gap = spots[name], sizes[name] + 6 * scale
        label = joint_label(name, side=chosen)
        wide = blf.dimensions(0, label)[0]
        right, left = (at.x + gap, at.y - 5 * scale), (at.x - gap - wide, at.y - 5 * scale)
        # The spine's names start left of the dots and the limbs' right, so they do not pile up.
        places = [right, left] if name.endswith(".L") else [left, right]
        places += [(at.x - wide / 2, at.y + gap), (at.x - wide / 2, at.y - gap - high)]
        free = [(x, y) for x, y in places
                if not any(x < bx + bw and bx < x + wide and y < by + bh and by < y + high for bx, by, bw, bh in taken)]
        if free or chosen:
            x, y = free[0] if free else places[0]
            taken.append((x, y - 3 * scale, wide, high))
            blf.color(0, 1, 1, 1, 1)
            blf.position(0, x, y, 0)
            blf.draw(0, label)
    blf.disable(0, blf.SHADOW)
    gpu.state.blend_set("NONE")


def moved_joints(ob):
    """Names and millimetres of the joints that left their fitted place."""
    fitted = json.loads(ob["wrapfit_heads"])
    moved = {}
    for name, head in joint_heads(ob).items():
        gap = sum((a - b) ** 2 for a, b in zip(head, fitted.get(name, head))) ** 0.5
        if gap > 1e-4:
            moved[name] = gap * 1000
    return moved


def missing_joints(ob):
    return sorted(set(json.loads(ob["wrapfit_heads"])) - set(joint_heads(ob)))


def redraw():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            area.tag_redraw()


def results_folder(target=None):
    if settings().results:
        return Path(bpy.path.abspath(settings().results))
    if target:
        return Path(target).parent / "wrapfit_results"
    home = Path(bpy.data.filepath).parent if bpy.data.filepath else Path.home()
    return home / "wrapfit_results"


def options():
    s = settings()
    chosen = ["--helpers" if s.helpers else "--no-helpers"]
    chosen += ["--shape-keys" if s.shape_keys else "--no-shape-keys"]
    chosen += ["--glb" if s.glb else "--no-glb"]
    chosen += ["--flip"] * s.flip + ["--body-only"] * s.body_only
    return chosen + (["--body", s.body] if s.body else [])


def launch(operator, kind, command, log, **noted):
    if not Path(python_path() or "?").is_file():
        operator.report({"ERROR"}, "Python 실행 파일을 찾을 수 없습니다. 설정에서 고르세요")
        return {"CANCELLED"}
    job.clear()
    job.update(
        kind=kind,
        process=subprocess.Popen(
            [python_path(), str(TOOL / "rig.py")]
            + command
            + ["--blender", bpy.app.binary_path],
            cwd=TOOL,
            stdout=log.open("w", encoding="utf8"),
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ),
        log=log,
        began=time.monotonic(),
        **noted,
    )
    bpy.app.timers.register(watch, first_interval=1, persistent=True)
    return {"FINISHED"}


def start(operator, target, source, chosen, joints=None, old=None):
    """Run rig.py on a new result folder and watch it from a timer."""
    for path, label in [(target, "대상 GLB 파일이 없습니다"), (source, "원본 리그 파일이 없습니다")]:
        if not Path(path).is_file():
            operator.report({"ERROR"}, f"{label}: {path or '설정에서 정하세요'}")
            return {"CANCELLED"}
    results = results_folder(target)
    results.mkdir(parents=True, exist_ok=True)
    out = results / f"{Path(target).stem}_{time.strftime('%Y%m%d_%H%M%S')}"
    command = ["--target", target, "--source", source, "--out", str(out)]
    command += ["--cache", str(results / "cache")] + chosen
    placed = results / (out.name + "_joints.json")
    if joints:
        placed.write_text(json.dumps(joints), encoding="utf8")
        command += ["--joints", str(placed)]
    timing = results / "cache" / "timing.json"
    return launch(
        operator,
        "refit" if joints else "create",
        command,
        results / (out.name + ".log"),
        out=out,
        placed=placed,
        timing=timing,
        typical=json.loads(timing.read_text()) if timing.is_file() else TYPICAL,
        old=old.name if old else None,
        sent=joint_heads(old) if old else {},
        meta={
            "target": target,
            "source": source,
            "rain": source,
            "options": chosen,
            "pins": sorted(joints["joints"]) if joints else [],
            "auto": json.loads(old["wrapfit_auto"]) if old else None,
            "previous": old["wrapfit_folder"] if old else "",
        },
    )


def log_lines():
    return [
        line
        for line in job["log"].read_text(encoding="utf8", errors="replace").splitlines()
        if line.strip()
    ]


def stage_starts():
    """Seconds from the start at which each numbered stage began."""
    starts = {"1": 0.0}
    for words in map(str.split, log_lines()):
        if len(words) == 3 and words[1] in ("prepare", "solve", "build"):
            starts[words[0]] = float(words[2])
    return starts


def explain(lines):
    text = "\n".join(lines)
    for sign, meaning in KNOWN:
        if sign in text:
            return meaning
    # The last line is the launcher repeating its command; the cause sits above it.
    causes = [x for x in lines if "Error: " in x and "CalledProcessError" not in x]
    return (causes[-1] if causes else lines[-1] if lines else "실행하지 못했습니다")[:160]


def discard():
    """Remove what an unfinished run left behind."""
    shutil.rmtree(job["out"], ignore_errors=True)
    job["placed"].unlink(missing_ok=True)
    if job.get("export"):
        Path(job["export"]).unlink(missing_ok=True)


def stop_job():
    if "process" in job:
        job["stopped"] = True
        subprocess.run(
            ["taskkill", "/PID", str(job["process"].pid), "/T", "/F"],
            creationflags=subprocess.CREATE_NO_WINDOW,
            capture_output=True,
        )


def watch():
    code = job["process"].poll()
    if code is None:
        starts = stage_starts()
        job["stage"] = max(map(int, starts))
        job["stage_began"] = starts[str(job["stage"])]
        redraw()
        return 1.0
    del job["process"]
    try:
        if job["kind"] == "check":
            job["message"] = "준비됐습니다" if not code else explain(log_lines())
            job["failed"] = bool(code)
        elif job.get("stopped"):
            discard()
            job["log"].unlink(missing_ok=True)
            job["message"] = "취소했습니다"
        elif code:
            discard()
            job["message"] = explain(log_lines())
            job["failed"] = True
        else:
            finish()
    except Exception as error:
        job["message"] = f"결과를 씬에 들이지 못했습니다: {error}"[:160]
        job["failed"] = True
    redraw()
    return None


def finish():
    starts = stage_starts()
    seconds = time.monotonic() - job["began"]
    order = sorted(starts, key=int)
    took = {a: starts[b] - starts[a] for a, b in zip(order, order[1:])}
    took[order[-1]] = seconds - starts[order[-1]]
    # A refit skips stages, and their times from the first run stay on record.
    job["timing"].write_text(json.dumps({**job["typical"], **took}))
    job["placed"].unlink(missing_ok=True)
    old = bpy.data.objects.get(job["old"]) if job["old"] else None
    late = {}
    if old:
        # Joints moved while the refit ran are still to be fitted.
        late = {
            name: head
            for name, head in joint_heads(old).items()
            if name in job["sent"]
            and max(abs(a - b) for a, b in zip(head, job["sent"][name])) > 1e-4
        }
    ob = bring(job["out"], old, job["meta"])
    if late:
        bpy.ops.object.mode_set(mode="EDIT")
        for name, head in late.items():
            ob.data.edit_bones[name].head = head
        bpy.ops.object.mode_set(mode="OBJECT")
    for name in job.get("source", []):
        # The rig carries its own copy of the mesh on the same spot.
        if name in bpy.data.objects:
            bpy.data.objects[name].hide_set(True)
    tidy(Path(job["meta"]["target"]).stem)
    job["message"] = f"끝났습니다 · {round(seconds)}초"
    try:
        import winsound

        winsound.MessageBeep()
    except Exception:
        pass


def bring(folder, old=None, meta=None):
    """Append a finished rig to this scene, in place of the rig it replaces."""
    folder = Path(folder)
    note = folder / "wrapfit.json"
    meta = meta or json.loads(note.read_text(encoding="utf8"))
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        scene, layer = bpy.context.scene, bpy.context.view_layer
        had_text = {t.name for t in bpy.data.texts}
        with bpy.data.libraries.load(str(folder / "rig.blend")) as (source, wanted):
            wanted.scenes = source.scenes[:1]
            wanted.texts = [t for t in source.texts if t.startswith("WrapFit")]
        made = wanted.scenes[0]
        for text in wanted.texts:
            # One copy of the attribution text is enough.
            if text.name.rsplit(".", 1)[0] in had_text:
                bpy.data.texts.remove(text)
        if "attribution" in made and "attribution" not in scene:
            scene["attribution"] = made["attribution"]
        parts = list(made.objects)
        hidden = [o for o in parts if o.hide_get(view_layer=made.view_layers[0])]
        group = bpy.data.collections.new("WrapFit " + Path(meta["target"]).stem)
        scene.collection.children.link(group)
        for child in list(made.collection.children):
            group.children.link(child)
        for part in list(made.collection.objects):
            group.objects.link(part)
        bpy.data.scenes.remove(made)
        layer.update()
        for part in parts:
            part["wrapfit_part"] = folder.name
            part.hide_set(part in hidden)
        ob = next(
            o for o in parts if o.type == "ARMATURE" and o.name.split(".")[0] == "WrapFit"
        )
        report = json.loads((folder / "report.json").read_text(encoding="utf8"))
        heads = joint_heads(ob)
        meta["auto"] = meta.get("auto") or heads
        note.write_text(json.dumps(meta), encoding="utf8")
        src = meta.get("source") or meta.get("rain", "")
        ob["wrapfit_heads"] = json.dumps(heads)
        ob["wrapfit_auto"] = json.dumps(meta["auto"])
        ob["wrapfit_lift"] = json.dumps(report.get("target_rest_pose", {}))
        ob["wrapfit_pins"] = json.dumps(meta["pins"])
        ob["wrapfit_target"] = meta["target"]
        ob["wrapfit_source"] = src
        ob["wrapfit_rain"] = src
        ob["wrapfit_options"] = json.dumps(meta["options"])
        ob["wrapfit_folder"] = str(folder)
        ob["wrapfit_previous"] = meta["previous"]
        ob.data.use_mirror_x = old.data.use_mirror_x if old else True
        if old:
            replace(old, ob)
        for item in parts + [group] + list(group.children):
            base, _, count = item.name.rpartition(".")
            kind = bpy.data.objects if isinstance(item, bpy.types.Object) else bpy.data.collections
            if count.isdigit() and base and base not in kind:
                item.name = base
        if ob.data.name != "WrapFit" and "WrapFit" not in bpy.data.armatures:
            ob.data.name = "WrapFit"
        for other in bpy.context.selected_objects:
            other.select_set(False)
        ob.select_set(True)
        layer.objects.active = ob
        if not old:
            frame(ob)
        bpy.ops.ed.undo_push(message="WrapFit 리그")
    return ob


def replace(old, ob):
    """Hand the old rig's animation and users to the new one and remove it."""
    animation = old.animation_data
    if animation and animation.action:
        mine = ob.animation_data_create()
        check = mine.action
        mine.action = animation.action
        if animation.action_slot:
            mine.action_slot = animation.action_slot
        if check and not check.users:
            bpy.data.actions.remove(check)
    tag = old.get("wrapfit_part")
    groups = {c for o in bpy.data.objects if o.get("wrapfit_part") == tag for c in o.users_collection}
    bpy.data.batch_remove(
        [o for o in bpy.data.objects if o.get("wrapfit_part") == tag and o != old]
    )
    old.user_remap(ob)
    bpy.data.objects.remove(old)
    mine = set(ob.users_collection)
    for group in sorted(groups, key=lambda c: len(c.children)):
        if (
            group.name.startswith(("WrapFit", "Rain |", "Source |"))
            or " | Corrective drivers" in group.name
        ) and not (
            {o for o in group.all_objects} - {ob}
        ):
            if ob.name in group.objects and len(mine) > 1:
                group.objects.unlink(ob)
                mine.discard(group)
            if not group.all_objects:
                bpy.data.collections.remove(group)


def frame(ob):
    """Bring a newly made rig into view."""
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if area.type == "VIEW_3D" and region:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    bpy.ops.view3d.view_selected()


def tidy(stem):
    """Keep the newest results of this character and the ones the scene uses."""
    keep = settings().keep
    if not keep:
        return
    used = {
        Path(o[key]).name
        for o in bpy.data.objects
        if "wrapfit_folder" in o
        for key in ("wrapfit_folder", "wrapfit_previous")
        if o[key]
    }
    runs = sorted(
        (
            f
            for f in job["out"].parent.glob(stem + "_*")
            if (f / "wrapfit.json").is_file()
        ),
        key=lambda f: f.name,
    )
    for folder in runs[:-keep]:
        if folder.name not in used:
            shutil.rmtree(folder, ignore_errors=True)
    for log in job["out"].parent.glob("*_" + "[0-9]" * 8 + "_" + "[0-9]" * 6 + ".log"):
        # Records of runs whose folder is gone, apart from the one just shown.
        if log != job["log"] and not log.with_suffix("").is_dir():
            log.unlink(missing_ok=True)


def chosen_meshes(context):
    return [o for o in context.selected_objects if o.type == "MESH"]


class WRAPFIT_OT_create(bpy.types.Operator):
    bl_idname = "wrapfit.create"
    bl_label = "리그 만들기"
    bl_description = "캐릭터에 원본 리그의 스키닝을 옮겨 이 씬에 들입니다"

    @classmethod
    def poll(cls, context):
        return "process" not in job and (
            settings().source == "FILE" or bool(chosen_meshes(context))
        )

    def invoke(self, context, event):
        if finished_rig(context):
            return context.window_manager.invoke_confirm(
                self,
                event,
                title="새 리그 만들기",
                message="리그를 처음부터 하나 더 만듭니다. 관절만 고치려면 '다시 맞추기'를 쓰세요.",
                confirm_text="새로 만들기",
            )
        return self.execute(context)

    def execute(self, context):
        s = settings()
        target = bpy.path.abspath(s.target)
        if s.source == "SELECTED":
            meshes = chosen_meshes(context)
            if not all(len(o.data.polygons) for o in meshes):
                self.report({"ERROR"}, "선택한 메시에 면이 없습니다")
                return {"CANCELLED"}
            results = results_folder()
            results.mkdir(parents=True, exist_ok=True)
            name = bpy.path.clean_name((context.object or meshes[0]).name)
            target = str(results / f"{name}.glb")
            for other in context.selected_objects:
                other.select_set(other in meshes)
            bpy.ops.export_scene.gltf(
                filepath=target,
                export_format="GLB",
                use_selection=True,
                export_animations=False,
            )
        result = start(self, target, source_path(), options())
        if s.source == "SELECTED":
            if result == {"FINISHED"}:
                job["source"] = [o.name for o in meshes]
                job["export"] = target
            else:
                Path(target).unlink(missing_ok=True)
        return result


class WRAPFIT_OT_edit(bpy.types.Operator):
    bl_idname = "wrapfit.edit"
    bl_label = "관절 옮기기"
    bl_description = "관절을 이름 붙은 점으로 보여 주고, 골라서 옮길 수 있게 합니다"

    @classmethod
    def poll(cls, context):
        return "process" not in job and finished_rig(context) is not None

    def execute(self, context):
        ob = finished_rig(context)
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for other in context.selected_objects:
            other.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        ob.show_in_front = True
        if context.space_data and context.space_data.type == "VIEW_3D":
            context.space_data.overlay.show_bones = True
        bpy.ops.object.mode_set(mode="EDIT")
        for bone in ob.data.edit_bones:
            bone.select = bone.select_head = bone.select_tail = False
        show_joints(ob)
        if context.space_data and context.space_data.type == "VIEW_3D":
            bpy.ops.wm.tool_set_by_id(name="builtin.move")
        return {"FINISHED"}


class WRAPFIT_OT_reset(bpy.types.Operator):
    bl_idname = "wrapfit.reset"
    bl_label = "선택한 관절을 자동 위치로"
    bl_description = "선택한 관절을 처음 자동으로 잡힌 자리로 돌리고 고정을 풉니다"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        ob = finished_rig(context)
        return ob is not None and ob.mode == "EDIT" and context.object == ob

    def execute(self, context):
        ob = finished_rig(context)
        auto = json.loads(ob["wrapfit_auto"])
        pins = set(json.loads(ob["wrapfit_pins"]))
        for bone in ob.data.edit_bones:
            if (bone.select or bone.select_head) and bone.name in auto:
                bone.head = auto[bone.name]
                if bone.use_connect and bone.parent:
                    bone.parent.tail = auto[bone.name]
                pins.discard(bone.name)
        ob["wrapfit_pins"] = json.dumps(sorted(pins))
        return {"FINISHED"}


class WRAPFIT_OT_refit(bpy.types.Operator):
    bl_idname = "wrapfit.refit"
    bl_label = "다시 맞추기"
    bl_description = "옮긴 관절을 그 자리에 두고 웨이트와 보정을 다시 계산합니다"

    @classmethod
    def poll(cls, context):
        ob = finished_rig(context)
        return (
            "process" not in job
            and ob is not None
            and not missing_joints(ob)
            and bool(moved_joints(ob))
        )

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(
            self,
            event,
            title="다시 맞추기",
            message="직접 칠한 웨이트와 고친 보정 키는 새 결과로 넘어오지 않습니다.",
            confirm_text="다시 맞추기",
        )

    def execute(self, context):
        ob = finished_rig(context)
        moved = moved_joints(ob)
        if ob.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        heads = joint_heads(ob)
        # Both shoulders always steer the fit: the arms are lifted again about them.
        placed = set(json.loads(ob["wrapfit_pins"])) | set(moved)
        placed |= {"UpperArm.L", "UpperArm.R"}
        return start(
            self,
            ob["wrapfit_target"],
            ob.get("wrapfit_source") or ob["wrapfit_rain"],
            json.loads(ob["wrapfit_options"]),
            {
                "joints": {n: heads[n] for n in placed if n in heads},
                "keep": {n: p for n, p in heads.items() if n not in placed},
                "parents": {b.name: b.parent.name for b in ob.data.bones if b.parent},
                "lift": json.loads(ob["wrapfit_lift"]),
            },
            ob,
        )


class WRAPFIT_OT_previous(bpy.types.Operator):
    bl_idname = "wrapfit.previous"
    bl_label = "이전 결과로 되돌리기"
    bl_description = "마지막 다시 맞추기 전의 리그를 다시 들입니다"

    @classmethod
    def poll(cls, context):
        ob = finished_rig(context)
        return (
            "process" not in job
            and ob is not None
            and bool(ob.get("wrapfit_previous"))
            and Path(ob["wrapfit_previous"], "rig.blend").is_file()
        )

    def execute(self, context):
        ob = finished_rig(context)
        bring(ob["wrapfit_previous"], ob)
        job.pop("failed", None)
        job["message"] = "이전 결과로 되돌렸습니다"
        return {"FINISHED"}


class WRAPFIT_OT_check(bpy.types.Operator):
    bl_idname = "wrapfit.check"
    bl_label = "준비 확인"
    bl_description = "Python, NumPy·SciPy, 계산 도구가 준비됐는지 확인합니다. 처음에는 1분쯤 걸립니다"

    @classmethod
    def poll(cls, context):
        return "process" not in job

    def execute(self, context):
        return launch(
            self, "check", ["--doctor"], Path(bpy.app.tempdir) / "wrapfit_check.log"
        )


class WRAPFIT_OT_stop(bpy.types.Operator):
    bl_idname = "wrapfit.stop"
    bl_label = "취소"
    bl_description = "실행 중인 계산을 멈추고 만들던 결과를 지웁니다"

    def execute(self, context):
        stop_job()
        return {"FINISHED"}


class WRAPFIT_OT_log(bpy.types.Operator):
    bl_idname = "wrapfit.log"
    bl_label = "기록 열기"
    bl_description = "마지막 실행의 기록 파일을 엽니다"

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=str(job["log"]))
        return {"FINISHED"}


def draw_running(layout):
    if job["kind"] == "check":
        layout.label(text="준비 확인 중", icon="TIME")
        layout.operator("wrapfit.stop", icon="CANCEL")
        return
    stage = job.get("stage", 1)
    typical = job["typical"]
    spent = time.monotonic() - job["began"]
    in_stage = spent - job.get("stage_began", 0.0)
    left = max(typical.get(str(stage), 10) - in_stage, 1) + sum(
        typical.get(str(k), 0)
        for k in STAGES
        if k > stage and not (job["kind"] == "refit" and k in (2, 3))
    )
    layout.progress(
        factor=spent / (spent + left),
        text=f"{STAGES[stage]} · 약 {round(left)}초 남음",
    )
    layout.operator("wrapfit.stop", icon="CANCEL")


def draw_rig(layout, context, ob):
    box = layout.box()
    box.label(text=ob.name, icon="ARMATURE_DATA")
    missing = missing_joints(ob)
    if missing:
        box.label(text="뼈가 없습니다: " + ", ".join(missing[:3]), icon="ERROR")
        box.label(text="이름을 바꾸거나 지우지 말고 Ctrl+Z 로 되돌리세요")
        return
    if ob.mode == "EDIT":
        box.label(text="점을 눌러 고르고 화살표로 옮기세요", icon="INFO")
        box.prop(ob.data, "use_mirror_x", text="좌우 대칭으로 옮기기")
        box.prop(context.window_manager, "wrapfit_fingers")
        box.operator("wrapfit.reset", icon="LOOP_BACK")
    else:
        box.operator("wrapfit.edit", icon="BONE_DATA")
    moved = moved_joints(ob)
    if moved:
        column = box.column(align=True)
        column.label(text=f"옮긴 관절 {len(moved)}개", icon="DOT")
        ranked = sorted(moved.items(), key=lambda item: -item[1])
        for name, gap in ranked[:6]:
            row = column.row()
            row.label(text=joint_label(name))
            row.label(text=f"{gap:.1f} mm")
        if len(ranked) > 6:
            column.label(text=f"외 {len(ranked) - 6}개")
    pins = json.loads(ob["wrapfit_pins"])
    if pins:
        box.label(text=f"지정해 둔 관절 {len(pins)}개")
    box.operator("wrapfit.refit", icon="FILE_REFRESH")
    if ob.get("wrapfit_previous"):
        box.operator("wrapfit.previous", icon="LOOP_BACK")


class WRAPFIT_PT_panel(bpy.types.Panel):
    bl_idname = "WRAPFIT_PT_panel"
    bl_label = "WrapFit Rig"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "WrapFit"

    def draw(self, context):
        layout = self.layout
        s = settings()
        if "process" in job:
            draw_running(layout)
            return
        if "message" in job:
            failed = job.get("failed")
            column = layout.column(align=True)
            words, lines = job["message"].split(), [""]
            for word in words:
                if len(lines[-1]) + len(word) > 24:
                    lines.append("")
                lines[-1] = (lines[-1] + " " + word).strip()
            for index, line in enumerate(lines):
                icon = ("ERROR" if failed else "INFO") if not index else "BLANK1"
                column.label(text=line, icon=icon)
            if failed and job["log"].is_file():
                layout.operator("wrapfit.log", icon="TEXT")
        ob = finished_rig(context)
        if ob:
            draw_rig(layout, context, ob)
        header, body = layout.panel("wrapfit_new", default_closed=bool(ob))
        header.label(text="새 리그 만들기")
        if body:
            body.row().prop(s, "source", expand=True)
            if s.source == "FILE":
                body.prop(s, "target", text="")
            else:
                meshes = chosen_meshes(context)
                body.label(
                    text=", ".join(o.name for o in meshes[:3])
                    + (f" 외 {len(meshes) - 3}개" if len(meshes) > 3 else "")
                    if meshes
                    else "캐릭터 메시를 선택하세요",
                    icon="MESH_DATA" if meshes else "ERROR",
                )
            if not source_path():
                body.label(text="아래 설정에서 원본 리그 파일을 정하세요", icon="ERROR")
            body.operator("wrapfit.create")
        header, body = layout.panel("wrapfit_options", default_closed=True)
        header.label(text="만들기 옵션")
        if body:
            body.prop(s, "helpers")
            body.prop(s, "shape_keys")
            body.prop(s, "flip")
            body.prop(s, "body_only")
            body.prop(s, "body")
            body.prop(s, "glb")
        header, body = layout.panel("wrapfit_settings", default_closed=bool(source_path()))
        header.label(text="설정")
        if body:
            s.draw_paths(body)


class WrapFitSettings(bpy.types.AddonPreferences):
    bl_idname = __package__

    source: bpy.props.EnumProperty(
        name="대상",
        items=[
            ("SELECTED", "선택한 메시", "씬에서 선택한 메시로 리그를 만듭니다"),
            ("FILE", "GLB 파일", "GLB 파일로 리그를 만듭니다"),
        ],
    )
    target: bpy.props.StringProperty(
        name="대상 GLB", subtype="FILE_PATH", description="리그를 옮겨 받을 캐릭터 GLB"
    )
    rain: bpy.props.StringProperty(
        name="원본 리그 파일",
        subtype="FILE_PATH",
        description="스키닝을 가져올 원본 사람형 리그 (.blend, .fbx, .glb, .gltf)",
    )
    results: bpy.props.StringProperty(
        name="결과 폴더",
        subtype="DIR_PATH",
        description="비우면 대상 GLB 나 이 파일 옆의 wrapfit_results 폴더",
    )
    python: bpy.props.StringProperty(
        name="Python",
        subtype="FILE_PATH",
        description="NumPy 와 SciPy 가 있는 Python. 비우면 PATH 의 python",
    )
    keep: bpy.props.IntProperty(
        name="보관할 결과 수",
        default=3,
        min=0,
        description="캐릭터마다 남겨 둘 최근 결과 폴더 수. 0 이면 지우지 않습니다",
    )
    helpers: bpy.props.BoolProperty(
        name="보조 본", default=True, description="원본 리그의 보정용 보조 본을 함께 옮깁니다"
    )
    shape_keys: bpy.props.BoolProperty(
        name="자세 보정 키", default=True, description="원본 리그의 자세 보정 셰이프 키를 함께 옮깁니다"
    )
    flip: bpy.props.BoolProperty(
        name="뒤를 보는 캐릭터", description="캐릭터가 반대쪽을 보고 있으면 180도 돌립니다"
    )
    body_only: bpy.props.BoolProperty(
        name="몸 메시만", description="몸 메시 하나만 결과에 넣습니다"
    )
    body: bpy.props.StringProperty(
        name="몸 메시 이름", description="비우면 가장 큰 메시를 몸으로 봅니다"
    )
    glb: bpy.props.BoolProperty(
        name="GLB 도 내보내기", description="결과 폴더에 rig.glb 를 함께 만듭니다. 10초쯤 더 걸립니다"
    )

    def draw_paths(self, layout):
        layout.prop(self, "rain")
        layout.prop(self, "results")
        layout.prop(self, "python")
        layout.prop(self, "keep")
        layout.operator("wrapfit.check", icon="CHECKMARK")

    def draw(self, context):
        self.draw_paths(self.layout.column())


classes = [
    WrapFitSettings,
    WRAPFIT_OT_create,
    WRAPFIT_OT_edit,
    WRAPFIT_OT_reset,
    WRAPFIT_OT_refit,
    WRAPFIT_OT_previous,
    WRAPFIT_OT_check,
    WRAPFIT_OT_stop,
    WRAPFIT_OT_log,
    WRAPFIT_PT_panel,
]


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.wrapfit_fingers = bpy.props.BoolProperty(
        name="손가락 관절도 보기", update=fingers_changed
    )
    dots.append(bpy.types.SpaceView3D.draw_handler_add(draw_joints, (), "WINDOW", "POST_PIXEL"))
    atexit.register(stop_job)


def unregister():
    stop_job()
    bpy.types.SpaceView3D.draw_handler_remove(dots.pop(), "WINDOW")
    del bpy.types.WindowManager.wrapfit_fingers
    atexit.unregister(stop_job)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
