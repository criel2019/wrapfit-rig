# WrapFit Rig

[한국어](README.md) | **English** | [日本語](README.ja.md) | [中文](README.zh-CN.md)

Transfer a source rig's body skinning to a humanoid GLB. Get an editable Blender rig and one baked glTF animation. Windows x64, Python, Blender, and local C++ tools are required. Assets are supplied separately.

[![WrapFit Rig demo video preview](docs/media/preview.gif)](docs/media/wrapfit_rig_promo.mp4)

[Watch full video (46 s, MP4 with audio)](docs/media/wrapfit_rig_promo.mp4) — Demo models: [Rain v4](https://studio.blender.org/characters/rain/v4/) (Blender Studio, CC BY 4.0), Anime female base model by minimoku

## Delegate to an Agent

Open this folder and send the line below to your agent:

> Transfer the body skinning from source_rig.blend to avatar.glb with WrapFit. Build both the Blender file and GLB, and verify the output.

Includes [agent instructions](AGENTS.md) and an [optional installable skill](skills/wrapfit-rig/SKILL.md). You can also run the commands below directly without installing the skill.

## Prerequisites

1. Prepare a Z-up humanoid source rig (`.blend`, `.fbx`, `.glb`, `.gltf`). Standard humanoid bone names are mapped automatically; remaining weighted deform bones are transferred as `COR-` helper bones, and shape keys driven by the source armature are transferred as pose corrective keys. Specify the file with `--source` or `WRAPFIT_SOURCE` (override auto-mapping with `--map map.json`). Blender Rigify and Auto-Rig Pro (`.blend`) rigs automatically switch to FK mode and drive their control bones directly (`upper_arm_fk`/`c_arm_fk`, `forearm_fk`/`c_forearm_fk`, `thigh_fk`/`c_thigh_fk`, `shin_fk`/`c_leg_fk`, spine, neck, head, fingers, etc.), keeping control/MCH-driven helper bones, twist chains, and pose corrective keys live (facial deform weights are folded into `Head` and facial expression drivers are excluded). Legacy `--rain` / `WRAPFIT_RAIN` aliases and automatic lookup of `Rain_v4.blend` next to the target or in this folder remain supported, and [Blender Studio Rain v4](https://studio.blender.org/characters/rain/v4/) preserves its dedicated control path and attribution.
2. The target must be a standing, front-facing (+Z up) humanoid GLB in meters in a T- or A-pose. Fingers and legs must be separated, and the body must be a single connected mesh object. Head, hair, and clothing may be separate objects. Embed triangles and textures and apply parent object transforms. Draco compression, external URIs, and rigid ornaments parented directly to bones are not supported.
3. Run Blender and standalone Python on Windows x64. Validated environment: Blender 5.2.1 LTS, Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0. These versions record the tested setup; when using an existing environment, run the check command below first. Use `python -m pip install -r requirements.txt` only when setting up a fresh virtual environment.
4. The first run compiles the bundled [Pinocchio source](landmarks/native/NOTICE.md) locally using Visual Studio's MSVC x64 C++ tools and the Windows SDK. Set `MOTIONROOM_RIG_NATIVE_CACHE` for a custom cache directory, or `MOTIONROOM_RIG_EMBEDDING_EXE` to use a self-built compatible EXE with its DLL in the same folder. No compilers or models are downloaded automatically.

## Usage

If Blender is not on your PowerShell `PATH`, pass `--blender "path/to/blender.exe"` to each command or set the `BLENDER` environment variable.

```powershell
python rig.py --doctor
python rig.py --target "avatar.glb" --source "source_rig.blend" --out "results/avatar"
```

By default, **both helper bones and pose corrective shape keys are enabled**. Append the flags below as needed. The output directory must be new or empty.

| Desired Output | Extra Flags | Target Bones / Corrective Keys (Rain v4 example) |
|---|---|---|
| Both enabled | omit or `--helpers --shape-keys` | 90 / 71 |
| Shape keys only | `--no-helpers` | 68 / 71 |
| Helper bones only | `--no-shape-keys` | 90 / 0 |
| Base skinning | `--no-helpers --no-shape-keys` | 68 / 0 |

Disabling helpers merges each `COR-` helper's weights into the parent bone it follows. Split limb bones and fingers follow the source rig's layout. The shape-key option applies only to transferred pose correctives; existing facial blendshapes on the target are preserved. When the source rig has helpers or pose correctives, the live reference rig is kept hidden inside `rig.blend` to drive them; `rig.glb` exports only the target skin.

- Pass `--body-only` when comparing body skinning to export only the selected body mesh. If body and clothing are merged into one mesh, separate the body into its own object first. Shoulder and joint placement is most accurate when the source rig is also an unclothed body (or closely matches the target's proportions) rather than wearing loose clothing.
- To override automatic bone mapping on a custom source rig, pass `--map map.json` with a JSON object of `{"UpperArm.L": "SourceBoneName", ...}` (or the reverse direction).
- If the wrong body mesh is chosen, pass `--body "Body"` with the imported Blender mesh object name (default: tallest mesh along Z). Pass `--flip` for a `-Z`-facing GLB.
- Edit poses on the `WrapFit` armature inside `rig.blend`. Frames 0–60 hold a generated pose-check clip; clear the action and reset all pose transforms to return to the bind pose.
- `rig.glb` bakes bones and morph targets into a single animation clip. Live drivers for new animations run inside Blender. Negative corrective weights in GLB are re-encoded to 0–1 by shifting the basis shape; original values can be recovered via `[min, scale]` in `glb_weight_ranges`. Use a viewer that supports multiple weight sets.
- `report.json` records neutral bind displacement (mm), knee axis and matched section height (m), surface distance, bone/key counts, and exported track checks. `consensus=false` means cross-section and silhouette disagreed and the silhouette axis was kept; section error does not imply anatomical ground-truth error.
- Advanced `--motion clip.npz` input requires `names` (mapped Unicode bone names from the source rig), `rotation` (`F×N×3×3`, Blender Z-up world rotations relative to source rest), `translation` (`F×3`, target-scale root translation in meters), and `fps` (integer). Arbitrary motion GLBs do not match this format.

## Refining Joints with the Blender Add-on

Use the bundled Blender extension to move joints directly inside your open Blender scene and refit in place without switching files.

1. Install once from this folder (the whole directory is packaged into the extension):

   ```powershell
   blender --command extension build --source-dir . --output-dir .
   blender --command extension install-file -r user_default --enable wrapfit_rig-1.0.0.zip
   ```

2. Open the 3D Viewport sidebar (`N`) > `WrapFit` tab > **Settings**, select your **Source Rig File**, and click **Check Setup**. It verifies Python, NumPy/SciPy, and the C++ build tools.
3. Under **Create New Rig**, choose selected scene meshes or a GLB file and click **Create Rig**. Progress stages and estimated remaining time are shown; on completion, the rig is added to the current scene under a `"WrapFit <name>"` collection.
4. Click **Move Joints** to display body joints as labeled dots (Head, Shoulder, Elbow, Knee, ...). Click a dot and drag with the Move gizmo. Enable **Show Finger Joints** to edit fingers. Selected dots appear white, moved dots orange, with X-mirror enabled by default. Moved joints and offsets (mm) are listed in the panel, and **Reset** restores selected joints to their auto-fitted positions.
5. Click **Refit** to hold moved joints at their new positions and keep remaining joints in place while recomputing weights and correctives in the scene. Active actions and rig references transfer to the new rig; hand-painted weights and manually edited corrective keys are not carried over.
6. **Revert to Previous** reloads the rig from before the last refit.

Results are stored in per-run folders under the configured output directory (default: `wrapfit_results` beside the target file), keeping the most recent runs per character (configurable in Settings). Canceling removes incomplete output folders. Repeated runs with the same source rig and target reuse extracted data stored under `cache`. `rig.glb` is exported only when enabled in Create Options. CLI flags `--joints`, `--cache`, and `--no-glb` are internal options used by the add-on.

## Scope and Technical Notes

The pipeline strips skins, skeletons, and existing animations from a copy of the target GLB before importing into Blender. It extracts geometric landmarks (including fingers), initializes with RBF warping, and runs WrapFit surface registration. Low-confidence vertices detected via distance, normal mismatch, or abrupt correspondence jumps are masked and interpolated from surrounding weights and displacements. Shape keys respect vertex-group masks and relative keys and are transported according to local surface rotation and scale.

For A-pose targets, the unskinned upper arms and forearms are lifted toward the source rig's rest pose **before** surface registration, deforming the shoulder surface with the arms and torso as boundary conditions. The first fit's upper-arm and elbow joints are then used as pivots for a second lift and fit, so A-pose inputs run surface registration twice. Arm rotations and pivots are recorded in `target_rest_pose`. Penetration checks on final animation clips should be performed separately.

The bind pose stays in the lifted T-pose. Lowering the finished rig's arms by the inverse lift—with helpers and corrective drivers live—solves each vertex back through its blended skinning matrix to measure the difference from the input surface. With shape keys enabled, that delta is stored per arm as `Source_InputPose.L` / `Source_InputPose.R` (`Rain_InputPose.L` / `Rain_InputPose.R` for Rain) and driven by arm swing toward the input angle so lowering the arm reproduces the original A-pose surface. With `--no-shape-keys`, the delta is omitted rather than baked into the bind mesh (which would distort other poses); `input_shape.restored` is `false` and `residual_mm` reports the maximum gap.

Shoulder top shaping blends rotation and translation per side to minimize triangle stretch/compression (`target_rest_pose.Left/Right.rotation_blend`). When the neck loop is open, curvature is compared only across sections continuously observed on both bodies (`partial_profile: true`).

Knees adjust axis and cross-section only when leg silhouette, independent landmarks, and transferred sections agree within a local radius; any edit that flips triangles is rejected. Helpers and drivers are re-calibrated at the target's actual bind pose. For Rain v4, both `Thigh_Fwd` keys (muted by default) are enabled while other muted keys remain at 0 in GLB.

Shoulders estimate their pivot from concave axillary cross-sections and upper-arm radius, shaping the lifted shoulder ridge across anterior/posterior depths toward the source rig's contour while preserving endpoint heights and target arm length (`shoulder_position` and `target_rest_pose.*.shoulder_profile`). Where the source body meets a separate head mesh, the neck continuation surface and body-rigged weights are read together.

Clothing follows nearby body weights. Cloth collision, cloth simulation, hair physics, facial rigging, and hand/foot contact correction are not included. Non-humanoids, merged clothing-without-body models, and fused fingers may fail landmark extraction. Always inspect animated silhouettes visually after verification.

[Components and Attribution](NOTICE.md) · [License](LICENSE)

## Star History

<a href="https://www.star-history.com/#criel2019/wrapfit-rig&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date" />
 </picture>
</a>
