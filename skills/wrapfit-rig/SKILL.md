---
name: wrapfit-rig
description: Transfer any humanoid source rig's skinning, optional helper bones and pose corrective shape keys (.blend, .fbx, .glb, .gltf; including Rain v4) to a humanoid GLB using the WrapFit Rig checkout. Use when asked to auto-rig an avatar, apply WrapFit, or export a live Blender rig and a baked GLB.
---

Find the checkout containing rig.py, donor.py and landmarks/native. In the bundled layout it is two levels above this skill. When installed separately use the user's checkout. Read AGENTS.md and README.md there.

Run the environment check and transfer from that checkout. Resolve input paths before switching directories. Use a new output directory. Keep both options enabled unless the user requests otherwise. Inspect report.json, including joint fallback, bone count, corrective count, neutral displacement and the single animation clip. Return absolute file paths and any specific limitations. Do not publish assets.

For a body skinning comparison pass `--body-only`. Confirm the target A-to-T alignment in `target_rest_pose` and compare the actual exported mesh at the same motion frame and camera as the donor.
