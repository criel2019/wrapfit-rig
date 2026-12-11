# Components and attribution

- WrapFit Rig, copyright 2026 criel2019, [MPL-2.0](LICENSE). This covers the Blender adapter and the landmark modules, which were extracted from the character rig backend. Files that name another license below keep it. Only the placement and analysis subset of the backend is included. The native bone heat implementation is excluded.
- WrapFit geometry solver and surface query, copyright 2026 criel2019, [MIT](licenses/WrapFit-MIT.txt). The package exports the two functions used in this workflow.
- Pinocchio, copyright 2007 Ilya Baran, and the included native client, [LGPL-2.1-or-later](landmarks/native/pinocchio/COPYING). See [source revision, modifications, rebuild and DLL replacement](landmarks/native/NOTICE.md).
- Weight inpainting reference material, copyright 2024 Rinat Abdrashitov, [MIT](licenses/weight-inpainting-MIT.txt). See [Robust Skin Weights Transfer via Weight Inpainting](https://www.dgp.toronto.edu/~rinat/projects/RobustSkinWeightsTransfer/). This integration uses a regularized graph solve.
- Blender, Python, NumPy and SciPy are supplied by the user. No runtime binaries are included.

## Rain and generated files

Rain Rig (CC) Blender Foundation | studio.blender.org
[Rain v4](https://studio.blender.org/characters/rain/v4/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Changes include fitting Rain's skeleton and body weights to another surface, transporting pose displacements, calibrating the helper and corrective systems, and optionally baking animation. Preserve the credit, link, license and change notice when sharing applicable outputs. The live .blend can include Rain control data. Verify rights for the target, animation, clothing and audio separately. The source distribution includes none of those assets.
