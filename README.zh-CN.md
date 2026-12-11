# WrapFit Rig

[한국어](README.md) | [English](README.en.md) | [日本語](README.ja.md) | **中文**

将源骨骼绑定（Body Skinning）迁移到任意人形 GLB 角色上，输出可编辑的 Blender 绑定文件（`rig.blend`）以及一份烘焙好的 glTF 动画（`rig.glb`）。运行环境要求 Windows x64、Python、Blender 与本地 C++ 编译工具。角色资产需自行准备。

[![WrapFit Rig 演示视频预览](docs/media/preview.gif)](docs/media/wrapfit_rig_promo.mp4)

[观看完整视频（46 秒，MP4 含音频）](docs/media/wrapfit_rig_promo.mp4) — 演示模型：[Rain v4](https://studio.blender.org/characters/rain/v4/)（Blender Studio，CC BY 4.0）、Anime female base model by minimoku

## 交给 Agent 自动运行

打开此文件夹，向你的 Agent 发送下面这一句即可：

> 用 WrapFit 把 source_rig.blend 的蒙皮绑定迁移到 avatar.glb 上，同时生成 Blender 文件和 GLB 并验证结果。

仓库内附带 [Agent 使用说明](AGENTS.md) 与 [可选安装技能](skills/wrapfit-rig/SKILL.md)。即使不安装技能，也可以直接使用下方命令行。

## 准备工作

1. 准备一个 Z 轴朝上（Z-up）的人形源绑定文件（`.blend`、`.fbx`、`.glb`、`.gltf`）。标准人形骨骼名称会自动匹配；其余带权重的变形骨骼会作为 `COR-` 辅助骨骼迁移，绑定了源骨架驱动器（Driver）的形态键会作为姿态矫正形态键一并迁移。通过 `--source` 或环境变量 `WRAPFIT_SOURCE` 指定文件路径（如需覆盖自动映射，请使用 `--map map.json`）。Blender Rigify 和 Auto-Rig Pro（`.blend`）绑定会自动切换至 FK 模式并直接驱动其控制骨骼（`upper_arm_fk`/`c_arm_fk`、`forearm_fk`/`c_forearm_fk`、`thigh_fk`/`c_thigh_fk`、`shin_fk`/`c_leg_fk` 以及脊柱、颈部、头部、手指等），因此基于控制器/MCH 驱动的辅助骨骼、扭转骨骼链和姿态矫正形态键均会保持实时联动（面部变形骨骼权重会合并至 `Head`，面部表情驱动器会自动排除）。仍兼容旧参数 `--rain` / `WRAPFIT_RAIN` 以及自动查找目标旁或本目录下的 `Rain_v4.blend`，[Blender Studio Rain v4](https://studio.blender.org/characters/rain/v4/) 保留原有专用控制路径与署名信息。
2. 目标角色须为以米为单位、Z 轴朝上、正面朝向且处于 T-Pose 或 A-Pose 的人形 GLB。手指与双腿需彼此分离，身体素体须为单个连通网格对象；头部、头发与服装可为独立对象。请内嵌三角形网格与贴图，并提前应用父级对象变换（Apply Transforms）。不支持 Draco 压缩、外部 URI 以及直接父级绑定到骨骼上的刚性饰品。
3. 在 Windows x64 上使用 Blender 与独立 Python。验证环境为 Blender 5.2.1 LTS、Python 3.13.5、NumPy 2.3.5、SciPy 1.17.0。使用现有环境时请先运行下方环境检查；仅在创建全新虚拟环境时执行 `python -m pip install -r requirements.txt`。
4. 首次运行会调用 Visual Studio 的 MSVC x64 C++ 工具与 Windows SDK 在本地编译内置的 [Pinocchio 源码](landmarks/native/NOTICE.md)。可通过 `MOTIONROOM_RIG_NATIVE_CACHE` 指定自定义缓存目录，或通过 `MOTIONROOM_RIG_EMBEDDING_EXE` 指定自行编译的兼容 EXE（及其同目录 DLL）。工具不会自动下载编译器或模型。

## 运行方式

如果在 PowerShell 中 Blender 不在 `PATH` 内，请在命令中追加 `--blender "路径/blender.exe"` 或设置环境变量 `BLENDER`。

```powershell
python rig.py --doctor
python rig.py --target "avatar.glb" --source "source_rig.blend" --out "results/avatar"
```

默认**同时开启辅助骨骼与姿态矫正形态键**。可按需追加下表选项，输出目录必须为新建或空目录。

| 期望输出 | 附加选项 | 目标骨骼 / 矫正键（Rain v4 示例） |
|---|---|---|
| 同时启用 | 省略或 `--helpers --shape-keys` | 90 / 71 |
| 仅形态键 | `--no-helpers` | 68 / 71 |
| 仅辅助骨骼 | `--no-shape-keys` | 90 / 0 |
| 基础蒙皮 | `--no-helpers --no-shape-keys` | 68 / 0 |

关闭辅助骨骼时，每个 `COR-` 辅助骨骼的权重会合并回其跟随的父骨骼。四肢分段骨骼与手指结构与源绑定保持一致。形态键选项仅作用于迁移的姿态矫正键，目标角色原有的面部表情形态键会被保留。当源绑定包含辅助骨骼或矫正键时，`rig.blend` 中会隐藏保留用于实时驱动的源参考骨架；`rig.glb` 仅导出目标角色蒙皮。

- 对比素体蒙皮质量时请加上 `--body-only`，仅输出选中的身体网格。若身体与服装合并在同一个网格内，请先将身体拆分为独立对象。源绑定同样建议使用无宽松外衣的素体（或与目标体型接近的角色），以获得最准确的肩部与关节定位。
- 如需覆盖自动骨骼映射，可通过 `--map map.json` 传入 `{"UpperArm.L": "源骨骼名", ...}`（或反向键值）格式的 JSON 文件。
- 如果自动选错身体对象，可通过 `--body "Body"` 指定导入 Blender 后的身体对象名称（默认选择 Z 轴高度最大的网格）。面向 `-Z` 的 GLB 请加上 `--flip`。
- 可直接在 `rig.blend` 中编辑 `WrapFit` 骨架姿态。默认 0–60 帧为关节检查用生成动作；清除动作并重置所有姿态变换即可恢复绑定姿势（Bind Pose）。
- `rig.glb` 会将骨骼与形态键烘焙到同一段动画剪辑中；新动作的实时驱动器在 Blender 内生效。GLB 中的负值矫正权重通过偏移基础形状重新编码到 0–1 范围，原始值可借助 `glb_weight_ranges` 中的 `[最小值, 缩放倍率]` 还原。请使用支持多组蒙皮权重的查看器。
- `report.json` 记录了默认姿态位移（mm）、膝关节轴线与匹配截面高度（m）、表面距离、骨骼与形态键数量以及导出轨道校验结果。`consensus=false` 表示截面与轮廓存在分歧并保留了轮廓轴线；截面误差并不等同于解剖学真值误差。
- 高级输入 `--motion clip.npz` 需包含 `names`（源绑定对应的 Unicode 骨骼名列表）、`rotation`（`F×N×3×3`，Blender Z-up 世界坐标系下相对源绑定静止姿态的旋转矩阵）、`translation`（`F×3`，目标尺度根节点位移，单位米）与 `fps`（整数）。普通动作 GLB 不属于该格式。

## 使用 Blender 插件微调关节

可直接在当前打开的 Blender 场景中手动拖拽关节并就地重新拟合，无需切换文件。

1. 只需安装一次。在当前目录运行以下命令即可将整个文件夹打包为扩展插件：

   ```powershell
   blender --command extension build --source-dir . --output-dir .
   blender --command extension install-file -r user_default --enable wrapfit_rig-1.0.0.zip
   ```

2. 打开 3D 视图侧边栏（`N`）> `WrapFit` 选项卡 > **设置**，选择**源绑定文件**并点击**检查环境**，验证 Python、NumPy/SciPy 与 C++ 编译工具是否就绪。
3. 在**创建新绑定**中选择场景内网格或指定 GLB 文件，点击**创建绑定**。界面会显示当前阶段与预计剩余时间，完成后结果会以 `"WrapFit <名称>"` 集合形式导入当前场景。
4. 点击**移动关节**可将身体关节显示为带标签的圆点（头、肩、肘、膝等），点击圆点并使用移动控件调整位置；勾选**显示手指关节**即可编辑手指。选中点显示白色，已移动点显示橙色，默认开启 X 轴左右对称。面板会列出已移动关节及位移（mm），点击**重置**可将选中关节恢复到自动拟合位置。
5. 点击**重新拟合**会固定已移动关节与其余关节的位置，重新计算蒙皮权重与矫正系统并替换场景中的绑定。正在使用的动作与引用关系会自动转移到新绑定；手绘权重与手动修改的矫正形态键不会保留。
6. **恢复上一版本**可重新载入上一次重新拟合前的绑定结果。

每次运行结果会按时间戳保存在设置的结果目录（默认在目标文件旁的 `wrapfit_results`）下，并为每个角色保留最近若干次结果（可在设置中修改保留数量）。取消运行会自动清理未完成的目录。对同一源绑定与同一角色再次运行时，会复用 `cache` 目录中的提取数据。仅在创建选项中启用时才导出 GLB。命令行的 `--joints`、`--cache`、`--no-glb` 为插件内部调用参数。

## 处理范围与技术说明

流程会先从目标 GLB 副本中剥离原有蒙皮、骨骼与动画后再导入 Blender，通过几何形态提取包含手指在内的特征点，执行 RBF 初始变形与 WrapFit 表面配准。根据距离、法线偏差及相邻对应点突变屏蔽低置信度顶点，并由周围区域的权重与位移联合插值补全。形态键会保留顶点组遮罩与相对形态键关系，并按局部表面旋转与尺度进行迁移。

对于 A-Pose 目标，工具会在表面配准**之前**将未绑定的上臂与前臂抬向源绑定的 T-Pose 方向，以手臂与躯干为边界条件平滑变形肩部表面，再在该 T-Pose 下完成拟合。随后利用首次拟合得到的肩肘关节作为旋转中心再次抬臂并重新配准，因此 A-Pose 输入会经历两次表面配准。双臂旋转量与旋转中心记录在 `target_rest_pose` 中。最终动画的穿插检查仍需另行执行。

绑定姿势保持在抬臂后的 T-Pose。在辅助骨骼与矫正驱动器全部开启的状态下，将成品绑定的双臂反向放下至输入角度，并逐顶点通过混合蒙皮矩阵反解与输入表面的差异：开启形态键时，该差异会按左右臂分别保存为 `Source_InputPose.L` / `Source_InputPose.R`（Rain 源为 `Rain_InputPose.L` / `Rain_InputPose.R`），并随手臂下放角度自动激活，从而在原 A-Pose 角度下精确还原输入表面；使用 `--no-shape-keys` 时不会将该差异烘焙进基础网格（否则会破坏其他姿态的肩部），A-Pose 仅靠蒙皮自身还原，此时 `input_shape.restored` 为 `false`，`residual_mm` 记录最大表面偏差。

肩部顶面会综合考虑关节周围的旋转，在左右两侧分别混合旋转与平移以最小化原始三角形拉伸与压缩（`target_rest_pose.Left/Right.rotation_blend`）。若颈口敞开，则仅在两侧素体均连续观测到的截面范围内比较曲率（`partial_profile: true`）。

膝部仅当腿部轮廓、独立特征点与迁移截面在局部半径内一致时才调整轴线与截面，任何导致三角形翻转的调整都会被拒绝。辅助骨骼与驱动器会在目标实际绑定姿势下重新标定。对于 Rain v4 源，默认静音的 `Thigh_Fwd` 双侧键会被启用，其余静音键在 GLB 中保持为 0。

肩部通过腋下凹陷截面与上臂半径估算旋转轴，并在多个前后深度截面上参考源绑定的 T-Pose 轮廓修正肩顶弧度，同时保持两端高度与目标臂长不变（详见 `shoulder_position` 与 `target_rest_pose.*.shoulder_profile`）。当源角色的身体与头部为分离网格时，会一并读取颈部过渡表面及受身体骨骼影响的权重。

服装会参考附近身体权重，不包含布料碰撞、布料模拟、头发物理、面部绑定以及手脚接触修正。非人形、缺失素体的服装一体模型、手指粘连的模型可能导致特征点提取失败。校验通过后仍请目视检查动态轮廓效果。

[组件声明与署名](NOTICE.md) · [许可证](LICENSE)

## Star History

<a href="https://www.star-history.com/#criel2019/wrapfit-rig&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=criel2019/wrapfit-rig&type=Date" />
 </picture>
</a>
