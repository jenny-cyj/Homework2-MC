# 路线四｜B 和 C 的视觉任务交接

本轮从 [U1 统一控制器](ROUTE4_UNIFIED.md) 出发。B 负责目标检测，C 负责危险地形感知，A 负责调度、移动、紧急接管和最终整合。下面两节可以分别直接交给各自的开发助手。旧交接文档里的分工用于复现历史版本。

## 先取代码

在自己的克隆中确认团队仓库为 [jenny-cyj/Homework2-MC](https://github.com/jenny-cyj/Homework2-MC)。以下假设该远程名为 `origin`，组长本机对应 `new`。建议在单独工作目录接入，已有训练和未提交修改可以继续保留。

```bash
git fetch origin route4/unified
# B 只执行这一行
git worktree add --no-track -b route4/vision-u1 ../mc-vision-u1 origin/route4/unified
# C 只执行这一行
git worktree add --no-track -b route4/terrain-u1 ../mc-terrain-u1 origin/route4/unified
```

进入各自新目录，记录 `git rev-parse HEAD`。B 已在原分支训练的煤矿模型可以继续训练，只需把推理适配和评测代码带到新分支。完成后从自己的工作目录运行 `git push -u origin HEAD`，将提交号和权重校验值发给 A。不要改 `survive_day/`、`submission.py` 或正在运行的对照实验快照。

## B｜目标检测

请在 U1 基础上完成以下工作，先交付煤矿接口，后两项可分批提交。保留当前权重用于对照。

1. **P0 煤矿**。完成已有 YOLO 训练和独立测试。重点区分煤矿石、普通石头、砂砾、阴影。接入 [矿石接口](mc_rl/mining.py) 和 [U1 选矿逻辑](mc_rl/unified_skills.py)。`detect(pov)` 接收 512×512 RGB 原图，返回 `[('coal_ore', (x1,y1,x2,y2), score), ...]`，使用原图像素坐标，无目标返回空列表。普通石头可选 `stone`。A 通过 `build_unified(minerals=detect)` 接入。报告推荐阈值，现有 0.45 只用于规则分数。
2. **P1 猎物**。在同一独立测试集对比现有两版 YOLO 和 [Minecraft FCOS 权重](https://huggingface.co/twoturtles/minecraft-fcos)。[代码](https://github.com/twoturtles/minecraft-fcos)及[配套数据](https://huggingface.co/datasets/twoturtles/minecraft-mobs)可参考。检查牛、羊、鸡、猪、黑羊、小目标、遮挡、动物群，以及蘑菇和石墙误报。可保留敌对生物类别，但传给追猎模块前只保留可猎动物。分别报告原模型与过滤后的结果。
3. **P2 树干**。先测近景树干、树冠遮挡、金合欢木侧面与横截面、白桦木和橡木，确认失败来自漏检还是瞄准。可参考[公开树木数据](https://universe.roboflow.com/acheron/minecraft-tree-detection-qrp0d-lhimu)，合并前检查框标的是整棵树还是可砍原木。

猎物和树干沿用 [DayVision](mc_rl/day_vision.py) 的 `candidates(pov, threshold)`，输出归一化的 `[中心x, 中心y, 宽, 高, 置信度]` 列表。类别信息另行保留。不要把矿石的像素角点格式直接传给猎物和树干模块。

**交付给 A**　推理适配器、测试命令、类别映射、阈值、权重文件与 SHA-256、失败样例。给出独立测试的每类样本量、Precision、Recall、mAP50、不同尺寸召回率和单帧耗时。若输出 TorchScript，注明输入尺寸、预处理、是否内置 NMS。无需修改追踪和调度。

## C｜危险地形感知

请先用现有图像和规则建立可复现的误报、漏报基线，再决定是否训练分割。保留 B 之前的深度模型及旧规则对照。

1. **P0 诊断**。阅读 [GroundView](mc_rl/day_safety.py)、[Terrain 与 observe](mc_rl/terrain_observation.py)、[风险分级](mc_rl/graded_agent.py)和 [U1 安全入口](mc_rl/unified.py)。先确认哪条证据触发了风险，再检查控制器是否真的拦截了前进。区分水面和天空、岩浆和橙色木头、燃烧实体和岩浆、普通下坡和悬崖、洞口和阴影。燃烧实体可能有威胁，单独标注。检查水岸连续进入脱险是否由同一处障碍反复触发。
2. **P1 改善识别**。先试颜色、纹理、形状和短时连续帧复核。必须配真实岩浆和危险水岸正样本，检查修正误报后是否新增漏报。规则仍不可靠时再试 SegFormer-B0 或 BiSeNetV2。可参考 [Malmo 分割代码](https://github.com/azuzow/MinecraftSemanticSegmentation)、[报告](https://azuzow.github.io/MinecraftSemanticSegmentation/final.html)、[Minecraft Raytrace](https://huggingface.co/datasets/shinohararin/minecraft-raytrace) 和 [CraftSight](https://huggingface.co/datasets/Krows7/CraftSight-Minecraft)。后者主要提供图像级标签，不能直接当像素掩码。
3. **P2 深度复核**。参考[之前的对照](ROUTE4_DEPTH_ON_DEMAND.md)，用相同片段比较纯规则、规则加分割、按需深度复核。重点看危险落差提前量、正常台阶误拦和额外推理耗时。

**接口与交付**　保持 `observe(pov, s, pose, previous, water_state, distance, *, rgb=False) -> Terrain` 兼容。每个决策只更新一次浸水状态。感知输出地形证据，动作和抢占由 A 集成。新增字段给默认值。交付测试清单、标注说明、推理代码、误报漏报样例、各类样本量和混淆矩阵、每次危险事件的检出率及延迟。若有分割模型，附各类 IoU、权重和 SHA-256。

## 已确认的复查图

| 样本 | 已知情况 | 交给谁 |
|---|---|---|
| [石墙原图](figures/u1/wall.png) | 固定场景 chain 第 672 刻，图中没有动物，左上石墙触发猎物检测 | B |
| [金合欢木](figures/u1/acacia.jpg) | 自然图 327411，实验 B 组第 648 刻，橙色切面触发岩浆避险 | B、C |
| [燃烧的僵尸](figures/u1/zombie.jpg) | 同地图实验 C 组第 952 刻，火焰触发岩浆避险 | C |

实验 A/B/C 指三个控制版本，与组员姓名无关。这三张图都已用于诊断，只作回归样例。自然图为压缩回放帧，颜色与原始 RGB 可能略有差异。

## 共同验收

- 按地图种子或完整轨迹划分训练、验证和测试，避免相邻帧泄漏。327411 至 327415 已用于开发对照，不能再算未见过的新图。正式评测种子见 [constants.py](survive_day/constants.py)，不要用于调参。
- 固定测试帧、设备、分辨率和评测口径。记录预热后单帧端到端 P50、P95 耗时和显存峰值。报告数据来源、许可、训练规模及局限。遵守 [README 第七节](README.md#七禁止事项)，评测只读标准观测，特权观测只允许训练老师。外部数据和标签先确认许可及作业适用性。
- 联调前运行 `python -m unittest discover -s tests -p 'test_unified*.py'` 和各自新增测试。A 负责固定控制器后替换感知模块，比较拿到木头、肉、煤、照明、封顶和存活结果。
- 仓库提供代码、文档及上表三张复查图。模型、原始示范、整批截图与回放单独传。复现完整 U1 时需要 `weights/trunk.torchscript` 和 `weights/prey.torchscript`。C 做深度复核时另取 B 的深度模型。缺少权重不影响先做接口和规则测试。
