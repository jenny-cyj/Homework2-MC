# 远景猪跨地图连续回放复查

本次保留 f5570f7 的颜色表与 YOLO 权重。启用方法同 ROUTE4_PIG_MAPS.md，默认关闭。增量包包含两个小参数文件，原始回放与 prey、trunk 两个 TorchScript 仍需使用本地版本。

```python
from mc_rl.unified import build_unified
agent = build_unified("weights", prey_verifier="prey_verify.npz",
                      prey_recall=True, prey_surface=True,
                      pig_palette="pig_palette.npy")
```

## 修正与代价

- 检查连通区域的绿红通道比值，标准差小于 0.018 时拒绝候选。阴影下的泥土虽有亮暗变化，颜色比例却很稳定。
- 当超过 90% 的支持像素绿色与蓝色相等，且超过 10% 的红色值高于 220 时，发现阶段不把闪红区域当作新的猪。已锁定时的 0.16 请求不应用此限制，仍需通过追踪器的位置、颜色和尺度检查。
- 将新增猪框允许的最短边和最长边下限由 9、11 像素改为 8、10 像素。原始 YOLO 仍在合并前执行旧尺寸过滤。

## 成对验证

全量扫描只运行猪候选模块。按上轮规则排除 8 个颜色表训练种子、3 个开发种子和正式评测种子，扫描本机 teacher_v2/ready 中剩余 52 个种子的每一帧，共 33226 帧，包含之前稀疏采样的 339 帧。相同回放上旧版产生 200 个候选，新版 198 个。这些是框数，不能视作误报数。6104 暗处泥土的重复候选由 38 降至 0。1356 从 119 增至 167，未逐框确认全部新增框。

从 1356、6121、6141、6222 的命中片段目视补标 11 帧 22 个可见目标，IoU 至少 0.50 一对一匹配，旧版命中 11 个，新版 13 个。远处猪群可能重叠，像素边界有不确定性。筛选条件与参数调整使用过这些回放，不能将其当作独立泛化评测。pig_distant_review.csv 为像素角点。

|对照|f5570f7|本轮|
|---|---:|---:|
|三张开发地图固定间隔 20 帧|12/17|12/17|
|6246 两帧回归|7/8|7/8|
|历史开发集命中|40/50|40/50|
|猪模块在历史开发集新增未匹配框|2|0|
|历史留出集|1/7|1/7|
|8 个训练种子逐地图留出，发现|30/33|27/33|
|8 个训练种子逐地图留出，跟踪阈值|30/33|30/33|

逐地图留出仅评估最长边不超过 60 像素的猪标注框。发现阶段损失的三个框来自 1654 和 6111，有明显受击闪红。跟踪阈值结果是逐帧候选命中，不代表连续锁定成功率。未在新地图验证生存收益。

另用真实权重和连续 RGB 回放做接入检查。给定木制工具、模拟安全地形，时间从片段起点归零，保留帧间 tick 差。6141 的 eat 0000 第 0 至 2 帧、6121 的 eat 0002 第 53 至 55 帧、1356 的 wood 0000 第 9 至 11 帧、6246 的 tools 0000 第 6 至 8 帧均进入追猎。6104 的 survive_day 0029 两帧保持探索。控制动作不会反过来改变录制画面，不能据此判断能否捕获或是否始终为同一个体。

## 复现

ROOT 指本地 Homework2-MC 数据目录。pig_sequences.csv 是修改前保存的基线，pig_sequences_v2.csv 是新版，分别对应本地原始回放文件名、帧号和时间。旧版也可在 f5570f7 上使用本轮的 audit_pig_sequences.py 重新生成。对照脚本拒绝重复或不一致的帧集合。

```powershell
python -m scripts.audit_pig_sequences ROOT pig_palette.npy pig_sequences_v2.csv
python -m scripts.report_pig_sequences pig_sequences.csv pig_sequences_v2.csv pig_by_seed.csv
python -m scripts.eval_pig_maps ROOT prey_verify.npz pig_palette.npy pig_maps_v2.csv
python -m scripts.train_pig_palette ROOT check_palette.npy
python -m unittest discover -s tests -p "test_prey*.py"
python -m unittest discover -s tests -p "test_unified.py"
```
