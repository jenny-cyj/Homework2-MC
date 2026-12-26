# U1 远景猪检测与分地图复测

## 接入

B 分支默认保持旧行为。把 pig_palette.npy、prey_verify.npz 放到本地工作目录，沿用 weights 下的 prey.torchscript、trunk.torchscript。新增路径需要 OpenCV 和 NumPy。

```python
from mc_rl.unified import build_unified
agent = build_unified("weights", prey_verifier="prey_verify.npz",
                      prey_recall=True, prey_surface=True,
                      pig_palette="pig_palette.npy")
```

此次未重训 YOLO。新增模块从本地训练集 8 个种子的 82 个猪框中央提取归一化颜色比例。每个颜色格至少在三张地图各出现三次。按局部颜色支持扩展阴影像素，检查连通区域、大小、密度和明暗变化，滤掉单色块。只追加与原检测不重复的小框。0.30 是 U1 策略分，不是模型概率。小框只在显式启用此路径时放行，原 YOLO 框仍按原尺寸筛选。保留两帧确认，追踪请求同样补框。输入只有游戏 512 RGB，不依赖任务种子或特权观测。

## 结果与局限

逐个排除一张训练地图，用其余七张拟合颜色表。仅统计标注最长边不超过 60 像素的框，以 IoU ≥ 0.50 一对一匹配。新模块单独命中 30/33，八个种子命中数依次为 1547 0/1、1566 2/2、1654 2/2、1914 2/3、6108 8/8、6111 8/8、6232 4/5、6234 4/4。这个检查只覆盖小猪正例，原 YOLO 未参与这项验证。

以下对照以 330af4c 石墙过滤版为基线。对三条回放每 8 帧取一帧，包含没有猪的画面。从原始回放目视标出可见区域，像素角点见 scripts/pig_maps.csv。按框计数，同一只猪会在不同帧重复出现。

|种子|帧数|原命中|新增模块开启后|新增未匹配框|
|---|---:|---:|---:|---:|
|6238 雪地|9|0/5|4/5|0|
|6245 林缘|4|0/2|2/2|0|
|6246 林间猪群|7|0/10|6/10|1|
|合计|20|0/17|12/17|1|

三张地图均未用于拟合颜色表，但由既有回归或颜色初筛选出。6245 用于调整阴影扩展和尺寸，6246 用于原始问题诊断，故此表属于开发验证。雪地和林缘的另 8 帧为颜色筛选样例，不混入上表。6246 原来的 2 帧回归从 1/8 提高到 7/8。极小、截断以及互相重叠的目标仍会漏检或粘连。对录制画面按原 ticks 输入 U1，模拟平地和已备好工具，三条片段均能进入 hunt。未实测捕获或生存收益。

另从排除上述 11 张地图及正式评测种子后的本地回放，按种子取文件名字典序第一段，每八帧抽一帧。52 种子共 339 帧，新模块触发两个框。1356 可见山坡上的猪，6217 为树下极小粉色区域，未通过连续确认。未完整标注所有负例和漏检，不能据此估算准确率。该扫描只运行颜色补框模块。

历史开发集命中维持 40/50，未匹配框从 13 增至 15，新增为 21.png 与 39.png，需注意受伤闪红与倒地动物。历史留出集仍为 1/7，蘑菇、石墙、黑羊结果未变。282 帧同帧缓存对照中，候选处理耗时差值中位数约 2.1 ms，P95 约 6.3 ms，未包含 YOLO。光影包、压缩图像或颜色变化可能影响结果。建议先进行新地图实机对照。

## 复现

ROOT 是本地 Homework2-MC 数据目录，含 runs/teacher_v2/ready、runs/route4/p0、weights 和上一轮回归图。增量包不含原回放和 YOLO 权重。pig_maps.csv 为逐帧评测，pig_maps_labels.csv 为新增人工框，pig_scan.csv 为额外地图扫描。

```powershell
python -m scripts.train_pig_palette ROOT pig_palette.npy
python -m scripts.eval_pig_maps ROOT prey_verify.npz pig_palette.npy pig_maps.csv
python -m scripts.scan_pig_maps ROOT pig_palette.npy pig_scan.csv
python -m unittest discover -s tests -p "test_prey*.py"
python -m unittest discover -s tests -p "test_unified.py"
```

SHA-256

- pig_palette.npy CD786A73688871A278B632D4C59E34994DFC1ED7ACEC91CFE68CEAAC0B2B2E53
- prey_verify.npz BDFD94288A8EBBCB549838C183DC098FDCE69E1CEBCC554F9E7AFB96EA5411F7
