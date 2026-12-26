# U1 动物候选复核实验

在 route4/vision-u1 使用 build_unified(weights, prey_verifier="prey_verify.npz")。默认关闭。沿用狼毛过滤，仅在请求阈值至少 0.30 时增加复核。低阈值追踪不变。仅验证了现役 prey.torchscript 的 0.30 初次检测口径。未更换 YOLO。

## 结果

按上轮同帧缓存和 IoU 0.5 一对一匹配，补入 U1 狼毛过滤作为基线。表内为基线到复核后的变化。

|样本|命中目标|误报框|
|---|---|---|
|历史验证 160 帧|37/50 → 37/50|15 → 15|
|历史留出 58 帧|1/7 → 1/7|6 → 4|
|蘑菇 16 帧|无目标|16 → 0|
|石墙 1 帧|无目标|1 → 1|
|近景黑羊 17 帧|12/17 → 12/17|仅标目标|
|训练内猪 83 帧|81/87 → 81/87|仅标目标|

蘑菇另用实际 U1 构造器复跑，剩余候选为零。CPU 有候选帧的额外打分 P50、P95 为 2.61、5.14 毫秒。没有评估实机追猎、全新地图或低阈值增益。猪结果仅供训练内排错。训练集 PNG 与四组本地评测目录未发现相同文件哈希，未确认所有地图隔离。历史留出集已经多次复查，不能当作全新测试。

## 训练与复现

使用本地 data_taxonomy 的 900 张训练图，保留四种猎物标注框及 YOLO 0.10 候选中 IoU 至少 0.50 的正例，IoU 低于 0.10 的候选作负例。共 612 正、126 负。漏标可能导致负例污染。96 棵 ExtraTrees，基于位置、大小、颜色与纹理，阈值 0.35。权重采用 NumPy 数组，训练时逐候选校验导出分数。SHA-256 为 BDFD94288A8EBBCB549838C183DC098FDCE69E1CEBCC554F9E7AFB96EA5411F7。

ROOT 和 prey.csv 见 ROUTE4_PREY_U1.md。训练额外需要 scikit-learn。

```powershell
python -m scripts.prey_cache ROOT train.jsonl
python -m scripts.train_prey_verify ROOT train.jsonl prey_verify.npz
python -m scripts.eval_prey_verify ROOT train.jsonl prey.csv prey_verify.npz verify.csv
python -m unittest discover -s tests -p "test_prey*.py"
python -m unittest discover -s tests -p "test_unified.py"
```
