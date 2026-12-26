# U1 石墙过滤与扩展地图复核

## 建议使用方式

沿用上一轮现役 YOLO 和复核器，在 B 分支按需开启石墙过滤。默认行为不变。未修改权重、调度或安全接管。

```python
from mc_rl.unified import build_unified
agent = build_unified("weights", prey_verifier="prey_verify.npz",
                      prey_recall=True, prey_surface=True)
```

保持原有 weights/trunk.torchscript 和 weights/prey.torchscript。复核器 SHA-256 为 BDFD94288A8EBBCB549838C183DC098FDCE69E1CEBCC554F9E7AFB96EA5411F7。

在发现和追踪时，检查框内及紧贴下缘的半框高区域。RGB 通道极差不超过 3，且红通道在 48 与 165 之间的像素视为中灰。两处覆盖率分别达到 60% 和 75% 才过滤。宽高不足 16 像素或下方空间不足时放行。灰羊站在灰石上仍有被误拦风险。此规则仅针对原始游戏 RGB，压缩或资源包更换可能影响颜色。

## 同帧比较

共 425 帧。每帧共享现役 YOLO 的同一份原始预测，CPU 四线程，预热后计时，包含解码与候选处理，不含读图与控制器。IoU 至少 0.50，一对一匹配。recall 为上一轮，stone 为新增过滤，backup 仅在 stone 返回空时再跑 boost_domain2。三者都用 512 RGB。

|指标|recall|stone|backup|
|---|---:|---:|---:|
|历史开发集命中 / 50|40|40|43|
|历史开发集误报框|14|13|14|
|开发集首选目标命中帧|37|37|39|
|开发集 P50 / P95 毫秒|64.2 / 78.2|64.2 / 78.4|121.7 / 150.4|
|历史留出命中 / 7|1|1|1|
|历史留出误报框|4|4|4|
|已知石墙误报框|1|0|0|
|蘑菇误报框|0|0|0|
|黑羊命中帧 / 17|12|12|12|
|训练内猪命中 / 87|82|82|82|

石墙规则参考了 wall.png 和开发帧 200088.png。这两张只用于回归。真实 U1 构造器复跑两张均无候选，24.png 保留一只羊。备用模型增加耗时，历史留出没有改善，保留为离线对照。另试过空帧改用现役权重的 768 导出版本，使用 0.15 检测和 0.35 复核时开发集命中 42/50、误报 29 框，未采用。

## 标注核查

额外读取 domain_expansion 与 domain_expansion2 的 90 帧 ok 记录。原始框有错位和漏标。例如 wood_6241_0001_000 是白桦林，原记录标了五只羊。wood_6208_0000_036 可见羊，原记录为空。surface.csv 保留按旧标签计算的原始值，这两组不能直接当作质量指标。

scripts/prey_review_512.csv 针对两组中原先有框或本轮有候选的 24 帧，目视重标可辨认的可见区域，坐标为 512 像素角点。未覆盖原标注。review.csv 单独给出复核后结果。三方案均命中鸡 4/4、羊 6/10、猪 1/8，未匹配的预测框 10 个。猪集中在种子 6246 的两帧，包含截断与极小目标。复核集有选择偏差，远处物种与边界存在不确定性，仍需第二人复审。备用模型曾使用扩展地图训练，这些结果不算独立测试。未重新训练或进行游戏实机测试。

## 复现

ROOT 指向本地 Homework2-MC 数据仓库。需要既有 runs/route4/p0/domain_expansion2/boost_domain2.torchscript，SHA-256 为 0F718FEA89994608ACC9C4DB84867D9CBB2F89A61AC06AF737E3965A36B48E7C。原始图像和 YOLO 权重不在增量包内。

```powershell
python -m scripts.eval_prey_surface ROOT prey_verify.npz surface.csv
python -m scripts.report_prey_review surface.csv review.csv
python -m unittest discover -s tests -p "test_prey*.py"
python -m unittest discover -s tests -p "test_unified.py"
```
