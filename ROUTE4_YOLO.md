# 路线四｜树干定位离线对照

**下表记录最初的离线对照。** 现有 CNN 权重和控制器已保留，后续 YOLO 实机对比见 [采木实验](ROUTE4_WOOD.md)。可打开 [本地逐帧对照](http://127.0.0.1:8773/) 切换数据集、置信度和严格判定。

## 同一画面选择一个位置

模型各选一个目标。中心落在任一人工框内或距离框边不超过画面边长的 1/36 算命中。框外输出算选错，不输出算漏检。无标注帧的输出记作误报。严格模式去掉容差。框覆盖明显的树干、原木切面，有些仅覆盖局部，可能漏掉远处小树。

| 数据 | 模型 | 命中 | 选错 | 漏检 | 无标注误报 |
|---|---|---:|---:|---:|---:|
| 示范验证图 | CNN 原阈值 | 29/37 | 1 | 7 | 9/23 |
| 示范验证图 | YOLO 0.25 | 26/37 | 0 | 11 | 8/23 |
| 示范验证图 | YOLO 0.10 | 29/37 | 0 | 8 | 9/23 |
| 采木回放 | CNN 原阈值 | 26/42 | 11 | 5 | 15/18 |
| 采木回放 | YOLO 0.25 | 26/42 | 1 | 15 | 1/18 |
| 采木回放 | YOLO 0.10 | 29/42 | 3 | 10 | 3/18 |

- 默认 YOLO 门槛为 0.25。0.10 来自事后查看多档结果，只作为后续候选。严格模式下，默认两版在回放上的命中数不变，示范验证图 CNN 降至 28/37，YOLO 仍为 26/37。
- 7507 的 10 帧中，5 张没有明显树干标注，CNN 在其中 5 张误报，YOLO 0.25 为 0 张。另 5 张有标注的画面，CNN 命中 2 张，YOLO 命中 1 张。减少空砍与找到足够的树要分别检查。
- 同一台机器 CPU 单线程、单帧预热后计时，各测 360 次，含缩放、推理和选择目标，不含读盘。中位耗时 CNN 7.3 ms，YOLO 81.1 ms。CNN 内部缩至 256，YOLO 保留 512。速度包含实现与输入尺寸的影响。
- 回放取自 CNN 驱动的 control_v3 在 7502～7507 上各一局，每图去除相似帧后均匀取 10 张。人工标注在查看模型输出前完成。同局帧有关联，且相机视角来自原策略。这些数字不能直接换算成采木成功率。
- 实机对照组固定同一控制器与动作节奏，仅替换 `detect(pov)`，记录原木数、第三根用时、挥砍宏动作次数和实际出生点。逐帧耗时来自上面的离线测试。

## 数据和训练记录

从 [现有 CNN 数据](runs/route4/README.md) 的索引取回 512×512 原帧，缩到 256 后逐像素核对。训练 45 张地图共 240 帧，185 帧有标注，共 254 个框。验证 10 张地图共 60 帧，37 帧有标注，共 48 个框，两组地图互斥。原始 144×144 标注按包含右下端点的规则换算。两模型共用这批任务标注，预训练、训练过程、输入尺度和选框方法均有差异，无法单独归因于网络结构。

采用 [Ultralytics 发布的 yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) 微调单类树干。AdamW，初始学习率 0.002，批量 16，100 轮，种子 811。第 33 轮进程中断后从第 32 轮检查点续训，使用第 100 轮 last.pt。训练框架末轮框检测 mAP50 为 0.564，mAP50–95 为 0.198。框重叠与准星定位是不同指标。从零训练的试验停在第 11 轮，未参与对比。本次未新增在线策略训练。若用于提交，请注明外部权重、实际数据量与依赖，先核实课程要求及助教运行环境。

## 本地复现

在仓库根目录使用已配置好的 Python 3.8 和 PyTorch 2.4.1+cu121。新机器按需建立独立环境，当前工作区已经建好。数据需本地示范分片、CNN 权重及相同的采木 NPZ 回放，HTML 无法替代原始帧。采样索引和 SHA-256 见 [帧清单](annotations/wood_eval_frames.csv)，[回放框](annotations/wood_eval_boxes216.txt) 坐标基于 216×216 缩略图。

```bash
d=runs/route4/yolo_trial
python -m venv --system-site-packages "$d/env"
"$d/env/bin/python" -m pip install ultralytics==8.3.40 ultralytics-thop==2.0.12 torchvision==0.19.1 pandas==2.0.3 seaborn==0.13.2 PyYAML py-cpuinfo numpy==1.24.4
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt -o "$d/yolov8n.pt"
OMP_NUM_THREADS=2 "$d/env/bin/python" scripts/train_trunk_yolo.py --pretrained
"$d/env/bin/python" scripts/sample_wood_frames.py
```

已有本地实验的情况下只需下面几行。手动关闭服务后仍可直接在浏览器中打开 compare/index.html。

```bash
d=runs/route4/yolo_trial
OMP_NUM_THREADS=1 "$d/env/bin/python" scripts/compare_trunks.py
python -m http.server 8773 --bind 127.0.0.1 --directory "$d/compare"
```

[预训练微调权重](runs/route4/yolo_trial/finetune/weights/last.pt) · [指标与模型校验值](runs/route4/yolo_trial/compare/metrics.json) · [逐帧预测](runs/route4/yolo_trial/compare/predictions.json) · [可选检测接口](mc_rl/yolo_trunk.py)
