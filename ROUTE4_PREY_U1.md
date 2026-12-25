# U1 猎物识别离线复测

在 B 分支执行。ROOT 为包含原始本地 weights、runs、prey_mushroom_B 和 black_sheep_1650_B 的目录。模型与回放不提交。

```powershell
python -m scripts.prey_u1_eval ROOT prey.csv
python -m scripts.prey_u1_fcos ROOT minecraft-fcos.pt fcos.csv
python -m scripts.prey_u1_summary ROOT summary.csv prey.csv fcos.csv
python -m unittest discover -s tests -p test_prey_u1_eval.py
```

## 口径

- 图像转 RGB，双线性缩放至 512 方图。YOLO 使用 DayVision 解码，NMS IoU 0.70。FCOS 内部缩放 640，分类别 NMS IoU 0.50。均以 0.30 为初次发现阈值。CPU 四线程，预热 YOLO 8 次、FCOS 4 次，计时从内存 RGB 到解码框，排除读图、尺寸准备与追猎逻辑。各阶段复用同一推理耗时。
- raw 表示解码后全部候选。FCOS 的 prey 阶段保留 chicken、cow、pig、sheep。eligible 逐框应用 U1 初次追猎尺寸与置信度条件，未模拟单目标选择和跨帧锁定。FCOSPrey.candidates 返回五元组列表，labeled 额外保留类别名。离线适配器只在测试脚本中使用。
- 置信度降序，IoU ≥ 0.50 一对一匹配，按猎物定位计分，不要求物种预测正确。FCOS raw 中不可猎实体也参加定位匹配，仅作过滤前诊断。尺寸按 512 坐标框面积平方根分为小于 32、32 至不足 96、至少 96。未计算完整 PR 曲线或 mAP。单类 YOLO 不输出物种。
- val 来自本地 taxonomy_experiment/data_taxonomy 的 160 张历史验证图，已参与选型。frozen 使用 frozen_holdout 的 58 张历史留出图及修订标注，只有 7 个羊框。沿用 U1 设置，未复用旧实验的 0.16 和毛色过滤，未用留出数据调参。两组均不能代替新地图独立测试。蘑菇 16 帧、石墙 1 帧和黑羊 17 帧只用于回归。
- 黑羊原始标注存在错位。例如第 8 刻近景黑羊在中心，原标签横坐标为 0.9375。逐张目视重标可见区域，像素角点保存在 scripts/sheep1650_visible.csv，未覆盖原标签。此组只统计近景黑羊，排除山坡动物的误报计数，末尾遮挡帧边界有不确定性。这是已看过预测的单轨迹复查，不能据此推断泛化能力。

## 权重与来源

本地历史实验导出，训练规模和完整来源未复核。以下为 SHA-256。

- prey e197a99b2008c864ea7681418e46d0b27094db0f0e27074915ec925500ce6ae3
- prey_mushroom c706ca9d36215a9878f1f0813e9147ab556ff928461dc485401606ec7b28a98a
- boost_long 441420749d45faf42e8dd11c2bf1354d359c1bfc8dbd4640661360a1639919e1
- [Minecraft FCOS](https://huggingface.co/twoturtles/minecraft-fcos) 模型卡标注 MIT，使用 minecraft-fcos.pt，类别顺序读自检查点。仅离线评测，参考[官方实现](https://github.com/twoturtles/minecraft-fcos)。992ed158715c14a05b7fcdce6a6cb76381f20912b6edcf99986d1002bff28963
