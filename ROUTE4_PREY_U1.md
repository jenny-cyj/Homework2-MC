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

## 本次结果

历史验证集 160 帧共 50 个目标，无猪。下表为 eligible 候选定位，时间单位毫秒。

|模型|精确率|召回率|误报框|鸡|牛|羊|P50 / P95|
|---|---:|---:|---:|---:|---:|---:|---:|
|prey|71.2%|74%|15|4/8|19/22|14/20|34.9 / 41.6|
|prey_mushroom|62.9%|78%|23|4/8|20/22|15/20|29.8 / 37.8|
|boost_long|59.7%|80%|27|5/8|19/22|16/20|30.8 / 41.1|
|FCOS|21.1%|82%|153|5/8|19/22|17/20|668.3 / 782.3|

按表中顺序，历史留出集均只命中 1/7，误报框分别为 6、3、5、31。黑羊片段命中 12、15、0、12 帧。蘑菇误报 16、1、0、19 框。石墙误报 1、1、1、0 框。FCOS 在验证集过滤前有 230 个未匹配框，包含非猎物类别。三版 YOLO 的尺寸筛选均未改变本批结果。

保留现役版本。蘑菇版值得在新地图对照，但验证集增加 8 个误报框。FCOS 全帧运行代价较高。下一轮需要新种子上的猪、小鸡、遮挡群体及困难背景，分别完整标框。现有数据不足以判定分物种泛化表现。未进行新训练或实机生存评测。
