# B 组煤矿视觉交接

基于 route4/unified 的 67c870c。仅使用未压缩 512×512 RGB uint8，OpenCV 与 NumPy 规则，无煤矿权重。本版未改默认控制器。YOLO 训练与独立验收尚未完成。

## A 组接入

~~~python
from mc_rl.coal_scan import observe_with_far
source, payload = observe_with_far(pov)
~~~

source 为 raw 时，payload 是原检测列表，形如 [('coal_ore', (x1,y1,x2,y2), score)]。edge、small、partial 返回含 box 的观察提示，natural 和 far 返回含 point 的观察提示，none 返回 None。每帧只保留首个非空结果，坐标单位为原图像素。提示用于转头复查，不能直接当作确认矿石或攻击指令。调度、移动及安全检查由 A 组负责。规则分数不是概率，原检测内部阈值 0.80。

只接常规检测时可使用 build_unified(minerals=detect_filtered)，从 mc_rl.coal_vision 导入 detect_filtered。不要把返回二元组的 observe_with_far 传给 minerals。mc_rl.coal_scan.observe 省略最后的 far 复查，复用同一帧的纹理计算，无跨帧缓存。

## 实测结果与局限

| 测试 | 命中变化 | 范围 |
|---|---:|---|
| 历史自然矿脉开发回归 | 7/13 → 12/13 | 人工标注，仅 3 个旧种子 |
| 6228 固定位置留出视角 | 3/22 → 13/22 | 同一矿脉不同角度 |
| 约 8.5 格采石坑 | 14/88 → 33/88 | 增加 natural，至少一次命中仍是 6/8 个区域 |
| 约 12.5 格新采石坑 | 26/68 → 34/68 | 在 natural 基础上增加 far，至少一次命中仍是 8/8 个区域 |

受控采石坑由 WSL MineRL 在新种子上开挖，未放置煤矿。原始帧和姿态日志留在本机。姿态只用于评测投影。参考标注为俯仰 −35 度下的 [偏航角, 左, 上, 右, 下]。只统计标注中心入镜的帧，首个返回框中心或提示点落入对应区域即命中。多帧相关，数字不能代表独立新矿脉发现率或实际获煤率。6829134 的 36 帧过暗，没有可靠标签，未计入正负样本。

远距分支单独回放 887 张历史负帧无触发，部分样本参与过调参。原主检测器在 400 张挖掘负帧中仍有 39 次误报。水幕、低照度、材质变化与挖掘裂纹需继续测试。远距留出组 108 帧，Windows CPU、OpenCV 单线程、已解码 RGB、预热 4 轮，完整组合 P50/P95 约 53.8/68.7 ms，不含游戏和读盘，无 GPU 推理。仅使用课程环境及项目数据，未引入外部权重。

[常规检测历史](ROUTE4_B_COAL.md) · [裂纹过滤与背包实验](ROUTE4_B_COAL_PAIR.md) · [近组逐帧结果](annotations/coal_eval/quarry/views.csv) · [远组逐帧结果](annotations/coal_eval/far_rock/holdout.csv)

## 复现

在项目根目录运行单测。采集需课程 Linux mc 环境、Java 8 和显示服务。选择全新的输出目录。复采后先核对静止机位、画面和标注是否仍匹配，水流或渲染变化可能导致偏移。以下命令适用于 Linux。

~~~bash
python -m unittest discover -s tests -p 'test_coal*.py'
python scripts/coal_quarry.py runs/quarry_replay
cp annotations/coal_eval/quarry/labels.json runs/quarry_replay/
python scripts/coal_quarry_eval.py runs/quarry_replay
python scripts/coal_far_capture.py runs/far_replay
python scripts/coal_far_capture.py runs/far_replay --extra
cp annotations/coal_eval/far_rock/labels.json runs/far_replay/
python scripts/coal_far_eval.py runs/far_replay runs/far_replay/holdout.csv
~~~

其他历史回归脚本依赖本地示范分片或此前采集目录，仓库不附原始录像。优先使用上述独立采集与评测命令。
