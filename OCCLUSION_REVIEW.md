# B 组遮挡复核接口

这个分支提供可选的观察结果。控制器、原始 detect_filtered 和两个模型均保持原样。输入使用 MineRL 原始 512×512 uint8 RGB。只在当前一局内保留参考帧。

## 橡木

`oak_proposals(rgb)` 返回像素坐标 xyxy 列表，按连通区域大小排列。颜色和条纹只能提示橡木，不能给出可达性、距离或已确认身份。调用方保留原 YOLO 候选，不将补框当作模型置信度。已有目标可以在固定站位用 visual_recheck.describe 和 reassociate 关联。不宜默认取面积最大的框，坡顶样本有其他树干。

## 煤矿

`review_coal(rgb, tick, yaw, pitch, *, anchor=None, stationary=False, attacking=False, before=None)` 返回 CoalReview。参考实现见 scripts/occlusion_audit.py。

- raw 保留原始过滤框。仅在非攻击时返回可用于下一帧的 anchor。新框本身不保证与之前是同一目标。
- zoom 需同位置、距上次 raw 不超过 32 刻、natural 点与参考方向相差不超过 7°。局部放大 2 倍后重新检测，要求包含提示点，且角度与颜色复核通过。该框单列，不刷新锚点。其分值为放大图规则分，不能与概率比较。
- attack_change 表示持续攻击期间，瞄准点附近原本没有明显煤纹的区域出现较多新暗纹。此时留空供复查，包括可能新露出的矿。before 只能是同位置、同朝向开始攻击前的原帧。停止攻击或视角变化后立即清除。若缺参考帧，保留原始行为。
- 其余 source 没有确认框。丢失时不输出旧位置。跨局、平移或攻击时清除锚点。该接口不做移动、搜索、攻击和记忆决策。

## 离线复核

每段目录有 trace.json 和按游戏刻编号的 PNG。rows 需要 t、x、y、z、yaw、pitch 及当前观察后执行的 keys。全段持续攻击的测试夹具另设 dig=true。未保存图片的动作也应写入轨迹，以便检查位置和动作边界。

~~~sh
python -m scripts.occlusion_audit results.jsonl path/to/clip1 path/to/clip2 --weights path/to/trunk.torchscript
python -m unittest discover -s tests -p 'test_occlusion_review.py'
~~~

输出路径必须未占用。省略权重时跳过 YOLO。输出 bark 使用像素 xyxy，trunk 为像素 xyxy 加分数，boxes 为煤矿三元组列表。所有耗时仅统计视觉处理，不包括读取、YOLO 和控制器。
