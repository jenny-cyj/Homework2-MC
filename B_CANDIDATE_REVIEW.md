# 树干和煤纹离线复核

适用于有 trace.json 和原始 512×512 RGB PNG 的片段。所有工具独立运行，不注入控制器。以下命令从仓库根目录运行，输出文件须使用未占用的路径。用本地交接权重和独立的煤矿正面裁片替换示例路径。

```bash
python -m scripts.trunk_candidate_audit weights/trunk.torchscript trees.jsonl dev/jungle dev/alpine --save-raw
python -m scripts.vein_candidate_audit face.png coal.jsonl dev/scree dev/falls dev/vein
python -m unittest discover -s tests -p 'test_review_candidates.py'
```

树干工具对原帧预热后在 CPU 上复跑。每帧保存全图峰值、过线的 xywh 像素框、按原解码器 NMS 后的 xyxy 像素框、可疑树冠标志及纹理补框。--save-raw 另存原张量，形状为 5 × 5376。nav_box 来自轨迹，采用归一化 xywh。显式阈值为分数大于 0.10。连续判定默认每 4 刻采样，第三次连续命中时确认，缺采样会中断。

- mc_rl.trunk_review.trunk_cues(rgb) 返回水平条纹树皮的纵向连通块和针叶下的短深色块。coverage 是候选区域的像素覆盖率。草地上的马、泥土会触发小框，应当作为补充观察，避免按覆盖率和 YOLO 分数混排。
- unsupported_canopy(rgb, box) 标记以天空或树叶为主且缺少树皮颜色的候选。对陌生材质或低照度先人工检查。主检测结果保持不变。
- scripts.vein_candidate_audit.local_peaks(rgb) 导出每个尺度最多八个空间分散峰。selected 是原始全局赢家，reason 是原始路径，其他峰只记录独立尝试时的 check。window 是计分窗，extent 是通过检查时的扩展框。原检测仍是先取一个全局峰，再过分数、灰度和裂纹检查。
- mc_rl.vein_review.VeinReview(reference).candidates(rgb, attacking=False) 需要独立的 48×48 RGB 正面煤矿裁片和真实攻击状态。已有正式框时才在附近按多个尺度复核，攻击中返回空列表。相关系数仅反映正面纹理相似性，斜视时可能没有补框。无跨帧方块身份，不以提示或复核框触发挖掘。

开发样本 jungle、alpine、scree、vein、falls 仅用于排查。新图按世界种子分开，调参用过的整张地图转入回归集。自然生成、固定群系和布置方块的受控场景分开统计。命中、候选排序和最终入包分别报告。
