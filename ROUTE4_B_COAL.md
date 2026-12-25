# U1 B 组煤矿接口与回归结果

基线 67c870c22004df4a5873e944fb79f077bf339689，分支 route4/vision-u1。供 A 用相同控制器做配对实验。未改默认策略或评测文件。按用户确认，本轮没有现成煤矿 YOLO，使用 RGB 规则，不需要矿石权重。无训练、无外部数据。

## 接入

    from mc_rl.coal_vision import detect
    from mc_rl.unified import build_unified
    agent = build_unified(minerals=detect)

detect 输入 uint8 RGB 512×512×3，输出空列表或单个 ('coal_ore', (x1,y1,x2,y2), score) 组成的列表，xyxy 为原图像素边界。没有 stone 输出。内部阈值 0.80，满分 1.60，非概率。U1 visible_coal 原有 0.45 只作下游检查。无 NMS，按三个尺度取最高分区域，检查灰度分布并连接邻近暗斑估计范围。U1 对齐后按长边 0.15 区分靠近与开挖。纹理范围和实际距离不完全对应，框小仍可能导致过度前进。

## 离线对照

输入为课程 teacher_v2/ready 示范的 RGB，供课程内评测，未核实素材对外再分发许可。只用文件名、刻和种子定位样本。130 帧来自 48 张地图，12 帧各标一个可见煤矿目标区域，118 帧无明确目标。包含先前根据报警挑的样本与人工估计的局部框。属于回归测试，不能视为独立盲测。两版均通过 visible_coal 选一个实际目标。预热 5 帧，Windows CPU，OpenCV 单线程，输入已在内存中。无 GPU 分配。耗时受并发负载影响。

| 规则 | 中心命中 | 负帧报警 | P@50 | R@50 | 单类 AP50 | P50/P95 ms |
|---|---:|---:|---:|---:|---:|---:|
| U1 原版 | 2/12 | 27/118 | .028 | .083 | .004 | 4.22 / 11.10 |
| B 版 | 10/12 | 3/118 | .385 | .417 | .160 | 14.64 / 21.81 |

AP50 按部署阈值后保留的单个目标做 101 点插值，不能与全候选框 COCO 榜单横比。按面积平方根分桶，<32 无样本，32 至不足 96 的 11 个目标 B 命中 5 个，原版 1 个。≥96 的 1 个两版都未达到 IoU 0.5。B 有 5 个框中心在目标内但重合度不够。1421 第 4888 刻暗处和 1650 第 2840 刻遮挡漏报。

37 张图完整重算 6370 帧，与上述样本重叠。U1 325 帧触发，涉及 14 图。B 版 10 帧，涉及 2 图。已复核 6108 地沟 6 帧为煤矿，重复经过同一地点。6228 第 208、256、408、1592 刻 4 帧疑似裂纹或砂砾。上一轮纹理规则的 12 次远景阴影触发消失。未逐帧标全量真值，触发减少不能当作误报下降率。两次连续挖掘后仍有真煤矿可见，未加一刀切的动作屏蔽。

建议 A 在未见过的新图上只切换 minerals，保留物品、控制器和其他模型设置。按局记录首次看见、首次对准、接近次数、挥镐、获得煤炭、火把、伤害与存活。不得用 327411 至 327415 或正式图调参。当前无实机收益结论。

## 复现

在仓库根目录运行，READY 替换为 runs/teacher_v2/ready 的实际路径。两个回放清单均在 annotations。

    python -m unittest discover -s tests -p "test_coal_vision.py"
    python -m unittest discover -s tests -p "test_unified*.py"
    python scripts/bench_coal_u1.py READY runs/b_coal
    python scripts/scan_coal_u1.py READY annotations/coal_u1_seeds.txt runs/b_coal/full.csv

新增 7 项测试通过。Windows 原生 unified 测试 21 项通过，test_unified_day 因 Linux fcntl 无法导入。在测试进程提供空 fcntl 模块并让临时目录继承权限后 23 项通过，未验证 Linux 批处理锁。实际加载两份 TorchScript 后已验证 explore 和 mine 共用注入的检测器。
