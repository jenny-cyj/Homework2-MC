# 路线四 · 第一阶段猎物跟踪对照

[实战回放](http://127.0.0.1:8777/t4_hunt_v1/) · [实战汇总](http://127.0.0.1:8777/t4_hunt_v1/summary.csv) · [同帧对照](http://127.0.0.1:8777/track_offline/#16) · [上一轮转速实验](ROUTE4_TURN_HUNT.md)

[T4 单进程性能对照和 CUDA Graph 加速测试](ROUTE4_T4_PERF.md)

## 结论和实战表现

**推荐把 T4 作为下一轮有 GPU 的开发候选，保留 T1 作为低开销对照。** T4 在这批近距离实战多拿到 3 局肉，发生搜索超时的局数从 12 降至 3。T3 虽然多赢 1 局，但 6 局猪共发生 29 次搜索超时，跟踪连续性较差。

| 指标 | T1 自研规则 | T3 BoT-SORT | T4 SAM 2.1 |
|---|---:|---:|---:|
| 牛 | 4/6 | 4/6 | 5/6 |
| 猪 | 4/6 | 4/6 | 5/6 |
| 羊 | 5/6 | 6/6 | 6/6 |
| 鸡 | 6/6 | 6/6 | 6/6 |
| 获肉合计 | 19/24 | 20/24 | 22/24 |
| 获肉率 | 79.2% | 83.3% | 91.7% |
| 平均游戏刻数，失败按 400 刻 | 224.5 | 216.0 | 198.8 |
| 至少一次搜索超时的局数 | 12 | 14 | 3 |
| 累计搜索超时次数 | 14 | 52 | 5 |
| 跌出平台的局数 | 0 | 0 | 0 |

每版 24 局。T1 使用已冻结的实测记录，T3、T4 共新增 48 局。实战页额外列出 N2-RGB 历史结果。全部 96 局、8,978 张回放图通过文件及时间线校验。场景为平地单只动物，种子 90410，起始摆放距离约 3 格，手持木剑，400 刻内背包新增对应肉类才算成功。动物会自由行动，不能按轮次逐帧配对。T1 第一局羊没有锁定目标，仍计失败。各物种只有 6 局，结果不能外推到自然地图、全天生存或正式评分。游戏刻数与实际运行耗时分开看。

**值得回看的三局**

- [T4 第二局牛](http://127.0.0.1:8777/t4_hunt_v1/#cow_2_T4@18)在第 18、84、116 刻发出攻击，151 刻拿到肉，没有搜索超时。
- [T4 第五局猪](http://127.0.0.1:8777/t4_hunt_v1/#pig_5_T4@238)在第 238 刻的框置信度约 0.86。第 240 刻猪仍在眼前，控制器达到了追击预算并执行大转向。上一击在第 148 刻，受击色变在第 152 刻，已经超过允许延长追击的 64 刻和 80 刻窗口。后续建议对仍然近距离可见、前方安全的目标测试一次有上限的延时。
- [T4 第五局牛](http://127.0.0.1:8777/t4_hunt_v1/#cow_5_T4@202)在第 30、202、292 刻搜索超时。两次攻击后都观察到了红色变化，400 刻内没有拿到肉。这个案例仍需改善失锁后的重新捕获。

T4 的一个进程在控制器接管前只渲染出天空。随后尝试单进程时遇到 MineRL 返回倒序内存视图，PyTorch 无法读取第一帧，没有执行动作。使用共享模型入口补齐了缺失局，没有重跑已计分的局。现已在单进程入口将像素按原顺序转为连续内存。用第 1 局牛的 24 张旧图构造负步长输入，单独调用 T4 实际模型，得到的跟踪结果与原来逐帧相同。

## 测试设计

T1、T3、T4 共用猎物 YOLO、T1 动态转向、攻击冷却、24 刻短时搜索、移动及 N2-RGB 避险。三版均从 YOLO 首次选中的框开始。默认策略和提交入口没有切换。

- **T1** 用公开视角角度、历史速度、大小和颜色判断是否仍是同一只动物。
- **T3** 使用 [Ultralytics 8.3.40 的 BoT-SORT](https://github.com/ultralytics/ultralytics/blob/v8.3.40/ultralytics/trackers/bot_sort.py)。开启稀疏光流相机运动补偿，关闭 ReID。按 10 次决策/秒设置，保留 12 次丢失记录。只接受原编号关联到的当帧 YOLO 框。编号变了就会暂时不输出，原控制器释放目标后才可重新选择。
- **T4** 借鉴 [ROCKET-1](https://arxiv.org/abs/2410.17856) 的视频分割跟踪思路。用 YOLO 框提示 [SAM 2.1 Tiny](https://github.com/facebookresearch/sam2)，后续只给模型当前画面和历史记忆。输入改为 512 方图。掩码外接框与 YOLO 候选框的最大交并比达到 0.22 时，使用相应的 YOLO 框。完全没有候选框时，允许掩码短暂补位最多 6 刻。掩码为空、过大或与已有候选冲突时停止补位。此版本未训练 ROCKET-1 的动作网络。

## 旧策略跟丢的瞬间

复用 N2-RGB、T1、T2 各 24 局的 6,805 张回放图。去除 72 张结局图，共 6,733 个决策画面。先在 GPU 上缓存同一套 YOLO 候选框，再按录像原本的视角和时间顺序分别运行三版跟踪器。只复用历史攻击时点做受击变色判断。跟踪器自行维护记忆，超过 24 刻没有目标时重新开始。这是离线跟踪测试，无法预测替换跟踪器之后人物会去哪里。

在旧版 38 次搜索超时事件中，定位最后一次锁定后的第一个决策画面。先按缩略图人工估计可见区域，记录在[标注文件](annotations/route4_track_losses.csv)。框与手工范围的交并比达到 0.30 且当帧没有新建锁定，计为接住。34 帧动物可见，3 帧看不见，1 帧只剩极少边角，排除。3 个看不见的样本均未输出目标。

| 旧策略失锁但动物仍可见 | T1 | T3 | T4 |
|---|---:|---:|---:|
| 牛 | 0/21 | 1/21 | 19/21 |
| 猪 | 0/9 | 2/9 | 7/9 |
| 羊 | 0/3 | 0/3 | 2/3 |
| 鸡 | 0/1 | 1/1 | 1/1 |
| 合计 | 0/34 | 4/34 | 29/34 |

**这组样本特意选自原有匹配规则失败的时刻。** T1 的 0/34 不能解释成整体识别率。T4 的 29 次里，24 次找到与掩码一致的检测框，5 次由掩码补位。后续仍可能跟丢。可以直接看[牛贴近左侧边缘的第 40 刻](http://127.0.0.1:8777/track_offline/#16)。

[全量离线统计](http://127.0.0.1:8777/track_offline/summary.csv)中，三版分别有 5,608、3,849、5,727 个决策输出目标。输出不保证正确。持续有输出且未新建锁定时，跟踪模块单次耗时中位数约为 0.61、42.87、99.20 毫秒。统计包含候选匹配、掩码推理等工作，不含 YOLO、游戏和读取图片。部分时段与实机并行，机器负载有变化，只作本机开销参考。

## 动物群中的目标保持

在 3 段历史实机录像里，固定相同的初始目标，之后每次决策重新检测，检查 14 个手工标记的时刻。跟踪框覆盖原目标中心即算对准，每边留 1.2% 的标注容差。样本少且相邻帧相关，无法代表普遍的换目标概率。

| 片段 | T1 | T3 | T4 |
|---|---:|---:|---:|
| [草地牛群 294005](http://127.0.0.1:8777/track_offline/#39) | 4/4 | 4/4 | 4/4 |
| [树林猪群 193804](http://127.0.0.1:8777/track_offline/#46) | 5/5 | 0/5 | 3/5 |
| [黑白羊 6121](http://127.0.0.1:8777/track_offline/#48) | 5/5 | 5/5 | 5/5 |
| 合计 | 14/14 | 9/14 | 12/14 |

猪群第 40 刻，原目标在画面横向 49% 左右。T3 的原编号已失效，重新选中了横向 21% 的近处猪。T1 和 T4 仍选中了原先的猪。T3 在其余 4 个猪群检查点没有输出，T4 有 2 个检查点没有输出。

## 如何复现

原环境为 Python 3.8、PyTorch 2.4.1、Java 8、MineRL，沿用[采木 YOLO 实验](ROUTE4_YOLO.md)中的独立 Ultralytics 8.3.40 环境。T4 需要可用的 CUDA 设备和 BF16 支持。外部依赖、SAM 权重与大体积录像均保留在本地。权重 SHA-256 为 `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`。

在项目根目录初始化一次。

```bash
python -m venv --system-site-packages runs/track/env
runs/track/env/bin/python -m pip install lap==0.5.14 hydra-core==1.3.8 iopath==0.1.10 tqdm
git clone https://github.com/facebookresearch/sam2.git runs/track/sam2
git -C runs/track/sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt -o runs/track/sam2.1_hiera_tiny.pt
```

每次实验先设置环境。离线部分需要本地的 `rgb_hunt_v1`、`t1_hunt_v1`、`t2_hunt_v1` 和三个旧版接管片段。报告校验历史代码和权重。下方采集命令适用于空结果目录。对已有记录可直接运行报告脚本。采集脚本校验冻结的代码与权重，当前版本含后续的内存格式修复，重新采集请用独立工作目录，保留旧实验记录。

```bash
export PYTHONPATH="$PWD:$PWD/runs/route4/yolo_trial/env/lib/python3.8/site-packages:$PWD/runs/track/sam2"
export PATH="$PWD/runs/track/env/bin:$PATH"
export LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 YOLO_AUTOINSTALL=False
python scripts/cache_hunt_detections.py
python scripts/compare_hunt_trackers.py
python scripts/score_hunt_tracking.py
python scripts/score_hunt_tracking.py --herd
python scripts/report_hunt_tracking.py

for worker in 0 1 2 3; do
    python scripts/rgb_hunt.py "$worker" --version T3
done
python scripts/track_pool.py 0 1 2 3
python scripts/report_turn_hunt.py --versions T1 T3 T4 --verify
python -m http.server 8777 --bind 127.0.0.1 --directory runs/route4/nav
```

`track_pool.py` 让四个实机客户端共用一个 GPU 模型，每个客户端独立维护目标记忆。也可按 `T3` 的命令逐个进程运行 `--version T4`。实机 YOLO 均在 CPU 上运行。跟踪器只接收公开观测产生的输入，评分器读取背包里的对应肉类。代码见 [visual_tracking.py](mc_rl/visual_tracking.py)。
