# 路线四 B 组 · V2 和两种 Minecraft 深度模型的对照

**给组长的结论**　暂留 V2，不把深度模型接入逐步控制。匹配游戏视野、采用相同的 3 格门槛后，Depth4MC 在 V2 会放行的低头追击里多提醒了一次，代价是 23 个安全高处有 7 个被误报。Depth Anything V2 的 Minecraft 微调版在这 23 个位置未误报，也没有新增提醒。两模型值得研究的用途是减少无效低头，当前机器每次推理约两秒，暂时适合离线复核。

[逐图对照和时间轴](runs/route4/b_review/depth_v3/cpu6/index.html) · [提前提醒明细](runs/route4/b_review/depth_v3/cpu6/crop_events.csv) · [分图结果](runs/route4/b_review/depth_v3/cpu6/crop_maps.csv) · [分类指标](runs/route4/b_review/depth_v3/cpu6/crop_metrics.csv) · [视野与阈值](runs/route4/b_review/depth_v3/cpu6/projections.csv) · [逐帧数值](runs/route4/b_review/depth_v3/cpu6/projected_frames.csv)

## 一次危险只计一次

| 匹配视野，3 格报警 | 提前报断坡 | 提前报险，含水与岩浆 | 报险或要求复看 | 高处误报断坡 | 台阶和坡地误报断坡 | 低头对照报警 |
|---|---:|---:|---:|---:|---:|---:|
| V2 规则 | 0/9 | 3/9 | 7/9 | 0/23 | 0/26 | 0/9 |
| V3-A 加 Depth4MC | 7/9 | 7/9 | 8/9 | 7/23 | 3/26 | 1/9 |
| V3-B 加 DA V2 MC | 5/9 | 5/9 | 7/9 | 0/23 | 0/26 | 0/9 |

前三列用 4 张开发图上特意挑出的 9 段快速下降，合计 24 张符合条件的提前画面。V2 的断坡列只算直接因断坡拦停。V2 还能先要求低头，等下一张图再决定是否转向。三组都只比较第一步会不会提醒，未运行改变路线后的新轨迹，无法判断真正救回了几次。

- **新增机会**　[8205 第 4160 刻](runs/route4/b_review/depth_v3/cpu6/index.html#hunt_guard_8205_4160.png) 低头 60° 追击，V2 继续走。Depth4MC 在下降窗口前 16 刻提示落差，DA V2 MC 估计约 2.67 格，低于门槛。角色从第 4160 刻的 Y71 降到第 4192 刻的 Y64，生命从 20 降至 17。模型估计值不能当作真实跌落高度。
- **已有保护**　[8207 第 2184 刻](runs/route4/b_review/depth_v3/cpu6/index.html#eat_8207_2184.png) 两个模型看到了树后的落差，V2 已经在第 2176 刻要求复看。另外 3 段临海险情 V2 都会因水面提前转向。
- **共同漏掉**　[8205 第 1528 刻](runs/route4/b_review/depth_v3/cpu6/index.html#eat_8205_1528.png) 冲刺跳，陡坡和河流偏右，三组在 3 个同向前进时点都没拦下或复看。V2 对冲刺跳没有执行普通前跳的全部检查。模型只评估中央通道，侧边风险仍可能漏掉。

## 高处是不是太保守

23 个已知能走的高处位置，V2 要求复看 23 次，其中 19 次只因为海拔高。64 个普通安全点里，V2 要求复看 24 次，其中 21 次只因海拔高。26 个安全台阶和坡地里复看 5 次。**这些位置没有一个被 V2 直接判为断坡。** 逐帧重置忽略了冷却时间，复看次数不能换算为实机低头频率。

[额外试算](runs/route4/b_review/depth_v3/cpu6/crop_height.csv) 只让模型判断是否取消纯高度引发的复看，其余保护保持不变。Depth4MC 让高处复看从 23 次降到 8 次，DA V2 MC 降到 4 次，9 段下降中仍各有 7 段得到至少一次提醒。该口径可能掩盖首个提醒延后，暂不据此放宽保护。

[门槛变化](runs/route4/b_review/depth_v3/cpu6/crop_thresholds.csv) 采用 2 格、3 格和 4 格，Depth4MC 分别提前识别 7、7、7 段，DA V2 MC 为 7、5、4 段。DA V2 MC 的 2 格设置能多覆盖那次低头追击，同时在高处和台阶坡地各误报一次，固定抽样中误报 2/87。这个门槛是探索性结果，需另找开发地图验证。

## 为什么要改变模型输入

最初按 70° 处理整张图，在低头走过的安全对照中，Depth4MC 报警 9/9，DA V2 MC 报警 8/9。比如 [193603 第 4472 刻](runs/route4/b_review/depth_v3/cpu6/index.html#terrain_193603_4472.png) 低头 45° 仍能看到海平线，说明视野假设不合适。

[按方块边缘估计相机视野](runs/route4/b_review/depth_v3/cpu6/camera.csv) 使用画面、俯仰和朝向，把较长直线与三个世界坐标轴的消失点方向匹配。只用固定抽样估计参数，512 方图的焦距约为 119 像素，视场角约 130°。高处、下降参考帧和低头对照各自合并估计时也得到约 119 像素。该值适用于这批回放，不能假定所有游戏设置都一样。

| 输入与几何假设 | Depth4MC 提前报断坡 | DA V2 MC 提前报断坡 | 87 个无断坡点误报，依次为两模型 | 低头 9 点报警，依次为两模型 |
|---|---:|---:|---:|---:|
| 整图误按 70° 投影 | 6/9 | 4/9 | 2、0 | 9、8 |
| 整图按 130° 投影 | 9/9 | 9/9 | 44、26 | 7、3 |
| 中心裁至约 70° 后重新推理 | 7/9 | 5/9 | 14、1 | 1、0 |

最后一行只把中央 168×168 像素交给模型，V2 一直看完整画面。此法会损失周边信息和细节。裁剪是观察到低头误报之后的补测，整批都是开发样本。网页默认显示匹配视野的结果，黄框是两模型的输入范围，可切换到全图 130°。为复现初次结果，未带 `crop_` 前缀的旧 `summary.csv`、`events.csv`、`metrics.csv` 保留最初 70° 假设。

还有一个单独的问题。V2 在 [4160](runs/route4/b_review/depth_v3/cpu6/index.html#hunt_guard_8205_4160.png)、4168、4176 刻低头 60° 步行时，落脚点水色检查上下边界在 128 行降采样图中都取整为 51，平均值无效。试算取第 51 行和扩大到相邻多行，3 帧水色占比仍为零，仍会前进。这个问题不能单独解释跌伤。本次未改控制器。

## 固定抽样的误报与漏报

按时间间隔从 16 张开发图抽了 94 帧，断坡、近障碍各有 7 个未知，按项排除。断坡只有 87 个确认无断坡的样本，无法估计自然召回率和漏报率。Depth4MC 在这组里误报 14/87（16.1%），DA V2 MC 误报 1/87（1.1%），是 [193507 左侧有河、正面有草岸](runs/route4/b_review/depth_v3/cpu6/index.html#guard_193507_2320.png)。64 个明确可走点里，两者分别报了 8 次和 1 次。26 个安全台阶或坡地取自这 64 个点里复核文字含“阶”或“坡”的位置，未覆盖所有曾被控制器放弃的路线。

| 近障碍独立判断 | 命中 | 漏报 | 误报 | 正确放行 | 准确率 | 漏报率 | 误报率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 首帧没有独立障碍报警 | 0 | 10 | 0 | 77 | 88.5% | 100% | 0% |
| Depth4MC | 6 | 4 | 6 | 71 | 88.5% | 40% | 7.8% |
| DA V2 MC | 8 | 2 | 13 | 64 | 82.8% | 20% | 16.9% |

DA V2 MC 发现了 8 个障碍，同时会把一些可以通过的位置判成受阻。近处看见树叶，不一定会撞上。V2 的受阻后绕行依赖动作历史，本表只看能否提前发现。近障碍没有计入断坡命中。

## 建议分工

- **B 组** 保留 DA V2 MC 的 2 格方案作为离线候选，另外收集低头追猎、树叶侧边、冲刺和窄岸的完整前后帧。按地图划开验证集，不再用这批画面决定门槛。
- **A 组** 先核查冲刺跳与低头取样，复查发现风险后如何停步、选方向和恢复追击。不要仅凭模型给出的安全判断覆盖现有水面或岩浆保护。
- **C 组** 用未参与调试的开发图比较受伤、落水、复看时间、获肉和耗时。不能把离线多提醒一次写成实际避免一次跌伤。

## 对照方法与边界

- **三组共用一份输入。** 159 个原有标注位置加 54 张相邻帧，每个模型推理 213 张。另有 9 个低头对照。视野校正后两模型各补跑 150 帧，含 94 个固定抽样、23 个高处、24 张提前帧和 9 个低头对照。V2 直接调用实验类 `NavigationDay.choose`，只替换上游猎物决策以固定移动建议，逐帧重置。使用原位置、视角、生命和亮度，按空气和饱食充足、近期无伤、未入水的追猎状态初始化。原本是转向的 7 个固定抽样点，用前跳检查朝向。保留原冲刺跳，V2 这条动作没有普通前跳的全部防护。无法恢复历史冷却、落脚速度、入水状态或后续三次低头的结果。
- **V3 是离线叠加试算。** 保留 V2 的原有转向与复看。额外断坡信号可以建议停步，没有把信号接入实际控制器。“报险”包括断坡、水面、岩浆。“含复看”还包括 V2 请求补看一眼。二者都只算当时能否提醒，不能当成成功避开次数。
- **几何规则相同。** 裁剪后按垂直视场角 70°，眼高 1.62 格，模型输出按相机前向深度处理，结合俯仰角估计垂直落差。取中央 16% 宽、若地面平坦则会落在前方 1.25～4 格的可见像素。预估落差第 75 百分位达到 3 格报断坡。近障碍取相对水平线上 10° 到下 12° 的中位前向距离，小于 1.5 格报警。剔除非正深度，窗口不可见或有效像素不到一半则不追加信号。固定样本和高处对照均有有效断坡读数。没有真实像素深度，不能据此判断模型量距离有多准。
- **时间与地图。** 按原 [标注说明](ROUTE4_TERRAIN_DIAGNOSIS.md) 使用 8205～8208 的 9 段快速下降，16 刻内高度下降至少 4 格，8 段掉血，1 段入水。动作、惯性和攻击也会影响结果。严格预警只取不晚于原参考帧、早于下降窗口起点、朝向相差小于 3° 的同向前进帧，每段最多记一次。高处对照要求 24 刻内前进至少 2 格且高度变化不超过 2 格，23 个中 22 个来自 8207。不同版本、同图和连续帧都不能当作全新地图。
- **低头补测。** [原始对照](runs/route4/b_review/depth_v3/cpu6/tilt_controls/controls.csv) 来自 6 张开发图，8 张低头 45°，1 张低头 60°。要求沿原朝向 16 刻净前移至少 1.25 格，侧移不到 0.75 格，24 刻内未掉血、各帧相对起点高差不超过 2 格。剔除同一回放中距已知快速下降不足 120 刻的位置，同地图样本相距至少 3 格，同一局至少相隔 120 刻。实际走过不等于更远处也没有落差。

## 如何重做

工作区为 `route4/vision`，基准 `b18cfb8`，V2 等尚未提交的控制器源码以 [分析快照](runs/route4/b_review/depth_v3/cpu6/sources/) 和 [分析清单](runs/route4/b_review/depth_v3/cpu6/analysis.json) 为准。保留 [输入、版本和 SHA-256 清单](runs/route4/b_review/depth_v3/cpu6/plan.json)。只使用既有开发图的 RGB、公开状态和旧动作，地图编号与事后位移只做评估。未启动实机、训练或正式十图评测，未改动默认入口或提交权重。

1. 用 [地形诊断](ROUTE4_TERRAIN_DIAGNOSIS.md) 的同一份 `terrain_b18` 缓存和 [人工复核表](annotations/route4_paths.csv)。[推理脚本](scripts/depth_infer.py) 按文件名去重，保存每张图及每张深度图的哈希。[比较脚本](scripts/depth_compare.py) 检查帧顺序、哈希和完整性。网络输入是原始 512 方图。[补测脚本](scripts/depth_tilt.py) 另读开发回放与 V2 历史复查记录。所有大文件、第三方依赖和运行结果只保存在本地 `runs` 目录。
2. [Depth4MC 权重](https://huggingface.co/JulianBvW/Depth4MC-Minecraft-Depth-Estimation) 用[作者的 U-Net 结构](https://github.com/JulianBvW/Depth4MC)。按原训练均值和标准差归一化，缩到 480 方图，两侧各镜像补 3 像素以适配解码器，输出裁掉补边。[Depth Anything V2 Base Minecraft](https://huggingface.co/thealper2/depth-anything-v2-base-minecraft) 用 476 方图与原预处理配置，直接读预测格数，不用测试标签校准。两者均双线性还原到 512。两组参数严格加载。抽查 U-Net 和作者实现的前向输出及 DA 的预处理器输入，[最大差值均为零](runs/route4/b_review/depth_v3/cpu6/implementation_check.json)。DA 模型卡注明训练时为宽屏飞行画面，水和玻璃可能读到后方深度。方图、视角、起跳和树叶遮挡都会影响估计。课程提交前仍需确认外部权重使用条件。
3. 本机 Intel i5-13500H、Python 3.8.20、PyTorch 2.4.1 CPU，推理用 float32、6 线程、单张、每个模型预热两次，DA 先跑。计时包含缩放、归一化、前向和还原，排除磁盘读写、加载模型和猎物检测。V2 只计一次 `choose`，额外几何计算另列。合计为同帧分项相加，环境有其他任务，不能直接折算游戏帧率。[延迟表](runs/route4/b_review/depth_v3/cpu6/latency.csv) 只统计两边相同的 180 张原视野图。V2 单帧中位数 5.7 毫秒，加 Depth4MC 约 2.08 秒，加 DA V2 MC 约 2.37 秒。另 33 张只展示，无追猎比较。裁剪版保持网络输入尺寸，抽查耗时见 [首批](runs/route4/b_review/depth_v3/crop.log) 和 [补测](runs/route4/b_review/depth_v3/fixed.log)。
4. 在项目根目录执行以下命令。首次运行需联网取已固定版本的权重并校验，缓存齐全可省略 `--fetch`。若只重看结果，可直接打开本地 HTML。已有同名运行目录时另选名称。

```bash
source scripts/activate.sh
export DEPTH=runs/route4/b_review/depth_v3
python -m pip install --no-deps --only-binary=:all: --target "$DEPTH/deps" \
  transformers==4.46.3 safetensors==0.5.3 huggingface-hub==0.26.5 \
  tokenizers==0.20.3 regex==2024.11.6 PyYAML==6.0.2
export PYTHONPATH="$PWD/$DEPTH/deps:$PWD" HF_HOME="$PWD/$DEPTH/hfcache"
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m scripts.depth_infer --run repeat1 --fetch --models da2mc depth4mc
python -B -m scripts.depth_compare --run repeat1
python -B -m scripts.depth_tilt --run repeat1
python -B -m scripts.depth_crop --run repeat1
python -B -m scripts.depth_fixed --run repeat1
python -B -m scripts.depth_fov --run repeat1
python -B -m scripts.depth_review --run repeat1
```

[专项测试](tests/test_depth_compare.py) 覆盖几何、不可见区域、提前时点、空分母、V2 首次动作、仅高度复查和低头对照筛选。原课程环境的 [273 项测试](runs/route4/b_review/depth_v3/tests_camera.log) 通过 272 项，跳过 1 项。[提交入口模拟检查](runs/route4/b_review/depth_v3/entry.log) 在重复 1 和 8 下均通过。
