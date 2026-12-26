# B 组启动指南

W3 自然水域验证沿用当前任务、环境和输出目录。另开工作目录接手 C 的地形对照和 [E1–E5 脱困训练](ROUTE4_ESCAPE_TRAINING.md)。先准备 E1，等有空闲客户端再跑实机。无需为本分支重跑 W3。

## 单独准备工作目录

在 WSL 或 Linux 下，使用能运行课程 MineRL 的环境。若需变更依赖，先复制环境，保留 W3 当前环境。参考版本为 Python 3.8、MineRL 0.4.4、Java 8、PyTorch 2.4.1、NumPy 1.24.4、OpenCV、Pillow 10.4，无显示器时需 Xvfb。C 组离线推理还需要 [这些依赖](ROUTE4_C_MODELS.md)。本分支已合入 C 的代码，无需切换分支或复制旧包里的源码。

```bash
git clone --single-branch -b route4/ppo-integration https://github.com/jenny-cyj/Homework2-MC.git route4-escape
cd route4-escape
git switch -c route4/escape-b
bash run_b.sh setup ../Route4_B_U2_C_PPO_1227.zip
bash run_b.sh check
bash run_b.sh train-check runs/train_check01
```

模型通过组内私下交接。若已有解压目录，可将 setup 的参数改为 ../route4_terrain。只读取 [清单](scripts/ppo_assets.sha256) 中的 19 个文件，包括模型、配套配置、许可及训练检查点。校验 SHA-256，相同文件跳过，不同文件停止，保留原件。单独的 C 模型包缺少其他模块。新实验一律使用新的输出目录。

- check 验证两种 C 地形推理、U2、煤矿 RGB、P3、W2/W3 和 P5 加载。
- train-check 在代理环境各执行一次水域、固定目标和视觉导航 PPO 更新。只有水域示例从 W2 检查点初始化。这一步不启动 Minecraft，也不能据此报告实机成绩。
- 训练检查点在 checkpoints/ 下，部署模型在 weights/ 下。请区分 PyTorch 训练状态和 TorchScript 推理模型。可设置 MC_YOLO_DEVICE=cpu 降低 GPU 占用。

## 客户端空闲后跑地形对照

```bash
bash run_b.sh quick runs/terrain01
bash run_b.sh regression runs/terrain02
```

先检查 quick 的 summary.csv 和逐局证据。水面、岩浆各跑 U2、S3_DA、DA476 三臂。regression 另含木头和煤矿，检查安全干预有没有阻断正常移动。两套 C 模型各自独立比较，不预设胜者。若使用无桌面环境，请沿用现有 MineRL 虚拟显示设置。

自然地图先侦察并确认落点。将下列变量设为实测种子、坐标和朝向，使用同一起点分别跑三臂。

```bash
bash natural_b.sh terrain runs/ridge01 "$SEED" "$X" "$Y" "$Z" "$YAW" "$PITCH"
```

每臂默认上限 240 刻。核对 comparison.json 的 same_start、first_mae 和首帧，复查各臂网页。把地形误拦、漏拦、无路可走和策略振荡分开记录。C 的危险识别测试与脱困训练分开统计。

## 可复用的实验入口

| 任务 | 代理训练 | 实机对照 | 复核与网页 |
| --- | --- | --- | --- |
| P3 固定目标 | scripts/train_static_ppo.py | scripts/run_static_campaign.py | check_static_ppo、report_static |
| W2/W3 水域 | scripts/train_water_ppo.py | scripts/water_campaign.sh | check_water_ppo、report_water |
| P5 视觉导航 | scripts/train_p5.py | scripts/p5_campaign.sh | check_p5、report_p5 |
| 搜索记忆 | 规则消融 | scripts/search_campaign.sh | check_search、report_search |

在仓库根目录运行 Python 模块，例如 `python -m scripts.train_static_ppo --help`。视觉相关模块含 B 组的煤矿识别和遮挡复核工作。以下命令只生成评测任务，可用于检查环境。正式实机评测时去掉相应的 QUEUE_ONLY 变量，换新目录。P5 默认启动三个客户端，勿与运行中的批次抢占资源。

```bash
source scripts/water_env.sh
P5_QUEUE_ONLY=1 bash scripts/p5_campaign.sh runs/plan_p5
SEARCH_QUEUE_ONLY=1 bash scripts/search_campaign.sh runs/plan_search 1
WATER_QUEUE_ONLY=1 WATER_BLIND_ACTOR=weights/water_blind_w3.torchscript bash scripts/water_campaign.sh runs/plan_water weights/water_escape_w2.torchscript 1 8801
```

请将新代码和复现实验说明提交到自己的分支。权重、检查点、原图、轨迹、日志和完整网页通过组内私下交接，避免上传到公开仓库。
