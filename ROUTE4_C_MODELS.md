# 路线四 C 组地形模型

开发分支为 `route4/terrain-u1`，基于 U1 的 `67c870c`。复现最近的实机配置时，按下文合入 A 的 U2 控制器 `e077181`。两套方案使用同一个控制器接口，均在 CPU 上以 FP32 运行。

| 选择参数 | 对应方案 | 何时运行模型 |
| --- | --- | --- |
| `S3_DA` | V1 + S3 + DA224 → DA476 | V1 发现可疑热区时，S3 复核岩浆和火焰。需要深度时先用 224，估计落差 ≥ 2 格或估计无效时再用 476。 |
| `DA476` | V1 + DA476 | V1 识别热区。需要深度时直接用 476，跳过语义分割。 |

两者共用 V1 的天空、水面、水岸规则。两档分辨率共享一份深度网络。原有硬拦截优先，控制器决定何时检查前进动作、低头确认或转向。

## 取代码和权重

在已配置团队仓库 `origin` 的目录执行。用独立工作目录，避免覆盖已有的权重和实验。

```bash
git fetch origin route4/terrain-u1 route4/terrain-baseline
git worktree add -b local/c-terrain ../mc-c-terrain origin/route4/terrain-u1
cd ../mc-c-terrain
```

使用 U2 时再执行下面这一步。只测试 C 分支上的 U1 时可以跳过。已在 A 分支开发的队友也可以直接将 `origin/route4/terrain-u1` 合入自己的测试分支。

```bash
git merge --no-edit e077181554d709b5b221f9cc6b06961b2b271c4f
```

沿用项目的 Python 环境。验证环境为 Python 3.8、PyTorch 2.4.1 CPU、NumPy 1.24.4 和 Pillow 10.4，需 OpenCV。缺少模型依赖时可在该环境执行以下命令。

```bash
python -m pip install transformers==4.46.3 safetensors==0.5.3 tokenizers==0.20.3 huggingface-hub==0.26.5
```

将收到的 ZIP 放到仓库上一级目录，下面以文件名 `route4_c_models.zip` 为例。解到仓库根目录会生成 `weights/`。压缩包已含启动说明、上游声明和逐文件校验值。模型均从本地加载。

```bash
python -m zipfile -e ../route4_c_models.zip .
sha256sum -c weights/C_SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
python -m scripts.terrain_c --verify-only
python -m scripts.terrain_c --controller U2
```

在未合入 U2 的 C 分支上，最后一条改为 `python -m scripts.terrain_c --controller U1`。默认依次检查两套配置。加 `--variant DA476` 或 `--variant S3_DA` 可以单独运行。加 `--weights /path/to/weights` 可切换目录。单独的 DA476 只检查 5 个共用文件。

自检创建智能体，分别用合成图检查深度计算、热区判断和重置。两行输出应都有数值型 `depth` 和 `heat` 为 `lava`，只有 S3_DA 的 `segmented` 为真。此过程无需游戏客户端，不能用来估计实机存活率。

## 接入实机

在创建智能体的位置选择一套配置，之后沿用原来的游戏循环。每局开始仍需调用 `agent.reset()`。所有画面均为 512 × 512 的 RGB 图像。

```python
from mc_rl.terrain_c import build_agent

agent = build_agent('S3_DA', controller='U2')  # 或将 S3_DA 换成 DA476
agent.reset()
```

如果已有 U1 或 U2 智能体，在首次决策前执行下面两行即可。保留原有的目标检测器、调度和动作仲裁。

```python
from mc_rl.terrain_c import attach

attach(agent, 'DA476', weights='weights')
```

`attach` 同时设置 `agent.sensor` 和 `agent.depth_gate`。接入 A 的测试脚本时，如需记录画面，请包装安装后的 `agent.sensor`。单独使用基线的 `--sensor` 参数会漏掉深度检查。每个智能体独立维护历史，每次换局重置。

## 文件和来源

| 包内相对路径 | 用途 |
| --- | --- |
| `weights/trunk.torchscript`、`weights/prey.torchscript` | 团队原有的树干和猎物检测器，创建完整控制器使用 |
| `weights/da2mc/model.safetensors`、`config.json`、`preprocessor_config.json` | 两套方案共用的深度模型和预处理参数 |
| `weights/c3/model.safetensors`、`seg.pt` | S3 的 SegFormer 编码器和 C 组训练的八类分割头，仅 S3_DA 使用 |

- 深度模型来自 [thealper2 的 Minecraft Depth Anything V2 Base](https://huggingface.co/thealper2/depth-anything-v2-base-minecraft/tree/4f06474cb625eb30a98821555d58384d32e27d39)，沿用原始权重及配置。包内附模型卡 `weights/da2mc/README.md` 和 [CC BY-NC 4.0 许可链接](https://creativecommons.org/licenses/by-nc/4.0/)。
- 分割编码器来自 [NVIDIA SegFormer-B0 ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512/tree/489d5cd81a0b59fab9b7ea758d3548ebe99677da)，原始权重保持不变，运行时接入项目分割头。完整许可见 `weights/c3/LICENSE`。
- 本包用于团队非商业研究和评估。转交时保留来源和许可。无需旧的 D3 深度头、训练数据、历史实验目录或其他工作树。

在仓库根目录运行 `python -m unittest discover -s tests -p 'test_terrain_c_models.py'` 可检查配置和切换逻辑。需要重新打包时运行 `python -m scripts.pack_terrain_c release/route4_c_models.zip`，目标 ZIP 路径须未被占用。
