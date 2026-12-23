# 路线四交接｜三个人下一轮分别做什么

**[近距离狩猎六轮实测](ROUTE4_HUNT_SERIES.md)**　72 局新测试中，N1 获肉 19/24，N1+B 13/24，N1.1+B 15/24。平地追击优先对照 N1，全天与危险地形另评。

**[规则导航与 B 模块整合](ROUTE4_RULE_NAV.md)**　分支 `route4/navigation`。以 N1+B 作为规则导航对照，N1 关闭 B 的 V2，N1.1+B 单列脱困修正。全天旧对照和提交默认仍为 guard，局部旧对照为 H5.1。

**[H5.1 新图接管测试](ROUTE4_H51.md)**　20 张新图中 11 局交接，6 局在 600 刻内获肉，续时后 7 局获肉。优先看 294018 击杀后漏捡、294015 近身丢框。全天默认仍用 guard。

**[H5 动态限时与持续跟踪](ROUTE4_H5.md)**　两版均完成交接的 9 张开发图上，600 刻内 H4 获肉 5 局、H5 获肉 6 局。动态续时后 H5 获肉 7 局。全天默认仍用 guard。

**2026-12-23 · [H4 近距离接管对照](ROUTE4_H4.md)**　两版均接管的 10 张开发图上，H3 获肉 4 局，H4 获肉 6 局。交接画面不同，全天默认仍用 guard。A 复查 1041 上坡转身和 193804 多目标切换，B 复核变红与掉落物的混淆，C 在新图分开验证短时找回和完整 H4。

**2026-12-22 · 工作区版本**　默认跑 `control_day_guard`。两个 YOLO 和全天技能链都已接通。下一轮并行做[危险地形诊断](ROUTE4_SAFETY.md)和[追击中的移动与瞄准](ROUTE4_AIM.md)。保留两份 YOLO 权重和默认提交入口。

[路线四方案](runs/route4/PLAN.md) · [全天 12 图](ROUTE4_GENERALIZATION.md) · [地形对照](ROUTE4_TERRAIN.md) · [评测规范](ROUTE4_EVAL.md) · [协作规范](ROUTE4_COLLAB.md) · [作业要求](README.md)

| 负责人和分支 | 拿到文件就能做 | 第一轮交给谁、交什么 |
|---|---|---|
| A 组长 · `route4/control` | 保留 guard。复测持续跟踪，独立对照误报过滤，地形绕行另开候选 | 给 B、C 同一份基准，给 C 独立候选名、代码版本、触发记录和测试命令 |
| B 视觉 · `route4/vision` | 标注前方路径是否危险、是否能及时发现，复核动物交错和挥击前后的画面 | 给 A 带时刻和框的失败样例，给 C 按地图统计的误检、漏检和人工核对表 |
| C 评测 · `route4/evaluation` | 核对旧记录、预先选图、对齐动作节奏，分开统计地形报警、绕行和获肉 | 给 A、B 事前测试清单、同图逐局对照、成功与失败回放、是否建议合入及理由 |

**当前判断**　guard 在 193501～193512 上完赛 11/12，存活中位数 23,982 刻，做齐剑镐 11/12，拿肉 3/12，按时封顶 9/12。地形版在四张回归图上全满分，但在 193601～193604 上两版均完赛 3/4，均分从 80 降到 72.5，封顶从 4/4 降到 2/4。保留 guard，`control_day_terrain`、`control_day_grace`、`control_day_dry` 仅用于分析。以上都属于开发结果，正式十图待测。

**[H3 十张新图](ROUTE4_H3_HOLDOUT.md)**　7 局进入狩猎，3 局挥剑，2 局获肉，共 4 块。A 复查 193902 受击后丢失和两局成功的差别，B 复核 193901 树林误报和 193904 猪旁的岩浆警报，C 将 193901～193910 记录为已知图。全天保持 guard。

**此前已知图短测**　[移动与跟踪](ROUTE4_MOTION.md)三图中 H2、H2M、H3 分别有 1、2、3 局获肉，后两版各得 5 块。H3 优先复测，背景过滤仍在离线阶段。该组复用了上轮两局 H2。

**此前短测**　[重复 1 的高频追击](ROUTE4_AIM.md)在两张已知开发图上每版各跑一次，原节奏、高频、精细瞄准分别有 1、0、0 局获肉。精细版追猪的 120 次连续决策里有 89 次调镜头，最终超时放弃追击。同图各版出生点不同。旧的重复 8 对照中规则、MLP、GRU 分别有 0、1、0 局获肉。四图避险把立即折返从 10 次降至 0 次，获肉仍为 1/4 局。以上均为白天前段开发结果。

## 1. 三人先对齐文件

**先核对 `route4/control` 的实际提交号。** 请确认已拉到含避险和追击短测的提交。权重、示范图像和实机回放需要另取。B、C 可在各自分支的干净工作区执行以下命令，创建独立目录复现实验，保留自己的开发分支。若已有同名目录，请换一个新目录。

```bash
git fetch origin route4/control
git worktree add --detach ../mc-guard FETCH_HEAD
cd ../mc-guard
git rev-parse HEAD
```

按[协作规范](ROUTE4_COLLAB.md)操作分支。A 现有仓库的团队远程名为 `new`，新克隆通常是 `origin`。协作规范第 3 节的旧共享材料只能补早期实验和示范，无法覆盖当前全天版。新一轮按本文第 2～4 节和评测规范执行。

| 交给谁 | 需要哪些材料 | 用途 |
|---|---|---|
| B、C（guard 基准） | `submission.py`、`mc_rl/day*.py`、`woodland*.py`、`hunter.py`、`forager.py`、`prey_guard.py`、`yolo_trunk.py`、`wood_runs.py` 等完整源码及对应测试、`scripts/`、`runs/route4/play.py` 和阶段报告 | 使用同一版本，勿只复制入口文件 |
| 跑提交入口的人 | 下表两份 `.torchscript`，放在仓库根目录的 `weights/` | 课程环境离线加载，无需安装 Ultralytics |
| 用早期 play.py 跑全天开发的人 | 下表两份 `.pt`、`runs/bc_plus/env.sh` 和[示范清单](runs/teacher_v2/ready/manifest.json) | 开发脚本用清单排除示范种子。机器需有 Java 8、MineRL 和本机 YOLO 环境 |
| B | `annotations/`、树干和动物训练索引、所需原帧或示范分片、失败局回放 | 复查目标框和数据划分。旧树干框按 144×144 记录，须用 `train_index.json`、`val_index.json` 找回 512 原帧后复核 |
| B、C 回看实验 | `runs/route4/p0/` 下相应版本的逐局 JSON、`.states`、`.trace`、`replays/` 及 `day_generalization/`、`terrain_study/` 汇总目录 | 逐局 CSV 已随代码提供，点开回放还要保留相对目录下的 HTML。复核画面和统计时另取对应 NPZ 与记录 |

### 复核最近两项短测还需要什么

- **源码**。先检查当前快照中有无 `mc_rl/day_safety.py`、`bank_memory.py`、`chase_features.py`、`local_chase.py`、`temporal_chase.py`，以及两份实验文档引用的脚本和测试。四图和六局短测使用根目录的两份 TorchScript。上表的原始 YOLO 权重用于早期开发脚本。
- **B、C 复核记录**。[避险逐局表](runs/route4/p0/safety/paired.csv)与[追击逐局表](runs/route4/chase_v2/paired.csv)随代码提供。另取这两个目录中各版本子目录下的 JSON、`.states` 和回放。保留原目录结构。逐帧检查用 NPZ，索引页还需对应 HTML 和 PNG。只读文档可以直接看两份结果表。
- **局部 BC 材料**。以下路径相对 `runs/route4/chase_v2/`。实机比较需 `mlp.pt` 和 `gru.pt`。[拟合结果](runs/route4/chase_v2/fit.json)、[初始化复核](runs/route4/chase_v2/initializations.json)和[同批验证对照](runs/route4/chase_v2/same_validation.json)随代码提供。离线逐样本复查另取 `pickup_examples.json`、训练与验证 NPZ。重建数据还需原始高清示范、清单及 `demos/raw/`，详见[复核步骤](ROUTE4_CHASE.md)。

### 核对四个文件

以下为当前 guard 使用的 SHA-256。个人无需拿齐所有大文件，按所做实验选择对应两份。权重、数据集和整批回放单独共享，不上传公开仓库。

```text
3c20ea4759b0ff3805fb7bcd286369706ca52ea3f4234978a9bd5c3dd6d879b2  weights/trunk.torchscript
e197a99b2008c864ea7681418e46d0b27094db0f0e27074915ec925500ce6ae3  weights/prey.torchscript
34065f4caa4c9bb59002c48c3d88682759f406c62bb147e5b8d1a4cdc6a1347f  runs/route4/yolo_trial/finetune/weights/last.pt
c872de9c15ee194cd510b6b8db326c0c9381b71c5390586b0c78776cbe7cc8e9  runs/route4/hunt/prey_v1/weights/best.pt
```

在仓库根目录、课程 Python 环境中执行。以下检查不会启动游戏。

```bash
git status -sb
git rev-parse HEAD
sha256sum weights/trunk.torchscript weights/prey.torchscript
python scripts/check_day_entry.py
OMP_NUM_THREADS=1 python -m unittest discover -s tests -q
```

guard 基准曾通过模拟环境动作重复 1 和 8 的检查。含移动追击和背景过滤的本地工作区通过 207 项测试，跳过 1 项可选自创任务。模拟检查覆盖加载、跨局重置、制作、进食、封顶、转角上限、攻击节奏和目标选择，正式节奏下的实机生存仍要单独验证。

## 2. 每人具体怎么做

### A · 分开验证追击控制和避险控制

- [x] 固定 [PursuitDay](mc_rl/local_chase.py) 与两份权重，完成[原节奏、高频与精细瞄准](ROUTE4_AIM.md)三组对照。均使用重复 1，局部 BC 关闭。
- [x] 完成[边走边瞄与持续跟踪](ROUTE4_MOTION.md)。193702 旧片段中 27 次连续转向有 17 次会提出同时前进。H2M 和 H3 的实机结果单列，均未接入默认提交。
- [ ] 固定 H2M，单独对照背景过滤开关。跟踪先区分首击之前的目标选择和出手之后的持续追击。两项分开试。
- [ ] 给 B、C 留下专项采样窗口内每次决策前的原始画面、候选动作、避险原因、实际动作、游戏刻和生效转角。优先复核 193702 猪群交错、193704 工作台附近重复锁定。
- [ ] 等 B 的逐遭遇表确认问题。若已正确报警却绕不开，单开候选比较左右风险和回头代价。保留缺氧上浮、受伤和入夜保护。若判断不清台阶落差，先做停步复看，和转向策略分开测试。
- [ ] 给 C 基准与候选的提交号或快照、运行方法、测试记录和首次触发示例。保持 [submission.py](submission.py) 默认行为不变。

<details>
<summary>保留的独立回归项 · 树冠采木与岸边选址</summary>

- [ ] 保持 [guard](mc_rl/day_guard.py) 和 [submission.py](submission.py) 默认行为不变。以 guard 为父类，新建独立候选，建议名 `control_day_canopy`（待实现）。从 [TerrainDay.harvest](mc_rl/day_terrain.py) 提取树冠减跳、受阻水平清叶和近处树皮确认，初始化并按局重置相关记忆。不要连同绕行、换坑和采木延时一起继承。
- [ ] 在 [wood_runs.py](mc_rl/wood_runs.py) 注册源码指纹，在 [play.py](runs/route4/play.py) 注册全天版本、实例化入口和逐局字段。记录清叶、丛林木确认、减少跳跃各触发几次，首次触发在哪一刻。加测试覆盖无树冠、受阻、脚下支撑和跨局重置。
- [ ] 193503 地形版拿到三根木头时没有触发清叶。用这张图查减跳和近处树皮确认，193602 看是否卡在 4,000 刻，193509 检查原先能完成的链条。另找树叶挡路的片段测试清叶。给 C 测试命令、版本和触发前后片段。若条件没触发，标记为未验证。
- [ ] 水边单开实验。先看 193502、193510 的重复下挖和 193603 的横移，再区分开挖前选址、进水后脱困、封顶后仍掉血。每次只改其中一处，保持狩猎时间不变。保命与庇护得分分别记录。

</details>

### B · 先用画面判断问题出在识别还是动作

- [ ] 复核[棕色蘑菇和太阳误报](ROUTE4_MOTION.md)，在没用来定规则的新图上检查 [BackgroundGuard](mc_rl/prey_background.py) 的误删。特别看棕色动物、白羊贴天空、鸡和草地遮挡。补训练时按地图分组，同一朵蘑菇的连续画面先去重。
- [ ] 复看 193703 的[水岸循环](http://127.0.0.1:8776/#H2/193703/1520)，逐次区分前方有水、侧面有水和树木阻挡，再核对选中的绕行方向。
- [ ] 按[评测规范第 3.1 节](ROUTE4_EVAL.md)分水面、岩浆、断坡、洞口标注前进和下挖风险。包含未报警的正常画面和漏报候选，先独立判断路径，再对照控制器输出。193702 的沙地台阶、193603 的岸边下挖和疑似岩浆可作回归样例。
- [ ] 对每类写明误报、漏报、报警过晚及无法判断的数量。只有证据指向感知时才试分割或深度估计。若看对仍走错，把片段交给 A。
- [ ] 树干回归另看 guard 的 193503，对照 terrain 同图和 guard 的 193509。标明树干何时可见、被叶片或藤蔓挡住多少、是否框对、准星是否移到树干、挥砍后是否入包。
- [ ] 狩猎先看[猎物误检案例](ROUTE4_HUNT.md)和[进食实验](ROUTE4_EAT.md)里的狼、马及花草，再看全天 8 局因避让退出前的片段。注明是实际临水、疑似断坡、误判，还是证据不足。有框却追丢交给 A，确认误检或漏检才补标。
- [ ] 每条样例交出版本、地图、刻数、画面、人工判断、模型框和动作。旧 `.trace` 只记录选中目标等信息，缺少完整候选框时用相同权重重放已有帧，区分原始记录与离线重算。毛色过滤对颜色敏感，优先取原始 RGB，压缩后的回放只作辅助。抽帧缺失的部分标为未知。
- [ ] 保持当前接口 `candidates(pov, threshold)`。输入 512×512 RGB，输出归一化 `[中心横坐标, 中心纵坐标, 宽, 高, 置信度]` 列表，空画面返回 `[]`。树干阈值 0.10，猎物 0.16。对照过滤前后的框，检查 [GuardedPrey](mc_rl/prey_guard.py) 是否误删真猎物。
- [ ] 复核[向日葵误报](http://127.0.0.1:8776/#H1/193702/3108)和[牛前方的遮挡](http://127.0.0.1:8776/#H0/193703/1088)，分别记录检测错误和攻击路径受阻。
- [ ] 若要换权重，按地图划分训练和验证，保留未见测试图。交训练配置、预训练来源、旧新版同帧结果、误判图和新权重校验值。按[导出流程](ROUTE4_DAY.md)另存并验证 TorchScript。优先核对追击时是否换错动物、准星是否偏离、出手后有无掉落线索。保留无框片段供拾取分析，高频控制结论出来前不扩大 BC 训练。

### C · 把开发对照、正式节奏和消融分开

- [ ] 核对[移动与跟踪逐局表](runs/route4/aim/motion.csv)、[高频逐局表](runs/route4/aim/paired.csv)和[连续追击片段](runs/route4/aim/paired_windows.csv)。保留无框局，另报有框刻数和真正触发出手的局数。193702、193703、8207 均按已知开发图处理，复用局分表记录。
- [ ] 先复核 [12 图逐局表](runs/route4/p0/day_generalization/episodes.csv) 与 [地形逐局表](runs/route4/p0/terrain_study/episodes.csv)。后者共 19 条，含 4 条历史复用、12 条主试验新跑、3 条补测。另核对四图避险与六局追猎的两份逐局表。193501～193512、193601～193604、193701～193704 都已看过，193802～193804 已用于补采。
- [ ] 开跑前保存地图表、版本、权重、重复次数和失败处理方式。剔除正式图、示范图和用过的开发图。guard 与单项候选使用同一批地图和配置，记录各自实际出生点。保留死亡和超时，进程异常另记日志与补跑编号。
- [ ] 按[评测规范第 3 节](ROUTE4_EVAL.md)分开报告识别和绕行结果，追击组看全体有效局的获肉数和受伤。另列没有看到目标、动作没有改变和数据不足的情况。短测后再做独立全天回归。
- [ ] 单独在非正式开发图用提交入口和受限环境视图做实机检查。固定 TorchScript 和控制器，分别检查动作重复 1 和 8 的转向、持续挥砍、放置和跨局重置。现有 `play.py` 固定为 8 且用原始权重，需要独立测试入口。禁止改官方评测器来换种子。
- [ ] 实现独立的“关闭学习组件”版本。给同一控制器传两个返回空列表的检测器，树干仍保留原有 RGB 规则，猎物无框时沿用原搜索和退出流程。保持配方、避险、时间和庇护一致。用测试确认两网络加载和推理次数均为零，并写明无框导致的行为变化。若后来增加 BC，也要一并关闭。
- [ ] 交回逐局 CSV、按版本汇总表、至少一局成功与一局失败回放。首先比较包含死亡局的存活中位数和完赛数，再比较工具、获肉、封顶与目标规则触发情况。动作重复 1 和 8 分表。

## 3. 复现与看回放

**开发实机**　[树干 YOLO 说明](ROUTE4_YOLO.md)里有环境安装命令。[启动脚本](scripts/run_wood.sh)使用本机 `runs/route4/yolo_trial/env/bin/python` 和 Ultralytics 8.3.40。已有权重时无需重新训练。以下命令取一局已知成功案例。

```bash
sha256sum runs/route4/yolo_trial/finetune/weights/last.pt runs/route4/hunt/prey_v1/weights/best.pt
bash scripts/run_wood.sh control_day_guard 1 survive_day 193509
```

这里的 `1` 是并发数。已有同名 JSON 会核对指纹并复用，缺记录时才会实跑。指纹不符先检查代码和权重，换候选名和输出目录，不覆盖原记录。需要重新汇总时先备份原报告，按[全天测试](ROUTE4_GENERALIZATION.md)或[地形实验](ROUTE4_TERRAIN.md)的复现段操作。

**本机回放**　已有服务直接点下方链接。其他电脑需先取得对应文件，在项目根目录启动服务，用浏览器打开，避免编辑器把 HTML 当作源码。

```bash
python -m http.server 8774 --bind 127.0.0.1 --directory runs/route4/p0
# 追击对照在另一个终端启动
python -m http.server 8775 --bind 127.0.0.1 --directory runs/route4/chase_v2
# 高频与精细瞄准回放另开终端
python -m http.server 8776 --bind 127.0.0.1 --directory runs/route4/aim
```

| 看什么 | 回放 |
|---|---|
| 前段短测 | [四图避险](http://127.0.0.1:8774/safety/) · [六局局部 BC](http://127.0.0.1:8775/) · [六局高频与瞄准](http://127.0.0.1:8776/) · [九局移动与跟踪](http://127.0.0.1:8776/motion.html) |
| 全天成功、失败和统计 | [12 图索引](http://127.0.0.1:8774/day_generalization/) · [193509 完整链条](http://127.0.0.1:8774/control_day_guard/replays/survive_day_193509.html) · [193502 水边死亡](http://127.0.0.1:8774/control_day_guard/replays/survive_day_193502.html) |
| 树冠与水边改动 | [地形对照索引](http://127.0.0.1:8774/terrain_study/) · [193503 原版](http://127.0.0.1:8774/control_day_guard/replays/survive_day_193503.html) · [193503 地形版](http://127.0.0.1:8774/control_day_terrain/replays/survive_day_193503.html) · [193603 地形版死亡](http://127.0.0.1:8774/control_day_terrain/replays/survive_day_193603.html) |
| 分阶段诊断 | [采木](http://127.0.0.1:8774/wood_study/) · [工具](http://127.0.0.1:8774/chain_v6/) · [狩猎](http://127.0.0.1:8774/hunt_study/) · [进食](http://127.0.0.1:8774/eat_study/) · [庇护](http://127.0.0.1:8774/shelter_study/) · [首次整合](http://127.0.0.1:8774/day_study/) |

## 4. 什么时候合入和正式评测

1. A 交候选，B 交关键帧判断。C 先确认规则在已知场景确实触发。若没触发，补针对性测试，单次满分不能当改进证据。
2. C 在未见开发图完成对照。若目标技能有提升，且没有发现新增死亡或明显的其他技能回退，三人再评审合入。结果有冲突就保留 guard，列出还需验证的场景。
3. 冻结后由 C 按[评测规范第 5 节](ROUTE4_EVAL.md)整理正式十图的 Noop、Random Macro、Daytime Script、关闭学习组件和完整策略五组结果。白天脚本是独立基线。完整和消融版本分别调用 `evaluate(agent)`，不得用正式图选版本。正式入口不生成 HTML，另留实机回放并注明来源。
4. A 检查提交源码、相对路径加载、环境重置及合并报告。B 写数据来源、模型、训练曲线和失败案例。C 在干净环境复现，整理 JSON、逐局明细、消融和答辩图。全组按[方案第 5 节](runs/route4/PLAN.md)合并训练账本，按 README 第 5 节核对材料。

### 每次交接填写

```text
负责人 / 日期 / 分支 / 提交号与未提交改动
本轮唯一改动 / 权重 SHA-256 / 命令与环境 / 动作重复
地图清单 / 出生点 / 新跑或复用 / 有效局和异常局
规则触发时刻 / 第三根原木时刻 / 工具 / 攻击 / 获肉 / 有机会进食与实际进食
首次开挖位置 / 封顶时刻 / 存活刻数 / 完赛 / 框架死因与画面证据
结果路径 / 成功与失败回放 / 是否建议合入 / 下一位负责人
```

## 附录 · 早期实验索引

以下是不同版本和任务的历史成绩，不能拼成同一局的成功率。

| 实验 | 当时结果与记录 |
|---|---|
| 独立探索 | [脱困版](http://127.0.0.1:8774/control_v2/)在 7702～7707、7502～7507、7402～7403 分别通过 6/6、6/6、2/2。第一组距出生点 32 格中位用时 268 刻。保留[首版摔落](http://127.0.0.1:8774/first_attempt/)和[避险版超时](http://127.0.0.1:8774/ledge_guard/) |
| CNN 导航采木 | [7502～7507 同网络对照](http://127.0.0.1:8774/wood_comparison/)中采够 3 根由 2/6 到 4/6。改动是导航控制，不能当作关闭视觉的消融 |
| V6 采木和工具 | 8202～8213 [采木](ROUTE4_WOOD.md)达标 10/12、满分 9/12。[基础合成和工具](ROUTE4_CHAIN.md)独立开局各 10/12 满分 |
| 狩猎与进食 | 8205～8208 狩猎首轮 1/4 获肉，过滤狼后 8205 单独复测成功。进食任务 2/4 成功，单项的冲刺消耗策略未带入全天 |
| 独立庇护 | [V6 挖坑封顶](ROUTE4_SHELTER.md)开发图 4/4、回归图 2/2 满分。全天选址仍会失败 |

<details>
<summary>复核早期探索和 CNN 导航对照时使用的命令</summary>

需要旧版 `runs/route4/trunk.pt` 和对应实验文件。以下命令仅供追溯，缺失记录时可能启动游戏，报告脚本会重新生成汇总页。探索看 1,600 刻内距出生点是否达到 32 格。


```bash
bash runs/route4/run.sh control_v2 3 explore 7507 7402 7702 7703 7704 7705 7706 7707 7502 7503 7504 7505 7506 7403
python scripts/explore_report.py

bash runs/route4/run.sh prototype 3 wood 7402 7403 7502 7503 7504 7505 7506 7507
bash runs/route4/run.sh control_v3 3 wood 7402 7403 7502 7503 7504 7505 7506 7507
bash runs/route4/run.sh control_v3 1 craft 7403 7402
python scripts/wood_report.py
```

</details>
