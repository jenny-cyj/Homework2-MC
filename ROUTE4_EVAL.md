# 路线四评测规范

[分支与协作规范](ROUTE4_COLLAB.md) · [三人交接](ROUTE4_HANDOFF.md)

本规范供三人组内复现和写报告使用。开发图和实验次数是组内安排。正式口径以 [作业 README](README.md)、[任务定义](mc_rl/tasks.py) 和 [官方汇总代码](survive_day/scoring.py) 为准。

## 1. 先选对实验

| 谁跑 | 要回答的问题 | 怎么比 | 首要指标 |
|---|---|---|---|
| A | 能否走远并脱困 | 新版单测探索，旧图回归采木、合成和庇护 | 探索成功局数、最大水平距离 |
| B | YOLO 是否值得接入 | 同一批留出画面，同一标注标准，分别测 CNN 和 YOLO | 目标定位命中、无目标误报、推理耗时 |
| C | 视觉采木有没有帮助 | 同一版路线四开启和关闭视觉采木 | 先测采木，再测整局生存 |
| C | 换检测器能否砍到更多木头 | 只替换 `detect`，其余控制逻辑相同 | 采木成功局数、拿到第三根的时间 |
| C | 最终效果如何 | 冻结后评测三基线、消融版、完整版 | 十图存活中位数、完赛数，另列技能 |

## 2. 地图和版本在开跑前定好

- **回归图**用 7402、7403。已经看过结果，只用于检查改动有没有破坏旧功能。
- **首轮开发图**建议用 7502、7503、7504、7505、7506、7507。已排除 [高清示范清单](runs/teacher_v2/ready/manifest.json) 中的原始种子和官方种子。C 开跑前与全组核对其他采集和调参记录，发现重合就提前换图，并把最后名单写进实验目录。看过结果后不换图。用失败回放改过模型后，另选新图验证泛化。
- **正式图**由 [EVAL_SEEDS](survive_day/constants.py) 指定，当前为 11、23、47、83、149、211、307、401、503、607。只在版本冻结后评测，不用来选模型或调阈值。
- 每轮保存代码版本、未提交改动快照、权重 SHA-256、模型配置、随机种子、环境和命令。换代码或权重就换输出目录。地图种子由评测程序设置，不能传给策略。记录实际出生点，同图可能出生在不同位置。
- 开发实机沿用 512×512、`action_repeat=8`。正式评测用 `action_repeat=1`，路线四声明 `pov_size=512`。两种结果分表。全程只用标准观测与自身记忆，禁用奖励、实体、方块网格和准星射线。Mock 只用于检查接口。

## 3. 当前全天版的评测顺序

1. 以 `control_day_guard` 为基准，在开发图核验提交入口和动作节奏，检查跨局重置。
2. 按[交接文档](ROUTE4_HANDOFF.md)单独测试树冠采木，先核对触发情况，再做未见开发图同图对照。历史 CNN、YOLO 和 V6 单项实验只用于追溯。
3. C 另建消融版本，禁用树干与猎物两个网络，保留已有 RGB 规则和控制器。检查网络调用次数为零，说明无猎物框时的行为。若新增学习组件也一起关闭。单独关树干或更换检测器的对照可用于定位原因。
4. 冻结后按第 5 节做正式测试。若两组存活中位数都接近上限，如实说明，另报工具、庇护、进食等技能。

## 4. 每局怎么算

| 任务 | 成功条件 | 同时记录 |
|---|---|---|
| 探索 | 1,600 刻内到出生点的最大水平直线距离 ≥ 32 格 | 距离 8、16、32 的首次时间。局末生命 ≥ 18 且已到 8 格才得 `unhurt` |
| 采木 | 2,400 刻内累计收集 ≥ 3 根原木 | 首根、第三根、第五根时间，累计根数、挥砍宏动作次数。5 根才满链 |
| 合成、工具、庇护 | 分别看放下工作台、合成木镐、封住头顶 | 分别报告任务 `success` 和 `full_chain` |
| 正式生存 | 读取官方 `completed_day`，达到 23,800 刻且仍存活 | 全部十局的 `median_survival_steps`、`completed_day_count`。另列 `survived_day_count`，两者可能不同 |

- 用游戏刻统计达成时间。宏动作决策次数和现实耗时另列。采木读 `milestones.log3`，不要拿整局结束时间代替。例见 [7402 原始记录](runs/route4/prototype/wood_7402.json)，第三根在 952 刻，拿到第五根才于 1,288 刻结束。
- 报“成功数 / 有效局数”，附计划局数。没有达成的时间留空，成功用时中位数注明样本数。正式生存中位数包含死亡局。差一局先看出生点和失败原因，避免凭小样本宣称稳定提升。
- 视觉离线比较时，两版都取一个最终目标中心，用同一批复核过的框和相同容差。分别列出有树画面命中数、选错数、漏检数和无树画面误报数。记录阈值、设备和单帧耗时。YOLO 的框检测指标可另列。
- 死亡、超时、原地打转都算有效结果。环境崩溃、断连或日志损坏保留原记录并标记中断，同配置同图补跑。策略异常单列为缺陷，修复后另开版本。缺局时注明缺几局，不能挑最好的一次或当成完整十图。

## 5. 正式生存评测

在项目根目录执行，先准备 Java 8、显示环境和依赖。以下命令会启动真实游戏，留到版本冻结后使用。示例目录 `final_v1` 每轮更换。

三基线用作业 CLI，显式指定动作重复，避免沿用 CLI 默认值 8。

```bash
mkdir -p runs/route4/final_v1
for name in noop random_macro daytime; do
  xvfb-run -a python scripts/mcrl.py eval --agent "$name" --workers 2 \
    --action-repeat 1 --run "runs/route4/final_v1/$name" \
    --out "runs/route4/final_v1/$name.json" || break
done
```

完整版用当前 `submission.py` 和两份 TorchScript 权重。消融版由 C 提供独立的 agent，用同一个 [evaluate](survive_day/eval.py) 入口运行，另存 `ablation.json`。保留提交入口默认的完整版。

```bash
mkdir -p runs/route4/final_v1
xvfb-run -a python - <<'PY'
from submission import agent
from survive_day.eval import evaluate, write_report
write_report(evaluate(agent), "runs/route4/final_v1/policy.json")
PY
```

检查五组各有十个不重复的规定种子。官方入口不生成回放、技能轨迹或死因。用另存的实机回放佐证技能，标明对应版本和局次。没有证据的死因记为未知。原始报告保留不改。

## 6. 交回什么

开发实验建议放在 `runs/route4/p0/<版本>/<任务>_<种子>/`。每局留 JSON、日志和回放，附复现命令。C 汇总时每次尝试一行，用下列字段起表。正式报告没有的字段留空。

```csv
version,variant,task,seed,attempt,status,spawn_x,spawn_y,spawn_z,action_repeat,success,full_chain,survival_steps,completed_day,max_dist,log1_tick,log3_tick,log5_tick,logs,chop_count,death_cause,replay,notes
```

A 查移动与动作失败，B 查漏检和误报，C 查统计与开关。共享时附原始文件，Git 默认忽略 `runs/`。交付清单见 [三人交接文档](ROUTE4_HANDOFF.md)。
