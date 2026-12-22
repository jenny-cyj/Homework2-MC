# 路线四 B 组 · V2 追猎避险

[实验代码](mc_rl/day_navigation.py) · [逐帧复测](runs/route4/b_review/lookdown/nav_results/index.html) · [复测统计](runs/route4/b_review/lookdown/nav_results/scores.csv) · [单步记录](runs/route4/b_review/lookdown/nav_results/events.csv) · [旧画面检查](runs/route4/b_review/lookdown/nav_results/historical.csv)

**使用范围**　V2 继承 V1 的三次低头复看，新增逻辑只在狩猎阶段生效。默认的 `control_day_guard`、提交入口和权重没有改动。只使用标准画面、自身状态和动作记忆。

## 改了什么

- **起跳前检查。** 用上一段实际位移、近期跳跃移动距离和俯仰角估算落脚区域。约 1.65～2.55 格是平地近似值。平视时只对近处可疑水色追加低头，已有 V1 复看时共用画面。窄小水坑还会检查低头拾取时的正前方。发现岩浆就转向，断坡继续沿用 V1 检查。低头确认后会重新决策。
- **在水里找岸。** 分清陆地、岸边和疑似入水。连续脚边水色配合高度下降、低海拔、前进受阻或空气变化判断入水。缺氧时原有应急动作优先。入水后暂停追猎，比较不同方向，优先朝有陆地的方向跳。靠近岸边时还要核对是否已经升高并站稳，防止面前一片草地、脚下还泡在水里。
- **卡住后换方向。** 连续 4 次同向避险转弯、两轮反向折返且位移不足 1 格，或 80 刻内反复移动仍在 2 格内，都可以触发。正常搜索、瞄准和找路环视单独处理。沿用附近刚观察到的方向，比较 6 个大方向，再考虑左右 15° 的开口。实际迈步前复查水面、岩浆和疑似断坡。走不通就换方向，参考最近走过的干地。连续两次在同一处陆地找不到出路时，结束狩猎并交还选址流程。

## 实机复测

本轮共完成 9 局短测，含早期版本 6 局和最终代码 3 局。下表仅统计最终代码。另有两次进程中断，未完成的局已排除。默认入口的动作重复 1 和 8 检查通过，全库 258 项中 257 项通过、1 项跳过，包含本次 30 项专项测试。

| 开局 | 第一次动作不同 | 结果 | 离接管点最远 |
|---|---|---|---:|
| 193506 浅水 | 第 200 刻，V1 建议右转 15°，V2 右转 60° 找岸 | 第 192 刻接管，第 304 刻站上沙岸 | 9.57 格 |
| 193604 沼泽 | 第 64 刻，V1 建议右转，V2 继续向岸边跳 | 第 88 刻站上草地，随后继续探索 | 24.53 格 |
| 193506 沿岸 | 44 次决策均一致 | 未触发独立落脚复看或脱困 | 23.04 格 |

- 193506 从高度 62 的[水面](runs/route4/b_review/lookdown/nav_d/v2/wade_193506/264.png)朝沙地连续向前跳 4 次。第 296 刻暂停核对高度，第 304 刻[已在岸边](runs/route4/b_review/lookdown/nav_d/v2/wade_193506/304.png)，高度 63。
- 193604 从高度 62 起步，连续向前跳 4 次。[第 88 刻](runs/route4/b_review/lookdown/nav_d/v2/hunt_193604/88.png)高度 64，能看到前方草地和村庄。
- 三局均无损血、无获肉，最低空气值 300。当前实现重放接管后的 28、44、44 个动作全部一致。[重放核对表](runs/route4/b_review/lookdown/nav_results/recheck.csv)
- 两次上岸都有画面和高度记录支持，仍不能据此估计总体上岸成功率。最后三局没有复现起跳前的小水坑，也没有触发原地转圈脱困。对应证据见早期实机、历史画面与专项测试。建议暂留实验版。

## 迭代记录

[第一轮](runs/route4/b_review/lookdown/nav_pilot_report/index.html)在沼泽草块上识别出了原地转圈，前进 1.72 格后停下。游戏在切图时中断。由此修正了移动后仍使用旧位置路线评分的问题。

[第二轮 5 局](runs/route4/b_review/lookdown/nav_review_b/index.html)覆盖 193506 浅水、沿岸、模拟拾取，193604 沼泽及 193504 狩猎。5 局接管后均未掉血，也没有获肉。

- 193506 浅水开局第 176 刻接管。氧气仍满。第 248 刻[朝沙岸游](runs/route4/b_review/lookdown/nav_b/v2/wade_193506/248.png)，第 280 刻[回到陆地](runs/route4/b_review/lookdown/nav_b/v2/wade_193506/280.png)。193504 第 216 刻发现移动受阻，执行了两次脱困步行，[第 288 刻](runs/route4/b_review/lookdown/nav_b/v2/hunt_193504/288.png)已离开原位置 3.19 格。接管后的这两局和拾取局，用当前代码重放动作全部一致。
- 193604 第 80 刻曾短暂踏上草块，下一跳又进入浅水。第 104 刻面前是草地，高度仍为 62，早期版本提前判为上岸。修正版重放到第 80 刻先停一步确认。
- 193506 沿岸旧版在同一位置重复低头。共享画面时曾把低头画面上沿的蓝天当成水。修正取样范围后，[第 80 刻](runs/route4/b_review/lookdown/nav_b/v2/beach_193506/80.png)草地上继续前进，到第 176 刻才与旧版第一次动作不同。[第二轮重放明细](runs/route4/b_review/lookdown/nav_review_b/recheck.csv)

## 回放和实机怎么区分

[上轮 13 局](ROUTE4_SHORE_TRIAL.md)得到 580 帧狩猎输入。逐帧给定当时已执行的动作，检查新增落脚规则。196 次向前跳中，初版有 19 次会请求额外观察，调整后是 3 次。32 次步行有 1 次请求额外观察。包含一个已经疑似在水里的画面，此时实机可能优先找岸。这个统计只说明触发范围，不能当成救回次数、识别准确率或实际耗时。

- [追牛第 480 刻](runs/route4/b_review/lookdown/water_final/after/beach_193506/480.png)和[捡东西第 208 刻](runs/route4/b_review/lookdown/water_fixture/challenge/before/pickup_193506/208.png)原本都会直接向前，新规则先低头。[沿草岸前进第 288 刻](runs/route4/b_review/lookdown/water_check/before/beach_193506/288.png)保持原动作。
- 实机由 V2 控制，V1 在同样的画面上给出建议，到首次动作不同后立即停止。没有用改变方向后的画面推算 V1 后果。复测都是已知开发图，不同开局出生点和动物分布会变化。不能由此推断全天生存率。
- 模拟拾取与浅水专项的引导动作单列。浅水专项在开发图上用固定动作走向水边，达到高度、位置、空气或时间条件即交接。控制器没有接收水域标签或地图信息。自然狩猎和沿岸开局从第 0 刻开始。一般最多 352 刻，带引导的开局至少预留 224 刻观察时间，遇到选址、游戏结束等提前停止。
- 每次实机保存逐帧原图、控制器源码、运行计划和权重哈希。各轮快照分开汇总。重放仅用于核对首次分歧，对空背包狩猎段从记录重建位置、朝向等状态，首次分歧后停止。

## 复现

```bash
source scripts/activate.sh
source runs/bc_plus/env.sh
export OMP_NUM_THREADS=1
python -B -m scripts.shore_trial v2 --run nav_repeat
python -B -m scripts.navigation_report --run nav_repeat --out nav_repeat_review --recheck
python -B -m unittest discover -s tests -q
python -B scripts/check_day_entry.py
```

使用新的运行目录名。只跑专项可在实机命令后附加 `--only wade_193506 hunt_193604 beach_193506`。在本机已有旧资料时，统计命令加 `--history` 可以重建 580 帧检查表。

[实机脚本](scripts/shore_trial.py) · [分析脚本](scripts/navigation_report.py) · [专项测试](tests/test_day_navigation.py) · [回归结果](runs/route4/b_review/lookdown/nav_results/test_complete.log) · [默认入口检查](runs/route4/b_review/lookdown/nav_results/entry.log)
