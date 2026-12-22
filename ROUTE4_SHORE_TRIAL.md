# 路线四 B 组 · 追猎避水实机复测

**建议继续保留为实验选项。** 新转向能减少部分岸边折返，低头拦截也能让角色停下追击，但在起跳前仍可能漏看小水坑。遇到四周都有水的画面，左右来回转也可能变成原地转一整圈。本轮在 3 张已知开发图完成 13 局短测，另有 2 段中断记录。没有修改默认控制器。

[逐帧对照页](runs/route4/b_review/lookdown/water_check/index.html) · [逐局数据](runs/route4/b_review/lookdown/water_check/scores.csv) · [拦截后 80 刻](runs/route4/b_review/lookdown/water_check/events.csv) · [低头前进的两项水面检查](runs/route4/b_review/lookdown/water_check/signals.csv) · [附加专项](runs/route4/b_review/lookdown/water_check/challenge.csv)

## 三个关键片段

1. **追牛时晚了一步。** 193506 岸边开局，[第 480 刻](runs/route4/b_review/lookdown/water_final/after/beach_193506/480.png)低头 30°，路径中央蓝色占 15.11%，已超过 11% 门槛，但较宽区域只占 8.30%，未超过 18%。两版都向前跳。[第 488 刻](runs/route4/b_review/lookdown/water_final/after/beach_193506/488.png)较宽区域升至 40.72%，旧版建议继续前进，实机补丁版左转。角色仍在空中，脚下高度从 64.02 降到 62，[画面](runs/route4/b_review/lookdown/water_final/after/beach_193506/504.png)与落入浅水相符。[第 528 刻](runs/route4/b_review/lookdown/water_final/after/beach_193506/528.png)已离开转弯点 2 格以上，重新锁定目标。未掉血。没有直接记录脚下方块，不能据此认定完全避开了水。
2. **小水坑有时两项都漏看。** 193506 模拟拾取的补丁前局，[第 208 刻](runs/route4/b_review/lookdown/water_fixture/challenge/before/pickup_193506/208.png)朝斜前方的浅坑迈步。宽区和路径中央的蓝色分别只有 5.37%、7.16%，两版都放行。[第 216 刻](runs/route4/b_review/lookdown/water_fixture/challenge/before/pickup_193506/216.png)两项都报警，但正在转头，已经没有前进指令可拦。[第 224 刻](runs/route4/b_review/lookdown/water_fixture/challenge/before/pickup_193506/224.png)高度从 63 降至 62，画面显示水面紧贴脚边。两版全程建议一致。
3. **能拦住前进，仍然可能走不出去。** 模拟拾取的补丁后局，[第 192 刻](runs/route4/b_review/lookdown/water_fixture/challenge/after/pickup_193506/192.png)低头 30° 看到河面，补丁将前进改为左转，接着抬头又左转 5 次。角色只挪了约 0.25 格，转满 360°，第 248 刻放弃狩猎、开始选址。[第 224 刻](runs/route4/b_review/lookdown/water_fixture/challenge/after/pickup_193506/224.png)中央还有草地，旁边的水仍触发了平视拦截。需要核对实际可通过的宽度。

## 低头拦截对照

这里的补丁前后都使用新转向，区别仅在低头追猎或拾取时能否拦截前进。两版都关闭 V1 额外的三次低头。每行各跑两局，数字按补丁前 / 补丁后排列。

| 开局 | 低头前进意图 | 实际新增拦截 | 平视避水转向 | 左右折返 | 原地避水转圈 | 累计损血 |
|---|---:|---:|---:|---:|---:|---:|
| 193506 狩猎 | 0 / 8 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 193604 狩猎 | 0 / 0 | 0 / 0 | 6 / 6 | 0 / 0 | 1 / 1 | 0 / 0 |
| 193504 狩猎 | 0 / 0 | 0 / 0 | 6 / 7 | 1 / 0 | 0 / 0 | 2 / 0 |
| 193506 岸边 | 4 / 8 | 0 / 1 | 8 / 1 | 0 / 0 | 0 / 0 | 0 / 0 |

8 局仅 1 局出现动作分歧。20 次低头前进意图全部来自 193506，其中 17 次两项水面检查都没报，2 次只有路径报，1 次两项都报。另一个只有路径报警的例子是[沿草岸前进](runs/route4/b_review/lookdown/water_check/before/beach_193506/288.png)，向前 1.73 格后高度仍是 63。直接放宽所有前进动作的门槛可能增加误拦。8 局均未获肉，最低空气值均为 300，空气正常仍可能踩进浅水。

## 单独检查平视转向

增加 3 局原版固定右转，与上表“补丁前”的相同开局比较，双方都没有低头拦截。原版实机局也让新转向同时看图，直到第一次动作分歧。

| 地图 | 原版固定右转 | 仅新转向 |
|---|---|---|
| 193506 岸边 | 折返 5 次，第 288 刻结束，首次遇水后 80 刻未离开 2 格 | 折返 0 次，首次遇水后 40 刻离开 2 格，第 640 刻仍在狩猎 |
| 193504 树冠 | 折返 2 次，第 160 刻结束 | 折返 1 次，掉 2 点血，第 344 刻到结束基本没挪位置 |
| 193604 水边 | 原地向右转一圈，第 104 刻结束 | 原地向左转一圈，第 104 刻结束 |

193506 上可以直接看到转向规则的作用。两版第 192 刻都向右避水。[第 200 刻](runs/route4/b_review/lookdown/water_fixture/challenge/guard/beach_193506/200.png)前方是大片沙地，原版又左转回到水边，新版在同一帧建议向前跳。新转向实机局第一次平视避水在第 360 刻，所走路线不同。193504 则是[第 368 刻避水左转](runs/route4/b_review/lookdown/water_check/before/hunt_193504/368.png)、[第 376 刻防跌落右转](runs/route4/b_review/lookdown/water_check/before/hunt_193504/376.png)、第 384 刻再次避水左转。在高处，少几次折返也不保证能走出去。

## 补充证据及限制

- [两段中断记录](runs/route4/b_review/lookdown/water_check/interrupted.csv)分别保留至 584 和 424 刻，单列。[第一段第 512 刻](runs/route4/b_review/lookdown/water_check/after/hunt_193506/512.png)实机低头拾取时，补丁把前进改为左转。随后观察 72 刻，[第 568 刻](runs/route4/b_review/lookdown/water_check/after/hunt_193506/568.png)已离开 2 格且重新锁定目标。第二段没触发。附加专项另有一次启动时退出，未产生决策。不把这些片段计入完整局。
- [历史回放复查](runs/route4/b_review/lookdown/water_check/archive.csv)只按当时的画面和已执行的低头前进动作检查两项信号。11 张开发图 135 帧中，11 帧两项都报，10 帧集中在 [8208 同一片水面](runs/route4/b_review/lookdown/water_check/archived/eat_8208_2056.png)，有些已经在水里。[8205 这一帧](runs/route4/b_review/lookdown/water_check/archived/hunt_guard_8205_5632.png)水在侧面，无法确认前进会不会下水。不能把 11 帧算作 11 次成功避险，也无法据此计算识别准确率。
- 每局两版看同一组标准观测，实际只由一版操作，首次动作不同后就停止另一版的预测。后续结果只属于实际执行的一版。地图相同也不保证出生点、动物位置相同。看见目标不保证是同一只。所有实验都使用已知开发图，未测试全天生存或正式评测图。

## 复现和统计

基准 `b18cfb8`。固定 512×512 观测、动作重复 8，使用相同的树干和猎物 TorchScript 权重。补丁前快照取自本机 `runs/route4/b_review/lookdown/shore1/shore/day_lookdown.py`，脚本校验其哈希。每局从空背包狩猎开始，普通狩猎先环视，岸边开局推迟前 16 次决策的猎物搜索。到 640 刻后不再发新动作，最后一次攻击可能跨过时限。转入选址或游戏结束时提前停止。这些都是按预设条件结束的短测。

模拟拾取额外跑两局，在 193506 沿起始朝向接近沙滩，低头 30°，模拟刚出手并准备捡东西的记忆。没有注入图像、目标框或强制触发避水。交回控制器后最多观察约 112 刻。两局接管位置的横坐标为 3.5 和 6.5，不能当作完全相同的路线。

左右折返沿用原口径，避险转向后立即反向回到原朝向 3° 内，紧接着再次避险。原地避水转圈要求 80 刻内 6 次同向 60° 避水，允许中间抬头，每次转完距离起点都不足 2 格，不含正常环视。离开 2 格只代表水平位移。受伤按相邻动作前后的血量减少累计，不扣除恢复。动作级采样可能遗漏中间变化。

[运行脚本](scripts/shore_trial.py) · [统计脚本](scripts/shore_results.py) · [统计测试](tests/test_shore_results.py) · [全库测试](runs/route4/b_review/lookdown/water_check/regression.log) · [入口检查](runs/route4/b_review/lookdown/water_check/entry.log)

```bash
source scripts/activate.sh
source runs/bc_plus/env.sh
export OMP_NUM_THREADS=1
# 从已有实机记录重建本页所链接的统计
python -B -m scripts.shore_results --run water_check --archive-only
python -B -m scripts.shore_results --run water_check --after water_final --interrupted water_check water_retry --challenge water_fixture

# 如需重新启动游戏，用未占用的目录名，逐条运行
python -B -m scripts.shore_trial before --run repeat_water
python -B -m scripts.shore_trial after --run repeat_water
python -B -m scripts.shore_trial challenge --run repeat_water
python -B -m scripts.shore_results --run repeat_water --challenge repeat_water
```

全库测试 228 项，227 项通过、1 项跳过。默认入口的动作重复 1 和 8 模拟检查均通过。

## 给组长

B 优先补标起跳前一帧、普通平地前进和有小水坑的侧岸，验证只在向前跳前增加近处检查的收益与误拦。A 检查连续避水转弯和断坡避险的冲突，并区分站在岸上和已经在浅水里的情况。C 同时记录入水迹象、离开岸边用时、折返、原地转圈、放弃狩猎、受伤与获肉。现有证据足够定位失败点，尚不足以把新规则设为默认或启动新模型训练。
