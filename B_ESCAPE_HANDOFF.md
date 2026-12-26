# Route 4 · B 组实机交接

基于 route4/ppo-integration 的 791ead56ae8ee9b918e88e52e7d688f427c620c5，独立分支 route4/escape-b。没有修改默认控制器、原模型、水域模块或全天任务入口。A 负责合并和全天回归。

## 给 A 的建议

先在已经判明步行无解的干坑试接 E3、E4 同框架规则。E1 只开放受控干地，E2 可做洞穴候选。E5 不启用自动接管。本轮没有充分证据说明某个 PPO 可以稳定替换同框架规则。

|专项与计分范围|原 U2|同框架规则|PPO|关键限制|
|---|---|---|---|---|
|E1 可步行受控留出|0/12|8/12|9/12|另外三个高难布局两种候选均为 1/3。自然树林仍有掉血|
|E2 可步行洞穴留出|0/6|4/6|5/6|假亮口三臂都超时，PPO 平均转角约 3,740°|
|E3 徒步无解的留出坑洞|0/6|6/6|6/6|规则 93.2 刻，PPO 95.7 刻，含失败预算|
|E4 两类垫高与单格缺口留出|0/3|3/3|3/3|两种候选均为 73.3 刻。单块不足时仍消耗材料|
|E5 有出口且三臂均受击的留出|0/3|2/3|1/3|只统计实际受击配对，未接触、无出口、关怪另列|

包括开发、验证、复核和留出，去重后共 355 局完整实机、57,964 刻，存活 355 局。完成任务与存活分开统计。载入实际 TorchScript 重新计算了 741 次模型决策。精简包内 REUSE.json 列出 19 条复用参照。解压后按本包源码里的记录核对场景、结果和轨迹哈希，避免把普通副本再次计数。指标按独立批次给出，重复同图不增加留出分母。地图生成参数只供造场和打分。训练在专项代理环境中完成，使用真实 Minecraft 检验冻结策略。E2 到 E5 的主体为人工构造的可重复场景，不能据此外推自然地图。E1 自然迁移补测单列，新增河岸两图三臂均 2/2，候选平均比 U2 慢 6 刻。

C 地形测试另外计数。水、岩浆、木头、煤矿的 12 局受控回归通过。五个自然起点 15 局，三臂动作完全相同。岩沟第 67 和 137 刻均掉血，建议 C 先复查第 48 和 123 刻的判断。另有 E5 七局先导观察，不并入 355 局。

## 对接与复现

|任务|独立入口|revision|权重路径，相对项目根目录|
|---|---|---|---|
|E1|mc_rl.escape_walk.EscapeWalk|4|runs/e1_train/long113/best.torchscript|
|E2|mc_rl.escape_special.Special|1|runs/e2_train/long113/best.torchscript|
|E3|mc_rl.escape_special.Special|1|runs/e3_train/effort17/best.torchscript|
|E4|mc_rl.escape_special.Special|2|runs/e4_train/long59/best.torchscript|
|E5|mc_rl.escape_special.Special|1|runs/e5_train/long17/best.torchscript|

显式传入对应模型与 revision，模型留空选择同框架规则。E1 的 5、6，E2 的 2，E5 的 2、3 仅用于消融。每局重新设置基础控制器与包装器，先确定任务类型，再调用对应模块。按 START_B.md 安装课程依赖和 A 的原始私有模型包。基准、全量代码版本、训练种子、优化器状态、实际命令与限制分见 VERSION.txt、B_ESCAPE_E1.md、B_ESCAPE_BANK.md、B_ESCAPE_SPECIALS.md 和 B_TERRAIN_VALIDATION.md。可通过以下命令复核。

```bash
python -m unittest tests.test_escape_walk tests.test_escape_special tests.test_escape_pool
python -m scripts.check_escape runs/e1_dev01 runs/e1_dev02 runs/e1_dev03 runs/e1_eval runs/e1_hold
python -m scripts.check_escape runs/e1_bank runs/e1_guard
for stage in e2 e3 e4; do python -m scripts.check_escape runs/${stage}_dev runs/${stage}_hold; done
python -m scripts.check_escape runs/e5_dev runs/e5_hold runs/e5_shift
```

## 交付与回放

完整目录直接打开 [总览](runs/index.html)。整份 runs 目录保留相对路径，才能离线显示图像。E1–E5 每刻有轨迹，每两刻采一张图，另存首尾，奇数刻显示相邻采样帧。对比页支持同步播放、拖动、切换实验臂、筛选失败和跳转事件。需要 HTTP 时从交付目录运行 `python -m http.server 8871 --bind 127.0.0.1 --directory runs`。已启动时无需重复开服务。

* [E1 墙角方向分歧](runs/escape/index.html#scene=e1_hold%2Fhold%2Fcorner%2F2&left=rule&right=ppo&t=115) 和 [树林平台落差](runs/bank_view/index.html#scene=e1_guard%2Fbank_guard%2Fleaf_shelf%2F0&left=rule&right=ppo&t=163)
* [E2 假亮口](runs/e2_view/index.html#scene=e2_hold%2Fhold%2Flure%2F0&left=rule&right=ppo&t=109) 和 [E3 旧版挖石壁](runs/e3_view/index.html#scene=e3_dev%2Finitial%2Fedge%2F0&left=rule&right=ppo&t=153)
* [E4 放置请求丢失](runs/e4_view/index.html#scene=e4_hold%2Ffault%2Ftower%2F1&left=rule&right=ppo&t=16) 和 [E5 交回后再受击](runs/e5_view/index.html#scene=e5_dev%2Fdev%2Fhole%2F0&left=rule&right=ppo&t=58)
* [C 岩沟](runs/terrain.html#scene=c_natural01%2Fdrop&t=48) 和 [E5 受击先导观察](runs/e5_pilot/index.html)

Route4_B_candidates.zip 是供 A 接入的精简包，含 source.zip、相对基准的 B.patch、训练文件、指标、场景定义、逐刻轨迹和校验清单。解开 source.zip 取得 project，将精简包里的 runs 放在 project 下即可读取权重。原始图片和完整网页在交付目录的 runs 下。阶段归档以对应 SHA256SUMS 指向的版本为准，E1 以 2d8a790c 为正式批次。第三方原模型继续使用 A 的私有包，新增代码和数据仅在本机交付。
