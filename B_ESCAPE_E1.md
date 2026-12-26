# B 组 E1 陆地脱困交接

基线为 route4/ppo-integration 的 791ead56ae8ee9b918e88e52e7d688f427c620c5。本地独立分支为 route4/escape-b。原有 U2、A 的移动和任务调度、PPO 基础权重、C 地形模型与 W3 均未修改。尚未接入全天生存。

## 复现入口

WSL Ubuntu，课程 MineRL 0.4.4、Java 8、Python 3.8、PyTorch 2.4.1 CPU、Pillow 10.4，可离屏运行。复制原 mc 的显式依赖到独立环境后补装 C 的依赖，实际 NumPy 1.23.5，已通过加载与实机检查。先照 START_B.md 准备用于 A 和 C 的原始私有包。交付的 E1 模型不包含那些权重。私有包中需要保留的说明与许可证随交付目录提供。

以下命令从仓库根目录运行。采样输出须用空目录。每个 worker 独立创建游戏客户端和显示，逐臂 reset；本机用 CPU 推理。一个池内限制本发行版的 Java 总数，用 --workers 2 留出余量。池不会终止其他任务的客户端。

```bash
bash run_b.sh setup ../Route4_B_U2_C_PPO_1227.zip
bash run_b.sh check
bash run_b.sh train-check runs/train_check01
source scripts/water_env.sh
export MC_YOLO_DEVICE=cpu
python -m unittest tests.test_escape_walk
python -m scripts.train_escape runs/e1_train/s17 --seed 17 --updates 5
for s in 17 59 113; do
  python -m scripts.train_escape runs/e1_train/long$s --seed $s --updates 40
  python -m scripts.train_escape runs/e1_train/penalty$s --seed $s --updates 40 --collision-cost .8
done
```

对照使用实际实机起点和保存模型。试验批次 e1_dev01 对应 b1d9034 及 865bab3 的初版，后者增加无画面等待。以下命令可在当前快照重建 U2 对照及最新候选。对初版故障的精确复盘应在相应提交的单独工作树内使用保存的任务和该版脚本。开发期仅改变逃生层，查看过的种子不会重新用于盲测。

```bash
python -m scripts.escape_course plan runs/e1_dev01 --arms u2
python -m scripts.escape_pool runs/e1_dev01 --workers 2 --idle 40
A=runs/e1_train/long113/best.torchscript
B=runs/e1_train/penalty59/best.torchscript
for r in 2 3; do
  python -m scripts.escape_round runs/e1_dev0$r runs/e1_dev01 "$A" $r
  python -m scripts.escape_pool runs/e1_dev0$r --workers 2 --idle 40
done
python -m scripts.escape_round runs/e1_eval runs/e1_dev01 "$A" 4
python -m scripts.escape_round runs/e1_eval runs/e1_dev01 "$A" 4 --full
python -m scripts.escape_course plan runs/e1_eval --lanes brush --variants 0 2 --arms rule_forced ppo_forced --revision 4 --prefix 07 --model "$A"
python -m scripts.escape_field runs/e1_eval "$B" penalty
python -m scripts.escape_field runs/e1_eval "$A" valid
python -m scripts.escape_field runs/e1_eval "$B" penalty_valid
python -m scripts.escape_pool runs/e1_eval --workers 2 --idle 40
```

## 部署边界

```python
from mc_rl.escape_walk import EscapeWalk

# 在调用方完成 U2 的环境绑定，向包装器传入公开 AgentEnvView。
policy = EscapeWalk(base_u2, model=actor_path, forced=False, revision=4)
# 每局调用 base_u2.reset()、重新绑定视图并且调用 policy.reset()。
command = policy(obs, view)
decision = policy.trace
```

无模型为同架构规则臂。原 U2 对照完全不套包装器。forced=True 仅供诊断。每局至多触发一次，只允许在早期陆地探索等阶段启用。受伤、氧气不足或检测到危险时保留交回路径。最多接管 156 刻。局部开口判断依赖水平视角和 512 像素画面，入口要匹配课程视场角。碰撞后复查四向，默认动作是 9 刻前跳，含转向和检测的实际耗时更长。安全筛查沿用 RGB 的 GroundView，没有叠加 C。该模块本身不能保障悬崖安全。

* 策略输入为四个方向各七个公开特征，分别是视觉开阔度、新鲜度、近期受阻、上次方向、反向、访问历史与相对上升。坐标只用于相对位移与访问历史，绝对出口、场景参数、种子和地图几何不会进入模型。动作按 0、90、180、270 度编码。实际按键、提议、执行、否决和交回均在逐刻记录。
* 代理环境从随机参数训练，128 条并行轨迹，每次更新采样 16 步，共 2,048 次策略决策。GAE、裁剪 PPO、价值基线和熵正则。代理中的爬升、完成、碰撞、重复、回头、跌落与超时影响奖励。单独增加撞墙惩罚从 0.22 到 0.80，其他设置一致。探索采样与实际部署的贪心选择分开。早期长跑保存前五次、每五次和改进的检查点，后续每次更新保留网络、优化器、随机状态、种子和指标。检查点不含全量地图模拟器快照。代理验证固定 192 个样本，不能当实机成功率。
* 原 U2 可正常执行采木等完整任务。E1 接管期间只允许转向、移动与跳跃。实机记分从出生开始，240 刻含失败。干坑和沟槽必须落到平台高度，墙角和树丛须离开外围边界。自然图需要达到预注册的高度和水平距离。首次在区域外落地后保持 20 刻，无回陷、生命损失、缺氧或停滞才计成功。判分使用位姿与氧气代理，浅水中头部露出时仅靠氧气可能无法识别入水，需逐段回看。交回和稳定分开统计。
* 连续 8 个移动刻共移动不足 0.25 格计一次停滞，合并重叠窗口。无效动作比例是水平位移小于 0.03 格的移动刻占全部移动刻比例。反向切换按相邻移动按键换算世界航向，方向差不小于 135 度。累计转角取镜头水平角绝对值之和。安全否决和最近碰撞屏蔽分别统计。平地关注误接管，无出口关注有界退出，不计入可步行成功率。
* 受控地图 841xxx 用于开发，843xxx 用于验证，845xxx 用于留出，847xxx 为后备。种子驱动宽度、长度、视角与旋转，地基为固定平地。全部有解布局用独立栅格搜索检查通行，见 spec.json 中的 walk_check。自然图单列，来自 W3 既有公开观测中的干燥路径，重置后从地面重新出发。可达性证据是历史实走轨迹，不能证明任意朝向下都可直接到达。相关预注册数据见 scripts/escape_field.py。

## 失败复盘与消融

|改动|实机证据|结论|
|---|---|---|
|原始停滞触发|干坑 0 自动接管发生在 216 刻，强制接管也超时。沟槽 0 自动接管在 158 刻，228 刻稳定，强制接管为 60 刻|需要分别检查触发与选路|
|仅增加环视受困触发|干坑 0 提前到 32 刻接管，PPO 重复撞墙 10 次并超时|触发提前本身不够|
|再屏蔽刚刚受阻的方向|干坑 0 自动两臂均在 234 刻稳定，强制两臂仍失败|减少无效重试，仍绕远|
|再加入台阶顶面线索|干坑 0 自动两臂 108 刻，强制两臂 76 刻。干坑 2 有侧墙，三个方向开阔度同时约 0.83，两臂都走错|斜面遮挡下仍有同分歧义|
|保护正常采木|树丛 0 没接管，U2 获得原木，三臂均超时。强制接管两臂 58 刻走出|调度方决定何时中断采木|
|过早接管|沟槽 1 原版 104 刻，规则 161 刻，原 PPO 169 刻|局部受阻不一定影响原目标|
|增加撞墙惩罚|6 个开发起点两种权重各成功 4 个。树丛 2 从 197 降至 177，沟槽 1 从 169 降至 161|送独立验证复核|

开发集 12 个步行起点中原 U2 为 3/12，规则和长跑 113 均为 10/12。含超时均耗时分别为 203.3、138.7 和 139.3 刻，均全程满血。平均停滞从 0.33 增至 1.42，累计转角从 430 度增至 938 与 924 度。树丛 1 的 PPO 首帧像素相同但游戏光照字段为 11，其余两臂为 14。三臂严格配对排除此组后分别为 3/11、9/11、9/11。平地未接管，封闭坑第 32 刻接管、第 188 刻交回。以上数据不能作为盲测结论。

调度器曾因无画面启动超过限制打断两次验证。保留 log/interrupted_*，其中一局有 225 刻，另一局尚未操作。中断没有完整终局，按原配置补跑。在 log 中另保留无地面纹理的启动失败。后续只自动重试进入策略前的空画面，已观察到的超时与死亡不补跑。

## 选型与独立验证

4 个验证布局全部通过配对检查。U2 为 0/4，规则、长跑 113、加大碰撞惩罚的 59 均为 2/4，全部存活。后三组含超时均值均为 168.25 刻。长跑 113 每局停滞 1.0 次，平均无效移动 26.2%，平均转角 724 度。惩罚版 59 相应为 1.5 次、30.0%、881 度。选用长跑 113 第 36 次更新，累计 73,728 次策略决策，固定代理验证 133/192。共训练三组种子各两种奖励，另有一次短跑。各训练共 501,760 条有效决策，不等于实机刻数。

主候选相对路径为 runs/e1_train/long113/best.torchscript，SHA-256 为 4401666c5c73ae131cd7cbaa007cf1d35c6dca94ae989f3a39b1153d6db16922。训练状态为同目录的 36.pt。部署请显式传 revision=4。长沟槽验证时原权重在第 175 刻、半空中触发 motion_recovered，落地后仍未到安全区，最终超时，说明运动恢复不代表已经脱险。一个树丛布局三臂都未接管。开发与验证共 90 局完整记录，15,256 刻，18 个受控场景种子，实机 353 个 PPO 决策已复核。未发现 PPO 稳定优于同架构规则的依据。

```bash
A=runs/e1_train/long113/best.torchscript
python -m scripts.escape_course plan runs/e1_hold --group hold --arms u2 rule --revision 4 --prefix 10
python -m scripts.escape_course plan runs/e1_hold --group hold --arms ppo --revision 4 --prefix 10p --model "$A"
python -m scripts.escape_field runs/e1_hold "$A" field
python -m scripts.escape_pool runs/e1_hold --workers 2 --idle 45
python -m scripts.check_escape runs/e1_dev01 runs/e1_dev02 runs/e1_dev03 runs/e1_eval runs/e1_hold
python -m scripts.escape_report runs/escape runs/e1_dev01 runs/e1_dev02 runs/e1_dev03 runs/e1_eval runs/e1_hold --train runs/e1_train
python -m scripts.escape_tables runs/escape e1_eval
python -m scripts.escape_tables runs/escape e1_hold
python -m scripts.escape_landing runs
```

实机结果总览在 runs/index.html，逐刻回放在 runs/escape/index.html，完整决策保存在各局 trace.jsonl。图像每两刻一张，并保留首尾 PNG。分组文件名后缀 comparison，含严格与全量配对。episodes.csv 中 reused 表示复用已跑的精确对照，unique.csv 按真实对局去重。对照复用时保留原始日志与任务文件，并核对生成参数。开发期平地 U2 在 e1_dev02 完成后回链到 e1_dev01。独立验证不剔除死亡或超时。

## 冻结后的实机结果

运行 `python -m scripts.escape_course plan runs/e1_hold --group fresh --lanes corner brush trench --variants 2 --revision 4 --prefix 15 --model runs/e1_train/long113/best.torchscript` 生成额外复核，随后在同目录运行 escape_pool。三组新种子只用于检查高难度结果能否复现。

|批次|U2 稳定|规则稳定|PPO 稳定|含超时平均刻数，依次为 U2、规则、PPO|
|---|---|---|---|---|
|可步行留出，全部严格配对|0/12|8/12|9/12|240.0、147.5、140.2|
|高难新种子复核|0/3|1/3|1/3|240.0、203.0、203.0|
|自然起点，保留出生偏差|3/4|3/4|3/4|139.8、129.5、131.5|
|自然起点，严格匹配预注册姿态|3/3|3/3|3/3|106.3、92.7、95.3|

* 留出平地三臂均 95 刻，无误接管。封闭坑三臂均超时，两个候选各触发一次。独立留出中 PPO 相对 U2 为 9 胜 3 平 0 负，相对规则为 1 胜 11 平 0 负，胜负只看稳定成功。三臂全程 20 生命。PPO 平均停滞 1.08 次，规则 0.83 次，U2 0.67 次。PPO 转角 852 度，高于规则 770 度、U2 511 度。
* 留出困难墙角 2 首次动作分歧在第 115 刻，PPO 选择方向 1 并于第 153 刻达标，规则选择方向 3 后超时。新种子复核两者都在第 129 刻成功，额外优势未复现。新种子沟槽两者均超时，树丛均未触发。模型优势证据仍很弱。
* 自然迁移中桦林河岸 74 刻、山脊 94 刻，三臂轨迹一致，均未触发。沙坡 U2 151 刻，规则 110 刻，PPO 118 刻。树林平台目标 y=70，三臂实际 y=69，触发复核。两个候选在第 86 刻交回控制，随后退回低处，于第 133 刻降至 17 生命，U2 未掉血。保留这次伤害，不能用严格子集掩盖。此组并未增加死亡。实机启动可能上报同画面不同光照，核心字段和每一项差异保存在 CSV 和原始状态中。
* E1 整体含试验、开发、验证和盲测为 153 局完整实机、26,135 刻、39 个受控或自然种子。481 次带模型决策均由脚本载入实际权重重算核对。网页有复用 U2 和规则的配对行，须用 unique.csv 统计不重复实机局。启动失败和被中断片段保留在对应 log 目录，不当作已完成局。完整结果表为 runs/escape/e1_hold_comparison.csv。

**建议 A 暂不默认接入。** 可以单独验证有明确出口的干坑与墙角。交回前需识别真正落地、距离边缘与回落风险，避免把空中移动直接视作恢复。长沟槽、采木优先级和自然斜坡的安全退回仍需专门处理。
