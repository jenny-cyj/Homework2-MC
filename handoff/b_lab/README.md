# B 组候选 · 狼的攻击前复核与独立避险

此目录基于 U3-C c5e8a03。默认提交入口、PPO 权重、V5.1 和调度器保持原样。独立使用时，建议先只启用狼复核。完整避险仍在验证。

## 快速接入

在 WSL 的 mc 环境中，设置 B_ROOT 为已经构建并包含 vision_b 和 weights 的 U3-C V5.1 运行包绝对路径，B_OUT 为新的结果目录。让当前目录和 B_ROOT 可从 Python 导入。在本目录运行。

```bash
export B_ROOT="$HOME/b_fixed51/control"
export B_OUT="$HOME/b_threat_lab/results"
export PYTHONPATH="$PWD:$B_ROOT${PYTHONPATH:+:$PYTHONPATH}"
bash env.sh candidate.py
bash env.sh test_gate.py
```

```python
from submission import agent
from candidate import candidate, attach
from survive_day.eval import evaluate

gate = candidate()
try:
    with open("threat.jsonl", "x") as trace, attach(agent, gate, trace):
        result = evaluate(agent, seeds=(83,))
finally:
    agent.close()
```

只在完成 V5.1 初始化之后接入。旧版 coalLongB 需要在 PYTHONPATH 加入原有 V5.1 工具目录，沿用原先的 enable_day 和 unified_review.session。仅对单个 agent 生效，离开上下文后恢复原有调度函数。门控只读取官方观测和自身控制状态。

- 狼复核在 hunt 请求攻击时运行。候选框需与准星相交，额外 CNN 评分至少 0.94，原分类器狼概率至少 0.06，还要满足尺寸、颜色和猎物概率检查。触发后对相近方向保留最多 6 刻保护。狼路过不主动引发逃跑。空白画面和优先恢复阶段也有停手保护。
- wolf_blend.npz 为本组训练的 24 像素二分类头，SHA-256 为 1cf916f940a6c7a85b770a8e2205833a601fab1cbea01f7c4511469016550b61。94 个旧狼候选和 426 个其他候选来自单物种场景。背景替换后共有 2,348 个训练输入。仅用于试验。
- 旧过滤器在狼场景放过 6 次请求，角色受伤 3 次。新候选实机重跑时第一次狼分数为 0.988，6 次请求全部拦截，角色保持满血。羊对照 6 次均放行。每个场景仅一局，每次有位置随机性。开发回放中另一段贴脸狼仍漏检。67 次历史猎物攻击抽帧来自用于选阈值的开发集。
- 完整避险通过 candidate(cave=path, terrain=callback) 额外开启。回调接收 RGB 与 yaw、pitch、air、life，返回 {"forward": True} 才允许进入本地检查通过的方向。扫描按间隔进行。水域脱困优先。遮挡骷髅和暗处弓箭威胁仍有漏检，侧向移动不能保证存在掩体。

## 复现实机压力场景

洞穴识别使用 [公开 YOLO 权重](https://github.com/Meli00Cka/Minecraft-Mob-Detection/tree/1e4844312183d5ced2d126da16593f4a8c64e8b6)。仅将该提交的 yolov8_minecraft_weights.pt 放到 B_OUT 同级的 public 目录。在装有 PyTorch 2.6 或更高版本的准备环境运行 convert_y8.py 并传入权重路径，脚本验证原文件摘要并输出 cave_tensors.pt。课程端使用本地 ultralytics 8.4.253 组装网络。第三方模型不会随本目录分发。只运行狼复核时不需要该文件。

```bash
bash env.sh arena.py baseline on --scenes pack --port 34100
bash env.sh pilot_arena.py pilot on --scenes pack --port 34800
bash env.sh pilot_arena.py pilot on --scenes control --port 34800
```

每次启动一个新客户端。先确认同一环境没有其他任务使用该端口。逐帧图片、请求与执行、过滤原因和血量保存在 B_OUT 同级 arena 目录。人工场景验证动作链路，固定种子结果另计。

## 消融

```bash
bash env.sh ablate.py check
bash env.sh ablate.py
```

使用冻结的 U3-C V5.1 包。三个配置均保留 ControlDay、FineCollector、GuardedHunt。Rule 只关闭 P6/P7，Heuristic 进一步关闭学习视觉和水域学习。消融不接入上述避险。B_OUT/slots 为并行上限，发布版无该文件时默认 1。本批原始运行器要求预先写入该文件，发布版不能直接续写原批次的校验清单。完整成绩见 [原诊断分支](https://github.com/jenny-cyj/Homework2-MC/tree/route4/vision-u3-diagnosis/reports/route4/u3c_ablation_threat)。

## 贴近镜头保护与暗处持弓线索

本次扩展均为独立开关，默认关闭。只需要狼保护时用 `candidate(near=True)`。当中间候选高概率属于背景且带有成对耳部暗斑和浅色毛发时，日志记作 `near_nonprey`。此类否决和 `wolf_pilot` 共享短期方向保持。未改变猎物分类结果，未覆盖马误判。

具备第三方洞穴模型后，先用 `candidate(cave=ckpt, near=True, bow="observe")`。只增加 `bow_hints` 和 `bow_pair` 的观测记录。保留原本的洞穴、首次受伤和怪物接管。改用 `bow="active"` 后，8 刻以内两次观察到方位与俯仰偏差均小于 12 度的持弓线索时，触发 `bow_risk` 侧向寻找遮挡。采样间隔为 3 刻，扣血时立即加查。线索框为局部弓形，不等同于骷髅整框。水中和优先恢复期只记线索并清空配对历史。

```bash
bash env.sh test_risk.py
bash env.sh bow_eval.py "$OLD607" "$B_OUT/../public/cave_tensors.pt" bow_eval.csv
```

OLD607 指旧 coalLongB 固定十局中的第十局原始帧目录。离线 27 帧人工筛选的持弓画面里，20 帧有位置相符的提示，9 帧对照均未触发，与相邻画面有重复。近身保护回放在三个狼片段拦下 18 次请求，三个羊片段 18 次全放行。连续动作共享一次判断，不能按独立样本计算。详见 [逐次核查表](https://github.com/jenny-cyj/Homework2-MC/tree/ce5b91e/reports/route4/u3c_ablation_threat)。

## 二次定位与补测

`candidate(cave=ckpt, bow="observe", verify_bow=True)` 在弓形提示附近额外做局部识别。控制器只记录 `bow_confirmation`。该记录为原 YOLO 在归一化裁剪上的骷髅框，仍要求 0.60 及以上分数、最小高度与弓的位置一致性。第一遍使用 256 输入，未确认才用 320。在蓝色水域占比较高时对第二遍去色。最多每五步复核一次，优先恢复时跳过。默认关闭，额外计算有延迟。

在上面的 27 帧开发样本中，原 384 全图没有触发，二次定位命中第 8686、8687、8784、8790 步。其余提示不能计为骷髅检测。单段数据参与了选择尺度和阈值，仍需在独立场景重测。新版 bow_eval.py 同时写出补充框的原图中心与宽高。

只在自建本地夹具中使用 stress.py。它会在场景初始化时执行一次本地实体生成命令，不接入正式评测。每次一个客户端。等上一局退出后再使用相同端口。

```bash
for mode in off on
do
  bash env.sh stress.py archer "$mode" --ticks 144 --suite ready --ready
  bash env.sh stress.py archer "$mode" --ticks 144 --suite shade --ready --shade
  bash env.sh stress.py close "$mode" --suite ready --ready
  bash env.sh stress.py ewe "$mode" --suite ready --ready
  bash env.sh stress.py bank "$mode" --suite stress
done
bash env.sh audit_arenas.py "$B_OUT/../arena" stress ready shade
bash env.sh viewer.py --port 8903
```

本地浏览器打开 [专项回放](http://127.0.0.1:8903/)。ready 组等地形加载完成再放入目标，狼与羊采用固定朝向，只测试近身几何。shade 组移除人工光源。未等待加载的 stress 组保留原始时序。若出现 unseen，应从识别成功中剔除。same_start 只保证初始坐标、生命、空气、视角相同，不能保证载入延迟、生物行为或受伤情况相同。以日志和画面同时确认持弓与箭伤。

## 无照明复核与近身狼补充判据

`candidate(near=True, muzzle=True)` 在额外看见成对耳部、浅色长吻和黑鼻时否决出手，日志记作 `muzzle_veto`。正面站立狼在原近身开关下 6 次攻击均通过。新开客户端重复相同布置后，第 15 步拦截并在之后 5 步保持停手。同位置和偏转 8 度的羊各 6 次请求均放行。该布置固定实体朝向，不能直接推算活动狼群的召回率。

`candidate(cave=ckpt, low_light=True)` 在低亮度、中性色场景下，原有扫描没有合格怪物框时，依次复核中心 170 像素裁剪和全图对比度调整。原模型和 0.60 阈值保持不变，新增框写入 `dim_rescue`，通过原有骷髅分支侧移。最多增加两次前向推理。它可以在没有明显弓形的情况下触发，与 `bow` 和 `verify_bow` 各自独立。上述开关默认全部关闭。

在单次无照明场景中，旧避险第 22 步因洞口过暗转向，第 47 步中箭，最低生命 15，第 89 步才检出骷髅。新避险在另一次启动中第 5 步通过中心复核检出 0.92349 的骷髅，接管 39 步，其中 36 步通过安全检查前进，144 步保持满血。来自另 21 局的 101 帧暗处历史抽样未新增骷髅告警。这批背景没有完整标注，不能据此报告误报率。时机和成绩受启动与生物动作影响，以上数字用于回归检查。

```bash
bash env.sh test_gate.py
bash env.sh test_risk.py
bash env.sh stress.py close on --suite trial --ready --muzzle
bash env.sh stress.py ewe on --suite trial --ready --muzzle
bash env.sh stress.py close on --suite angled --ready --muzzle --angled
bash env.sh stress.py ewe on --suite angled --ready --muzzle --angled
bash env.sh stress.py archer off --suite night --ticks 144 --ready --shade --low-light
bash env.sh stress.py archer on --suite night --ticks 144 --ready --shade --low-light
bash env.sh audit_arenas.py "$B_OUT/../arena" stress ready trial angled shade night
```

ready 组在主体出现前检查画面纹理。若连续返回天空，准备阶段只转动相机并回正，在确认起始视角及地形已稳定后才放入实体。无法得到可用画面的启动保留为技术失败，不进入结果表。试验组 trial 的正面关闭对照复用 ready，angled 只检查开启侧。

## 斜视近身否决与暗处远近补测

`candidate(near=True, muzzle=True, tilt=True)` 增加偏转后的鼻梁与两眼位置复核。只拦截攻击请求，首次判断及保持期分别记录 `tilted_veto` 和 `wolf_hold`。仍需同时看见匹配的耳部、鼻子与浅色口鼻。配置默认关闭。正反向各一次近身遭遇中，狼第 15 步均拦下第一击，保持 5 步。同位置羊各放行 6 步。不能把连续 6 步当成 6 只狼。活动狼的斜侧脸仍会漏掉。

以下复测每行启动一个 MineRL 实例，需在课程仿真环境中逐次运行。暗处两侧均开启避险，仅切换低光复核。侧翼两组都在第 5 步看到骷髅，原版未中箭，增强版中两箭。远处原版未检出，中两箭，增强版在第 91 步中箭后才于第 117 步检出。需要单独核对受伤接管期间是否持续处于射界内。
```bash
for scene in close ewe; do
  bash env.sh stress.py "$scene" on --suite tilt --ready --angled --muzzle --tilt
  bash env.sh stress.py "$scene" on --suite reverse --ready --reverse --muzzle --tilt
done
for pos in flank distant; do
  bash env.sh stress.py archer on --ticks 144 --suite "${pos}base" --shade --ready --position "$pos"
  bash env.sh stress.py archer on --ticks 144 --suite "${pos}new" --shade --ready --position "$pos" --low-light
done
bash env.sh audit_arenas.py "$B_OUT/../arena" tilt reverse flankbase flanknew distantbase distantnew
```


## 活动狼首击与洞口转向前的最后一帧

在上述配置的基础上可单独打开以下实验。所有新参数默认关闭。录制的 Minecraft 测试视角为 512×512。正式动作过滤只读取 RGB、角色状态和控制器动作，场景布置命令仅用于人工回归。

- `profile=True` 检查眼睛间距、浅色眉部、长鼻梁与黑鼻端，允许中等羊概率，仍保护高置信度羊框。仅在追猎准备攻击时复核。首击命中记作 `profile_veto`，短时同朝向停手仍记作 `wolf_hold`。旧活动狼 stress/close/off 的第 15 步，第一候选在 V5.1 中羊概率约 0.58，旧版复放到第 18 步才拦截。新增复核在第 15 步拦住。该段用于开发，活动场景另行启动。
- `focus=True` 依赖 `low_light=True` 和已校验的洞穴模型。连续两个前进画面都满足暗洞条件，且准备转向时，额外允许在转身前做一次原视角扫描，记录 `entry_scan`。无有效目标时，已有低光两路复核之后可再检查中心 100 像素，以 256 边长推理，分数至少 0.72，限定目标比例、位置和高度。新增来源写入 `dim_rescue` 的 focus 项。模型和原始置信门槛不变。计算成本最高为原始扫描外附加三次模型调用。它不适合作为全帧常开模型。水域和紧急恢复仍有优先权。
- `skull.py` 是独立的离线检查。近距离用眼窝、眉部及下颌条带的相对明暗提出线索。输出为下颌位置与方向，不参与控制，不计入 YOLO 正式命中。自然 401 仰视样例中，第 20033 步中箭，第 20064 和 20070 步出现提示。受击前最近一张保存的画面在第 20000 步，无法证明提前预警。

```bash
bash env.sh test_risk.py
bash env.sh test_gate.py
for style in mobile oblique; do
  for scene in close ewe; do
    bash env.sh stress.py "$scene" on --suite "$style" --ready --"$style" --muzzle --tilt --profile
  done
done
for pair in far:distant mid:flank near:near; do
  label=${pair%:*}
  pos=${pair#*:}
  bash env.sh stress.py archer on --suite "${label}ref" --ready --shade --ticks 144 --position "$pos" --low-light
  bash env.sh stress.py archer on --suite "${label}zoom" --ready --shade --ticks 144 --position "$pos" --low-light --focus
done
bash env.sh audit_arenas.py "$B_OUT/../arena" mobile oblique farref farzoom midref midzoom nearref nearzoom
bash env.sh skull.py "$EPISODE_DIR" --step 1
```

mobile 允许生物自行活动。oblique 预设头部角度与方位。暗室的 ref 和 zoom 都开启低光识别与避险，只切换 focus。新版加载检查还要求暗室的亮度和中性色比例连续 15 步达标，避免把尚未渲染完成的天空渐变误当成石壁。老 distantbase、distantnew 在第 22 步才首次出现洞穴。跨版本的加载时刻须单独标出。为防混淆，每次重复实验都应使用新的 suite 目录。

本轮允许实体活动的两次独立启动中，狼的 6 个请求在首击及保持期全部被拦，羊的 6 个请求全部放行。狼首击实际命中原因是 muzzle_veto。旧活动狼斜脸回放的首击由新增 profile_veto 拦截。不能把两者混为同一判据的独立验证。历史真实出手的 67 个猎物样本没有额外误拦，包含 22 个相邻帧近似。

### 解释 Heuristic 的追猎成绩

冻结版本的 `mc_rl/p67_hunt.py` 在 `learned_vision=False` 时让 `Hunt.candidates` 直接返回空列表，原图、放大图和高层搜索都依赖这个入口。关闭学习视觉后缺少可供追猎锁定的候选。该组只能检验现有系统关闭学习部件后的表现。要专门衡量局部 P6/P7，使用 Full 和 Rule。需要比较规则动物检测器时，另设实验组并保留当前消融基线。

## 斜视首击、挖掘误报与水边暗处补测

`profile=True` 的补充检查以两眼和鼻端建立局部坐标，验证浅色眉部、左右吻部和鼻梁。仅在已有近身条件满足时判断，并继续保护高置信度羊。日志用 `oblique_veto` 区分新增判据。旧 oblique 案例中，狼被误认成羊并连续放行了 6 次。相同布置重新启动后第 15 步拦住首击，保持 5 步。镜像布置改变生成位置和朝向，狼也在第 15 步被拦。两种角度的羊各 6 次全部放行。每段只有一只动物，保持期间的拦截与首击相关。

`candidate(cave=ckpt, mining_check=True)` 可单独启用挖掘期复核。仅当角色请求挖掘、向下看至少 40 度、画面至少九成为近灰色，且所有可信威胁都是置信度低于 0.80、贴上边界的大骷髅框时，才让采掘动作继续一帧并在下一步优先重看。日志为 `mining_check=pending`，连续命中为 `repeat`。首次受伤、弓形风险、苦力怕、其他威胁和更高置信度目标沿用原优先级。这条规则会让符合条件的真实目标最多等待一个有效观察，单帧误报不会直接触发长时间转向。连续误报仍有可能触发撤离。

自然 607 的早期避险原型在第 2022 步正对煤矿、裂纹和石壁时输出骷髅 0.67051，触发 39 步接管。用保存的 JPEG 重新推理为 0.60436，开启复核后首步保留挖掘请求。后续实机画面已随旧版转向变化，无法推断继续挖掘时下一帧的检测。另抽查三组共 149 张低头挖掘回放，无其他达到触发阈值的骷髅框。

`candidate(cave=ckpt, low_light=True, water_contrast=True)` 针对水流蓝色偏光增加一路复核。使用 RGB 最小通道及中性色亮度分位数减轻蓝色偏光。256 和 320 边长都在同一位置确认目标才接受。低光复核中贴边过窄的框记录在 `side_fragments`，不单独接管。原始框不受影响。最多增加两次前向推理，复核通过会跳过其余低光视角。水中紧急恢复仍优先。这里的两个模型开关均默认关闭。

旧 607 的开发回放中，8802 和 9070 帧出现新增骷髅框，分数分别为 0.80783、0.78198。前者属于 27 张标注持弓画面，后者在额外筛查的同一局内。9142、9144 只看见贴边弓或工具碎片，转为提示。401 的仰视特写依然漏检，离线 skull 线索不能替代正式检测。未据此推断自然地图的减伤效果。

```bash
for scene in close ewe; do
  bash env.sh stress.py "$scene" on --suite align --ready --oblique --muzzle --tilt --profile
  bash env.sh stress.py "$scene" on --suite mirror --ready --mirror --muzzle --tilt --profile
done
bash env.sh audit_arenas.py "$B_OUT/../arena" align mirror
```


## 保存原始推理画面，复查远距小目标

`--save-rgb` 在每个实际执行怪物检测的时刻另存无损 PNG，位置为该局的 `rgb/`。普通 JPG 预览继续保留。以下命令针对只有低光增强和 focus 的受控骷髅测试，不启用水流复核。输入模型为同一份转换后的洞穴权重。

```bash
for tag in rawfar rawagain; do
  bash env.sh stress.py archer on --suite "$tag" --position distant --ready --shade --low-light --focus --save-rgb --ticks 144
done
bash env.sh rgb_compare.py "$B_OUT/../public/cave_tensors.pt" \
  "$B_OUT/../arena/rawfar/archer/on" "$B_OUT/../arena/rawagain/archer/on" > rgb_comparison.csv
```

`logged` 为当步日志中高度达标的骷髅最高分。其余各列分别用原始图关闭 focus、原始图开启 focus、预览图开启 focus 重新推理。没有过模型输出下限的框时分数记为零。模型权重和输入完全相同才能直接比较数值。原始画面上开关差异衡量的是同一观察下的检出变化，不能推断另一套动作会走到什么位置。
