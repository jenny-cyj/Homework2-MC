# U1 煤矿复核与获煤配对试验

本次只改 B 组。原 B 版 detect 保留，实验入口为 build_unified(minerals=detect_filtered)，从 mc_rl.coal_vision 导入。默认策略未变。仅使用原始 RGB。候选阈值 0.80 不变。

## 可确认的结果

复查 17 局火把示范和 4 局其他示范，共 5969 帧。B 版触发 268，实验版 242。6228 的 208、256、408、1592 刻四个疑似砂砾或裂纹触发全被拦下。6108 的 6 次、6301 的 7 次和 6103 的 5 次触发均保留。火把示范另减少 22 次触发，未全部裁定真值，不能全算误报。removed0.jpg 显示所有被过滤区域。

规则是针对当前渲染器的试验性特征。局部灰色区域中，若至少 32 个暗像素有至少 6 种灰阶且全为偶数，同时亮部至少 10% 为奇数，则视作疑似叠加纹理。暗区定义为灰度低于局部中位数的 62%。这些条件来自已知问题帧，不能证明方块类型。压缩、缩放、光影变化和游戏版本可能使特征失效。不要默认上线。

在原 130 帧上加 6228 第 256 刻，12 个真值区域仍命中 10 个，119 张负图触发由 4 降为 0。对每帧用全新的 SurfaceMine、已装备木镐、空煤库存、水平视角作单步诊断。四次误动作由一次挥镐、三次靠近改为复查。正图 6 次转向、3 次靠近、1 次挥镐、2 次复查，两版相同。不能由单步推断后续是否能挖到。1650 的 113 局有 92 帧报警但无煤入包，建议 A 复核重复瞄准、距离与拾取。17 局中 6 局背包出现煤是老师历史结果，不能作为 U1 试验成绩。

## 实机验收

必须用 Linux 课程环境、JDK 8、MineRL、DISPLAY 或 Xvfb，以及原版 trunk/prey TorchScript。在分支根目录执行下列命令。示例种子仅供开发试跑，先与团队用图记录核对。正式图及 327411 至 327415 已拦截。新建空输出位置，两个版本分别启动新客户端，动作重复 1。不改原脚本和默认策略。

    python scripts/coal_pair.py runs/coal_pair_trial 42195362 42195363 --device cpu

paired.json 按完整局数统计首次煤炭入包、火把、放置、完赛和出生位置不一致，另列进入采矿及挥镐次数。出生不一致需检查，失败局不能挑掉。先验证小批再做足量配对，不把两局样本当稳定提升。Windows 本机实机在 ensure_display 阶段中断，缺 Java、MineRL，WSL 访问被拒。两臂各 17 刻模拟冒烟通过，未进入采矿，不计实机分数。

## 离线复现

    python -m unittest discover -s tests -p "test_coal*.py"
    python scripts/audit_coal_filter.py runs/teacher_v2/ready runs/coal_audit
    python scripts/coal_actions.py runs/teacher_v2/ready runs/coal_audit/actions.csv

audit.csv 的 action 是原始老师动作，coal 是该帧煤库存是否大于零。actions.csv 才是固定状态下的两版动作。两者都没有执行 Minecraft 动作。没有训练或推送。
