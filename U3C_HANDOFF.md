# B 组固定十种子复测 · U3-C + V5.1

本轮先看整套效果。使用原 `Route4_U3_coalLongB`、B 的 V5.1 猎物复核和通过短测的局部控制。A 在另一条线上测共享探索与技能图，两边沿用相同的控制实现和复核参数。请在已有课程环境里跑，原包和旧成绩可原封保留。

## 准备

1. 拉取 `route4/u3c-control`，在这个分支的仓库根目录打开 WSL2 或 Linux 终端。使用课程 Python 3.8、MineRL 0.4.4、Java 8、Git 以及可用的桌面或 Xvfb。
2. 将已解压的 **coalLongB 原包** 和 **B 的六个文件** 放在两个目录中。原包根目录有 `run10.py`、`submission.py` 和 `SHA256SUMS`。六件为 `herd.npz`、`prey_tilt.npz`、`unified_prey.npz`、`prey_review.py`、`unified_net.py`、`unified_review.py`。即使文件名带数字后缀，安装器也会按内容识别。
3. 修改下方 `BASE` 和 `VISION` 两个路径。输出用全新目录，保留约 10 GB 录像空间。若先前已生成同一校验值的候选，直接到下一节启动。

```bash
BASE="$HOME/Route4_U3_coalLongB"
VISION="$HOME/route4_prey"
OUT="$HOME/Route4_U3C_V51"
SRC="$PWD/handoff/route4_u3c"

python -I -S -B "$SRC/scripts/p67_control_bundle.py" \
  --base "$BASE" --vision "$VISION" --out "$OUT" \
  --variant u3c --review V5.1
cd "$OUT"
sha256sum SHA256SUMS
python -B -u parallel10.py --check
```

构建输出应为 `group=u3c`、`review=V5.1`、`graph=off`、`exploration=off`、`source=ac86ef0e3727`。完整清单共 434 项，`SHA256SUMS` 自身的 SHA-256 为 `9e93cd821f39ee6b08fd532be6de98421777df85e628570cee1914a3df421956`。脚本校验原包及六个文件，将补丁仅应用在临时目录，生成独立入口。无需改原始代码、手动设置 V5.1 开关或拷贝模型到 Git 仓库。

## 启动和续跑

在新目录运行下面这一条。客户端数可按可用内存调整，首次建议 2 个，内存吃紧可用 1 个。CPU 或 CUDA 由每局启动时自动选择，记录在运行环境中。

```bash
python -B -u parallel10.py --workers 2 --stagger 15 --record
```

每个种子在新进程内调用一次课程评测，512×512 RGB，动作重复 1，空背包自然出生。种子依次为 11、23、47、83、149、211、307、401、503、607。保留死亡、无木、无煤等所有正常结局。遇进程退出且该局没有成绩，先保留 `client.log`，修复环境后在同一目录执行下行。续跑自动跳过全部已完成局。

```bash
python -B -u parallel10.py --workers 1 --stagger 15 --record --resume
```

无需同时运行 `run10.py`。两种启动方式的结果各自独立。对照用的旧成绩见[十局原始诊断](reports/route4/coalLongB/README.md)。

## 回传

- 整组完成后，`parallel_results/return.zip` 含版本、环境、逐局成绩、技能时间表、耗时和控制摘要。每局回放从 `parallel_results/index.html` 进入。请保留原始回放在本机。
- 若到汇报截点尚未跑完，先交 `run.json`、`partial.json`、`skills.csv`，列出已完成的种子。只有十局齐全才写十局汇总。时间戳从 0 开始，里程碑按可观测背包与动作确认，封口是策略判断，全天以课程判分为准。
- 在 `route4/vision-u3-diagnosis` 下单独建 `reports/route4/u3c_v51/` 存放脱敏表格和说明，保留原有 `coalLongB`。请标注构建号、推理设备、客户端数和进程异常。参数、录像、游戏日志、个人路径、未脱敏的文件都留在私下交付渠道。

## 这版改了什么

- 近距采集时按目标框、估距与角偏差缩短前进，先转正再接近。丢锁短时复看，旧方向不能直接触发攻击。追猎跳跃在起跳与步内检查落点。
- 同局累计地表空搜，入矿失败后缩紧剩余搜煤额度。攻击、拾取、脱水和紧急避险保持优先。
- 浅落差无伤且站稳后只允许一次重算，入口拒绝时检查相邻干地。与旧的沿岸回退共用一次机会，原截止时间继续计费。携肉且材料足够时可切到补足 8 石。
- 只有符合孤立摔伤、满血恢复和地面安全的条件时才试探复工。受击、氧气下降或地面风险随时中断。
- 原包九份权重保持相同。B 的复核层只做推理。没有高层训练，没有向策略提供地图、种子或专家标注。十局是组合诊断，不能单独归因于视觉或某一条规则。

额外自测可在上面的 `OUT` 目录执行。正常跑十局不依赖该步骤。

```bash
PYTHONPATH="$PWD:$SRC:${PYTHONPATH:-}" python -B -m unittest discover -s "$SRC/tests" -p 'test_p67_*.py'
```
