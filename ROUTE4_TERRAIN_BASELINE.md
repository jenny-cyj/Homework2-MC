# C 组危险地形测试基线

基于 `route4/unified` 的 `67c870c`，固定 U2 调度、动作和安全仲裁，只切换导航使用的地形传感器。可在单独目录测试，不需要停止已有训练。下文假设团队仓库的远程名为 `origin`。

```bash
git fetch origin route4/terrain-baseline
git worktree add --detach ../mc-terrain-test FETCH_HEAD
cd ../mc-terrain-test
git rev-parse HEAD
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 先跑静帧

沿用项目 Python 环境，需 NumPy、OpenCV、Pillow、PyTorch。静帧测试无需游戏客户端、YOLO 权重或显卡。每次选新的输出目录。

```bash
python -m unittest discover -s tests -p 'test_terrain_baseline.py'
python -m unittest discover -s tests -p 'test_vision_devices_rgb.py'
python -m scripts.terrain_baseline runs/c/still_u2
python -m scripts.terrain_baseline runs/c/still_rgb --sensor lava-rgb
```

默认读 `figures/u1` 中的金合欢木、燃烧实体、石墙。首张与第二张为历史 JPEG，只用于回归。可加 `--images path/to/one.png path/to/two.png` 测外部原图。脚本要求 512×512，按 RGB 读取，不缩放。每张图独立使用模拟的水平视角、Y=64、满氧和 1.8 格前视距离，每图重置浸水状态。输出 `images.jsonl`，包含图像哈希、Terrain 字段、分级和传感器调用耗时。它不能验证连续浸水、实际拦截或上岸成功率。

## 接入 C 的传感器

把适配器放在独立测试目录，如 `c_sensor.py`，通过 `--sensor c_sensor:observe` 调用。可先用下列透传版验证结果和 U2 一致，再从自己的模型读取预测。模型建议只加载一次。外部权重放在本地，不随代码提交。

```python
from mc_rl.terrain_observation import observe as baseline

def observe(pov, s, pose, previous, water_state, distance, *, rgb=False):
    terrain = baseline(pov, s, pose, previous, water_state, distance, rgb=rgb)
    return terrain
```

- [Terrain 接口](mc_rl/terrain_observation.py)接收原始 RGB、标准状态、当前和上个决策的位姿、浸水状态和前视距离。测试入口传 `rgb=True`，要求返回 Terrain。每个决策只更新一次 WaterState。调用 baseline 后如需融合结果，可用 `dataclasses.replace`，不要再更新浸水状态。
- 三种入口分别为 `u2` 原规则、`lava-rgb` 连通区域与颜色过滤、`模块名:函数名` 自定义传感器。自定义入口使用本地 Python 导入。自带跨帧状态的模型每场单独起一个进程，避免跨局缓存。
- [风险分级](mc_rl/graded_agent.py)和 [U2 仲裁](mc_rl/unified.py)保持不变。长动作中的独立挖掘保护仍沿用 GroundView。未启用搜索记忆、PPO、SAM、深度模型或 B 的猎物补框。

## 实机对照

沿用 Linux / WSL 课程 MineRL 0.4.4、JDK 8、显示服务或 Xvfb。把组内共享的两个模型放进本目录的 `weights/`，也可给每条实机命令附加 `--weights` 指向已有的模型目录。无需复制到训练目录。

```text
3c20ea4759b0ff3805fb7bcd286369706ca52ea3f4234978a9bd5c3dd6d879b2  weights/trunk.torchscript
e197a99b2008c864ea7681418e46d0b27094db0f0e27074915ec925500ce6ae3  weights/prey.torchscript
```

```bash
python -m scripts.terrain_baseline runs/c/u2 --course water lava
python -m scripts.terrain_baseline runs/c/rgb --course water lava --sensor lava-rgb
python -m scripts.terrain_baseline runs/c/model --course water lava --sensor c_sensor:observe
```

U2 使用 CPU。两条场地均为受控陆地起点，检测前方水池或岩浆，预热 24 刻，最多行动 100 刻。可以追加 `wood coal` 检查技能回归。水池和岩浆试验沿用 [unified_course](scripts/unified_course.py) 的综合判据，包括风险报警、生命和氧气、行动距离及决策时高度。即使没受伤，也可能因为无报警或未移动而判为失败。水池测试不覆盖出生在水中后的脱险。

- 每场的 `*_terrain.jsonl` 记录证据和当时的 PNG，按 t 与 `water.json` 等文件的 decisions 对齐。检查 safety.proposed、action、phase、safety.risk，区分感知报警、实际干预和任务结果。紧急接管时可能没有 proposed。低氧可进一步触发游泳保护。
- `sensor_ms` 仅计函数调用，不含保存、控制和游戏。GPU 异步推理需另行同步计时。实机轨迹会分叉，同帧感知对照可对同一批 PNG 做独立复查。
- 回传提交号、外部模型版本和哈希、config.json、逐场结果及误报漏报片段。按地图分组，另测普通下坡、高地平路、真悬崖、浅水岸、远处或部分遮挡的岩浆。分别报告漏报、误拦、提前量、实际受伤与耗时。不要将开发用例并入盲测成绩。
