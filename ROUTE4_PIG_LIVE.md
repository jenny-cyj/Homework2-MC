# U1 猪群追猎与 MineRL 实机验证

## 观察结论

最终版在三种受控场景中各执行两次，六场均捡到猪肉，合计 12 块。最终版的正序结果用于开发检查，逆序为一次复跑。基线、仅改确认和遮挡版本各跑一轮。动物移动和掉落有随机性，这 12 场没有独立随机种子重复设计，不能据此估算自然地图成功率或证明各改动的因果效果。

|版本及日志目录|近景单猪|远景单猪|前后遮挡猪群|
|---|---|---|---|
|基线 before|260 刻，3 块|400 刻，0 块|339 刻，2 块|
|仅改确认与遮挡 after|400 刻，0 块|400 刻，0 块|400 刻，0 块|
|最终版 aim|377 刻，2 块|296 刻，1 块|322 刻，3 块|
|最终版逆序 repeat|228 刻，2 块|261 刻，1 块|288 刻，3 块|

每场预热 24 刻后开始计数，全部在第 8 刻首次进入追猎。每场首次取得猪肉即停，最多 400 刻。成功只看背包 porkchop 数量大于零。攻击决策数不等于命中次数。猪群场景只要求取得猪肉，不要求清空猪群。未读取实体身份，无法断言整场绝无换目标。

## 实现

在启用 pig_palette 的 B 分支路径内，探索会把上一帧的目标与当前全部候选按视角、大小和自身位移匹配。允许中间一次空帧，最多 24 刻。若两个候选难以区分则推迟确认。进入追猎时传递当前帧确认框，避免被新出现的高分邻居抢走。短暂重叠时拒绝同时覆盖两只动物的突然变宽框，保留原外观参考。核心场景有合成测试覆盖。

中间版本三场均失败。近景日志记录 86 次 track 决策和 3 次 strike，提示微调可能错过出手机会。最终版在目标已近、水平和垂直偏移均不超过框相应边长 32% 时，让原攻击判定与相机微调同时运行。保留距离、连续攻击次数、冷却和移动安全检查。未改权重、正式评测环境及提交入口。默认未启用猪检测时沿用原策略。

## 复现

环境为 WSL2 Ubuntu、Python 3.8、MineRL、Java 8、PyTorch 2.4.1 CPU、Xvfb。测试场地使用开发种子 90410，白天、晴天、草地平台。预置木剑和木镐，关闭自然刷怪，地图装饰器分别放置约 3 格、15 格的单猪或约 11 至 14 格的三只猪。测试脚本负责布置，策略仅接收标准观测。未在自然生存世界中验证资源搜集、危险地形或全天存活。

团队分支 `route4/prey-u1` 基于 `route4/unified` 的 67c870c。见[逐场结果](pig_live_results.csv)。实测使用包含煤矿适配器的本地开发版本，测试时关闭挖矿。本分支只移植动物识别与追猎改动，不含煤矿适配器。

按团队约定，权重和整批截图另传。WEIGHTS 是 prey.torchscript 与 trunk.torchscript 所在目录，PARAMS 是 pig_palette.npy 与 prey_verify.npz 所在目录。参数生成和校验见[候选复核](ROUTE4_PREY_VERIFY.md)与[远景猪检测](ROUTE4_PIG_MAPS.md)。要在 U1 中启用实测配置，使用以下调用。

```python
from mc_rl.unified import build_unified

agent = build_unified(
    weights="weights", mining=False,
    prey_verifier="params/prey_verify.npz",
    prey_recall=True, prey_surface=True,
    pig_palette="params/pig_palette.npy",
)
```

两次运行需要使用尚不存在的输出目录。

```bash
conda activate mc
export PYTHONPATH=. LIBGL_ALWAYS_SOFTWARE=1
xvfb-run -a python -u scripts/start_malmo_client.py scripts/pig_live_course.py WEIGHTS PARAMS run1
xvfb-run -a python -u scripts/start_malmo_client.py scripts/pig_live_course.py WEIGHTS PARAMS run2 --lanes herd far near
python -m unittest discover -s tests -p 'test_unified*.py'
python -m unittest discover -s tests -p 'test_prey*.py'
python -m unittest discover -s tests -p 'test_fast_aim.py'
```

权重 SHA-256

- prey.torchscript E197A99B2008C864EA7681418E46D0B27094DB0F0E27074915EC925500CE6AE3
- trunk.torchscript 3C20EA4759B0FF3805FB7BCD286369706CA52EA3F4234978A9BD5C3DD6D879B2
- pig_palette.npy CD786A73688871A278B632D4C59E34994DFC1ED7ACEC91CFE68CEAAC0B2B2E53
- prey_verify.npz BDFD94288A8EBBCB549838C183DC098FDCE69E1CEBCC554F9E7AFB96EA5411F7
