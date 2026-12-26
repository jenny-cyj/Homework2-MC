# E1 岸边追加试验

原发布版为 2d8a790c 的 revision=4。其 153 局和独立留出结论保留不动。下面单独记录开发阶段发现树林平台跌落后的两项尝试。两版共追加 18 局、3,298 刻和 41 次可复核模型决策，均通过起点检查，全部存活。部署权重仍用 e1_train/long113/best.torchscript。

|试验与自然地形|U2 稳定|规则稳定|PPO 稳定|含超时平均刻数，依次为 U2、规则、PPO|最低生命|
|---|---|---|---|---|---|
|近水时延后扫描接管，已知树林和沙坡|0/2|1/2|1/2|240、204.5、204.5|17、15、20|
|同一版，另两个岸边起点|2/2|2/2|2/2|113、119、119|20、20、20|
|再检查岸边落差，回到开发两图|0/2|1/2|1/2|240、204.5、204.5|20、18、18|

## 回放发现

* revision=5 将近期同一位置的可见水域作为延后被动接管的条件。真实卡住和循环仍可触发。树林请求高度修正为前次三臂实际落点 69。三臂均超时，规则第 81 刻接管，182 刻掉至 15，PPO 第 100 刻接管，全程满血。观察到 U2 两批最低生命不同，重新开局仍存在随机差别。
* revision=6 在该版基础上，仅在近期见水、升高后且位于同一局部区域时调用已有 exposed_drop。录像压缩帧第 146 刻已有提示，实机两臂第 163 刻记录拦截，179 刻仍掉至 18。两臂在沙坡各 169 刻通过。两次试验均未证明树林安全，不能将延后接管或拦截次数视为脱险。
* 新起点选自既有 W3 干地轨迹，独立于这次开发的地图种子，属于自然迁移复核。河弯 31850649 中 U2 在 153 刻成功，两臂 165 刻。狭窄河岸 90513642 三臂均 73 刻，首次离开为 54，第 72 刻才触发，不能归功于 PPO。两个起点的平均停滞从 0.5 降到 0，但转角从 274° 增到 581°。起点少，不能推断普遍提升。
* 建议继续保留原版为受控陆地候选。近水、有树冠落差和混合地形暂不启用自动接管。检查落脚点、落地与交还后的安全比继续延长冲刺更要紧。

## 复现

在同一 MineRL 环境中从仓库根目录执行，使用新的输出目录。W3 只提供历史起点，运行无需另起 W3。

```bash
source scripts/water_env.sh
export MC_YOLO_DEVICE=cpu
python -m scripts.escape_bank runs/e1_bank
python -m scripts.escape_bank runs/e1_guard --guard
python -m scripts.escape_pool runs/e1_bank --workers 2 --total 2 --idle 40
python -m scripts.escape_pool runs/e1_guard --workers 2 --total 2 --idle 40
python -m scripts.escape_report runs/bank_view runs/e1_bank runs/e1_guard --train runs/e1_train
python -m scripts.check_escape runs/e1_bank runs/e1_guard >runs/bank_view/audit.json
python -m scripts.escape_tables runs/bank_view e1_bank
python -m scripts.escape_tables runs/bank_view e1_guard
python -m scripts.escape_landing runs
```
