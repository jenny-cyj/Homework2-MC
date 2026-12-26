# 猪群近距离跟踪、瞄准与拾取

基线为 4643377。新增 RGB 追猎选项，默认关闭。模型、猪颜色表与验证器沿用上一版，训练集没有变化。独立提交目录和正式评测种子未改动。

## 使用

~~~python
from mc_rl.unified import build_unified

agent = build_unified(
    "weights", prey_verifier="prey_verify.npz", prey_recall=True,
    prey_surface=True, pig_palette="pig_external.npy", controlled_hunt=True,
)
~~~

- 远处追猎优先步行。爬坡、受阻时的跨步和绕行仍交给原有导航，所有动作继续经过地形仲裁。接近中目标突然放大或近处短暂失踪时使用已有 BrakingAim 的短暂停步逻辑，继续转动镜头。
- 仅在追踪阈值 0.16 下允许较大的猪色连通区域参与关联。超过原来 68 像素宽或 60 像素高的区域，要求宽不超过 210、高不超过 185、短边至少 32、填充率至少一半。首次发现仍走 0.30 阈值，保留多帧确认。颜色组件不提供实体身份。
- 近距离将瞄点从框中心下移框高的 7%，收紧居中时停止调整和挥剑的容差，沿用攻击距离及冷却。受控追猎适用于 RGB 控制器，未接入 SAM 路径。选项会改变其他猎物的追击和瞄准，实机只测试了猪。

## 复核

在 [上一版外部数据](ROUTE4_PIG_EXTERNAL.md) 的 408 张原尺寸输入上强制执行追踪模式，检查颜色组件，不经过 YOLO 和关联器。新增 23 框，按 IoU 至少 0.5 一对一匹配，多命中 22 个猪框。其中 17 个来自用于拟合颜色表的视频组，另外 5 个来自时间戳截图。原候选没有丢失。各组样本数和命中见 [跟踪检查](pig_near.csv)。这不是实机检测精度。原有本地离线组的候选数未增加。

[逐场记录](pig_pursuit_results.csv) 中 ext_final 为上次基线。walk1 使用步行和制动。walk2 另试了攻击后短时间内提高再次攻击的尺寸门槛，未保留。walk3 在 walk1 上加入近景补框。walk4 和 walk5 为相同的最终版本。前四轮新测试均用 90453，先雪地、后林间、最后夜间。walk5 改用 90467，先夜间、林间、雪地，再复跑原草地三场。每场最多 400 刻，背包出现猪肉即停。均预置木剑、关闭挖矿。攻击决策、红闪提示和重锁次数不能当作命中或击杀数。日志中的恢复、拾取步数按决策计数，旧版缺失的事件列留空。

## 新场景复测

|场景|上版 90453|最终版 90453|最终版 90467|
|---|---|---|---|
|雪地约 21 格|400 刻，0 块|221 刻，3 块|270 刻，2 块|
|林间三猪|400 刻，0 块|390 刻，1 块|277 刻，1 块|
|夜间约 16 格|384 刻，2 块|367 刻，2 块|400 刻，0 块|

最终配置在三种新场景的两轮中拿肉 5/6，共 9 块。90453 参与了方案选择，另一次更换运行种子和顺序。受控平台使用固定地形和预置木剑，动物移动与掉落有随机性。两轮结果不足以估计自然地图拿肉成功率。walk5 夜间第 144 和 348 刻截图可见红色受击效果，但日志未报告红闪，说明仅靠上一框内红色均值会漏掉移动后的反馈。该场第 48 刻才开始追猎，400 刻超时。

原草地三场各复跑一次，远景 243 刻 1 块、猪群 302 刻 2 块、近景 185 刻 1 块。加上新场景，最终配置共 8/9 成功，拿到 13 块猪肉。Windows 131 项、Ubuntu 34 项测试通过，两组有重叠。

## 复现

使用 [实机环境](ROUTE4_PIG_LIVE.md)。WEIGHTS 为本地 TorchScript 目录，PARAMS 含猪颜色表和验证器。输出目录需尚不存在。DATA 和 ROOT 见外部数据说明。

~~~bash
conda activate mc
export PYTHONPATH=. LIBGL_ALWAYS_SOFTWARE=1
xvfb-run -a python -u scripts/start_malmo_client.py scripts/pig_live_course.py WEIGHTS PARAMS walk4 --controlled-hunt --palette PARAMS/pig_external.npy --seed 90453 --lanes snow_far grove night
xvfb-run -a python -u scripts/start_malmo_client.py scripts/pig_live_course.py WEIGHTS PARAMS walk5 --controlled-hunt --palette PARAMS/pig_external.npy --seed 90467 --lanes night grove snow_far far herd near
python -m scripts.report_pig_pursuit walk4 walk5
python -m scripts.audit_pig_near DATA PARAMS/pig_external.npy ROOT
~~~
