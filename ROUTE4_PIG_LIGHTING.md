# 远景猪与夜间曝光复测

对照版本为 bab23f9。仍显式传入 pig_external.npy，旧 2048 项颜色表不走新路径。未重训 YOLO，外部颜色表哈希与上版一致。

## 改动和开发对照

- 允许少量纹理充分、颜色稳定的极小独立目标通过。保留原猪群邻域检查和控制器的多帧确认。
- 对偏紫的红色像素，用原值和 60% 亮度分别查表。只靠第二种亮度才能通过时，检查整块偏紫区域的绿红比例，抑制花和粒子。训练图 frame_178009、frame_190673、frame_202513 曾多出 7 框，过滤后这三张图恢复到零框。
- 仍使用 [twoturtles/minecraft-mobs](https://huggingface.co/datasets/twoturtles/minecraft-mobs) 固定版本和 [上版分组](ROUTE4_PIG_EXTERNAL.md)。未参与拟合的截图与视频在 512 输入上均合计命中 8/28，未匹配 11。缩到 128 的模拟远景中截图从 15/25 到 16/25，夜间检查组从 1/3 到 3/3，合计 16/28 到 19/28，未匹配均 0。训练帧在 512 输入上仍有 23 个未匹配框。这里仅测试补框模块。看过开发对照后改过规则，不能据此推断独立泛化率。

## 实机测试

MineRL 平台与装备见 [实机基线](ROUTE4_PIG_LIVE.md)。新增 21 格雪地单猪、17 至 20 格林间三猪、16 格夜间单猪。使用人工布置的平坦世界。改变运行种子不等于生成了不同自然地形。每场预热 24 刻后最多 400 刻，以背包出现猪肉为成功。动物行为和掉落有随机性，测试次序也有变化。原三场仍是缺省值。

四轮分别为旧版、曝光和小框初版、额外提前低头的实验版、过滤花朵并恢复原瞄准的最终版。提前低头没有在两场白天测试取得猪肉，未保留。中间实验只记录观察结果。每次攻击指令不一定命中。详见 [逐场记录](pig_lighting_results.csv)。

~~~bash
conda activate mc
export PYTHONPATH=. LIBGL_ALWAYS_SOFTWARE=1
xvfb-run -a python -u scripts/start_malmo_client.py scripts/pig_live_course.py WEIGHTS PARAMS OUT --palette PARAMS/pig_external.npy --seed 90453 --lanes night grove snow_far
python -m scripts.audit_pig_sequences ROOT PARAMS/pig_external.npy final.csv
python -m scripts.report_pig_sequences previous.csv final.csv by_seed.csv
~~~

OUT 需为新目录。previous.csv 需在 bab23f9 上用相同参数和回放运行 audit_pig_sequences 生成。

## 真实游戏连续回放

对相同 52 个种子的 33,226 帧运行旧新补框模块，逐帧比较坐标。旧有 201 个候选全部保留，新增 21 个，1356 占 18 个，6121 占 3 个。逐图复查新增框，都能看到猪或猪的一部分。连续帧可能重复同一目标。旧有人工复核的 11 帧 22 框按 IoU 至少 0.5 一对一匹配，从 13/22 到 15/22。其余画面没有完整标注，不能计算这 52 张地图的总体召回率或误报率。

## 实机结论

最终版 90453 三场均进入追猎，夜间第 32 刻进入追猎，第 384 刻获得 2 块猪肉。林间和雪地分别在第 8 和第 16 刻进入追猎，400 刻内均未拿肉。三轮带曝光修正的不同配置均在夜间取得猪肉，白天两个新场景均未成功。需继续区分击中、击退后重锁及掉落拾取三个阶段。本轮未证明自然地图上的拿肉成功率提升。
