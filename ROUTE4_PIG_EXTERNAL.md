# 外部图片与远景猪补框实验

基于 route4/prey-u1 的 ed2790d。只在传入 pig_external.npy 时启用，旧版 pig_palette.npy 行为保持不变。新表前 2048 项是原始颜色表，后 32768 项是按 RGB 各 5 位量化的颜色支持表。没有重新训练 YOLO。对阴影中的极小候选要求距原猪框中心每轴不超过 48 像素，夜间偏蓝目标额外检查色差与连通面积。

## 数据

[twoturtles/minecraft-mobs](https://huggingface.co/datasets/twoturtles/minecraft-mobs/tree/a692d651805beaa37972f673ce93f4ef4b8c6394)，数据卡列 MIT。408 张 640 方图，55 张含猪，共 62 个猪框。解码后 SHA-256 去重，未发现完全重复图片。未排除同场景近邻帧。图片不入库。

- 341 张视频帧中 32 张含猪，34 个猪框用于拟合。中心半宽半高作为正样本，所有猪框外像素作为背景，可能包括漏标。
- 45 张时间戳截图与 22 张帧号在 [100000,110000) 的视频帧未参与最终表拟合。分组、阈值开发时看过样例和评测结果，作为开发对照，不代表独立盲测。
- 512 输入下最小外部原图猪框长边约 31 像素。另将含猪图整体缩到 128 后放进 512 黑底左上角，模拟远景。此项不代表真实远景。

## 结果

使用 IoU 至少 0.50 一对一匹配。本地完整检测链使用同一批 YOLO 候选，初次发现阈值 0.30。20 帧每八帧抽取一次，三张开发地图。

|地图|旧版命中|新版命中|全部未匹配框，旧 / 新|
|---|---|---|---|
|6238 雪地|4/5|4/5|2 / 2|
|6245 林缘|2/2|2/2|1 / 1|
|6246 猪群|6/10|7/10|1 / 1|
|合计|12/17|13/17|4 / 4|

未匹配框可能含未标注的其他动物。历史验证、留出、蘑菇、黑羊、石墙各组命中数和未匹配数均未变。额外 52 种子 339 帧单独扫描补框模块，旧新 CSV 哈希相同，均 2 个框。未完整标注，无法计算召回率。

外部只评估小猪补框模块。未参与拟合的两组合计，512 输入命中 8/28 保持不变，未匹配 11 个保持不变。模拟远景从 14/28 提高到 16/28，未匹配均为零。拟合组 512 输入及模拟远景各多 1 个未匹配框。没有重跑真实拿肉试验，不能外推捕猎成功率。

## 复现

将上述版本 annotations.json 存成 DATA/annotations_ext.json，images 下 PNG 存到 DATA/mobs/。ROOT 是本地 Homework2-MC 数据目录。使用 ROUTE4_PIG_MAPS.md 里的初始化方法，把 pig_palette 参数指向 pig_external.npy 即可。需要旧版 prey_verify.npz 和本地 TorchScript 模型。

~~~bash
python -m scripts.pig_external DATA pig_palette.npy pig_external.npy ROOT
python -m scripts.eval_pig_maps ROOT prey_verify.npz pig_palette.npy old.csv
python -m scripts.eval_pig_maps ROOT prey_verify.npz pig_external.npy new.csv
python -m scripts.scan_pig_maps ROOT pig_external.npy scan.csv
python -m unittest discover -s tests -p 'test_prey*.py'
~~~

pig_external.npy SHA-256 为 1DF3C6731F89A32EEE9BE6BFB3DEDB3C8F697189852CBBE362A3D8522D013960。
