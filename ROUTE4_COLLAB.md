# 路线四｜分支与协作规范

**[本轮 B、C 视觉任务与接口](ROUTE4_BC_TASKS.md)**　从 `route4/unified` 拉取。B 负责目标检测，C 负责地形感知，A 负责调度与整合。此前分工和分支说明留作历史参考。

先看 [三人分工](ROUTE4_HANDOFF.md) · [评测规范](ROUTE4_EVAL.md) · [路线四方案](runs/route4/PLAN.md)。团队仓库为 [jenny-cyj/Homework2-MC](https://github.com/jenny-cyj/Homework2-MC)。仓库公开，勿上传凭据、私人路径、课程安装包、数据集、模型权重和回放。

## 1. 分支怎么用

| 分支 | 负责人 | 改动范围 |
|---|---|---|
| `main` | A 负责合并 | 共同起点和验证后的稳定版本 |
| `route4/control` | A | 新版控制器、探索、脱困、技能衔接、提交入口 |
| `route4/vision` | B | 数据转换、标注、检测器、训练与推理测试 |
| `route4/evaluation` | C | 版本选择、消融、逐局统计、回放与评测测试 |

改代码时切到自己的分支。只跑实验时用指定提交即可。每轮对照由 C 记录实际运行的提交号和权重哈希。不要三个人各用自己最新代码来拼一张对比表。需要改共用接口时先在组里发输入、输出和示例，再一起更新调用方。禁止修改 `survive_day/` 和 `mc_rl/tasks.py`。

## 2. 第一次拉取

以下命令适用于队友新克隆的目录。先确认 GitHub 账号有团队仓库写权限，A 可在仓库设置中检查协作者。只执行自己对应的一条切换命令。

```bash
git clone https://github.com/jenny-cyj/Homework2-MC.git
cd Homework2-MC
git remote -v
git switch --track origin/route4/vision       # B
# git switch --track origin/route4/evaluation # C
# git switch --track origin/route4/control    # A 新克隆时
```

**A 现有工作区是例外。** 团队远程名为 `new`，`origin` 指向老师仓库。用 `git switch route4/control` 切到已建的本地分支，下面命令中的 `origin` 都换成 `new`。已有本地分支直接 `git switch 分支名` 即可。

## 3. 获取单独传输的材料

把收到的包放在仓库根目录的 `runs/transfer/`，从项目根目录执行。仅在首次搭建时解压，已有实验请先检查同名文件。组内按需发送，别把压缩包提交到 Git。

| 谁需要 | 文件 | 内容 |
|---|---|---|
| B、C | `BC-shared.tar.gz` | 树干 CNN、512 BC 权重，原型对比所需原始记录、回放和校验信息 |
| B | `B-vision.zip` | 160 局示范的 ready 分片、训练和验证图像数组、土壤负样本 |
| B、C | `SHA256SUMS` | 两个包的校验值 |
| 没装 MineRL 的成员 | `minerl-0.4.4-cp38-cp38-linux_x86_64.whl` | 适用于 Linux x86_64、Python 3.8。安装步骤见 [环境说明](README.md) |

```bash
(cd runs/transfer && sha256sum --check --ignore-missing SHA256SUMS)
tar -xzf runs/transfer/BC-shared.tar.gz
# 只有 B 需要执行下一条
# python -m zipfile -e runs/transfer/B-vision.zip .
OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_woodland.py
python runs/route4/report.py
# B 再运行检测复核
# python runs/route4/check.py
```

核对收到的每个包都有 OK。共用包应在 Linux 文件系统中用 tar 解压，保留回放硬链接。报告脚本复核 20 局旧结果，不启动游戏。B 的检测复核需要图像数组。新实验统一放到独立输出目录，避免覆盖历史记录。两个包均为组内研发材料，不随课程作业提交。

## 4. 日常开发与合并

先保存手头的改动，在自己的分支上同步。下面以 B 为例。

```bash
git status -sb
git fetch origin
git merge --ff-only origin/route4/vision
git merge origin/main
# 完成开发后，逐个添加相关源码和测试
git add -p
# 新文件要另用 git add 指定文件名
git diff --cached --stat
git diff --cached --check
OMP_NUM_THREADS=1 python -m unittest discover -s tests
git commit -m "视觉：说明本次具体修改"
git push origin HEAD:route4/vision
```

- 若同步或合并报冲突，先停下来和文件负责人确认。不要强推或覆盖别人的提交。新脚本建议放 `scripts/`，模型放 `mc_rl/`，测试放 `tests/`。`runs/` 默认忽略，已纳入版本管理的旧脚本仍会跟踪修改。别对整个实验目录强制添加。
- 在 GitHub 上提 Pull Request，目标选 **团队仓库的 main**，另一人复核，A 合并。保留三条长期分支，合并后各自同步。这里只约定组内流程，未设置平台强制保护。
- 联调前 A 合并需要一起运行的代码，C 从同一提交跑对照。评测脚本也要记录版本。用 `git rev-parse HEAD`、`git status --short` 和 `sha256sum 权重文件` 核对。发现未提交改动先查清，别把它当作已发布版本。
- 大文件更新时单独发送新包和校验值，注明对应提交、解压位置和是否兼容原接口。保留上轮权重。回放和实验日志按需分享。

### PR 和实验交接模板

```text
负责人 / 分支 / 提交号
改动内容与影响的接口
运行命令、依赖、数据和权重版本
测试结果、地图列表、成功局数 / 总局数
回放位置、失败样例、已知限制
需要谁复核或接手
```
