# 示范库怎么工作，怎样自己训练

本页对应 `main` 的历史 mix 主实验。**建库**产生一个索引，每个 A 集训练镜头对应 32 个有序的示范镜头 ID。**训练**学习两组参数：选择器决定这 32 条示范各占多少，适配器学习用这些示范提供的运动目标辅助预测。GitHub 提供建库、查询、训练与评测源码。真实镜头、候选表、特征缓存和训练生成的选择器权重在运行机器上准备。

## 先用一个镜头看懂权重

在仓库根目录运行以下两条命令。两次使用相同的目标镜头和候选，第二次把权重改为均分。只需 Python 标准库。

```powershell
python tools/demo_bank_walkthrough.py
python tools/demo_bank_walkthrough.py --selector-share 0
```

目标镜头是“向右平移，随后停住”。先看哪些镜头因为来自同一影片或反馈集而被排除，再看“全程匀速右移”和“右移后早停”各自的检索排名、最终权重。比较两次输出中“加权后的三段横移”的第三个数，它表示末段的平均横移量。“早停”的示范在这一段的横移量为零，它占的权重越高，加权结果就越接近停住。脚本里的相似度、选择器分数和横移量都是人工设定的，学生可以直接编辑 `SHOTS` 看结果如何变化。[教学脚本](../tools/demo_bank_walkthrough.py)

## 对照正式代码

| 环节 | 实际发生的计算 | 从哪里读起 |
|---|---|---|
| 提取每个镜头的特征 | CLIP 编码运镜文本和首帧。120 帧位姿每 4 帧取一帧，得到 30 个位姿。29 步相对运动按 10 / 10 / 9 分段，每段取平均局部平移 `dx, dy, dz` 和旋转向量 `rx, ry, rz`。 | [cache_features.py](../outputs/GenDoP/DataDoP/cache_features.py) · [trajectory](../outputs/GenDoP/pilot1200/scripts/extract_features.py) |
| 查找候选 | 排除同来源镜头，按文本余弦与首帧余弦的均值排序。保留属于 A 集的前 32 条。 | [build_ranking.py 的 compute_block](../outputs/GenDoP/DataDoP/ranking/build_ranking.py) · [warmup.py 的 prepare](../outputs/GenDoP/DataDoP/training_full/warmup.py) |
| 选择器分权 | 每个候选取 512 个文本匹配特征、512 个首帧匹配特征和 18 个标准化运动值。共享 MLP `1042 → 128 → 1` 打分，32 个分数一起做 softmax。 | [train_adapters.py 的 Selector](../outputs/GenDoP/pilot1200/scripts/train_adapters.py) |
| 产生辅助目标 | 每个权重为 `0.75 × 选择器概率 + 0.25 / 32`。把 32 条示范的三段六维运动按权重相加，得到目标镜头的 `3 × 6` 辅助目标。 | [混合权重公式](../outputs/GenDoP/DataDoP/training_full/dgca_followup/mix_weights.py) · [DemonstrationTargets.bind](../outputs/GenDoP/DataDoP/training_full/dgca_followup/train_variant.py) |
| A 集训练，B 集反馈 | 前 10 轮用 A 镜头自身的真实 token 算交叉熵，适配器预测的运动与示范目标算 `0.15 × Smooth L1`。每 5 个 A 批次做一步可微的虚拟适配器更新，用这一步之后的 B 批次交叉熵更新选择器。末尾 2 轮用自生成前缀，B 集每 4 个 A 批次用基于轨迹误差的策略损失更新选择器。 | [warmup.py 的 fit](../outputs/GenDoP/DataDoP/training_full/warmup.py) · [closedloop.py 的 train](../outputs/GenDoP/DataDoP/training_full/closedloop.py) |

以“右移再停”为例，训练集不会给某条示范标注“应该占 40%”。选择器通过反馈学习：如果按当前分配做一步适配器更新后，反馈镜头的损失改善，梯度会沿这一步更新传回选择器。最终部署读取 GenDoP 和 `half.pt`。32 条示范及其权重只参与训练。[推理入口](../outputs/GenDoP/inference/infer_mix.py)

## 用自己的实验目录从头训练

以下命令使用已配置的训练环境，在仓库根目录开始。先按[主实验的数据准备步骤](../outputs/GenDoP/README.md#数据与训练)完成 DataDoP 下载、特征提取、`build_ranking.py index`、`retrieve` 和 `warmup.py setup`。正式配方使用固定划分：19,314 个 A 镜头，3,508 个反馈镜头，另有 1,321 个验证镜头。手上的数据若来自其他数据集，需要适配镜头字段、来源划分和候选索引。

```powershell
cd outputs/GenDoP
python DataDoP/ranking/inspect_mix.py --index-only --limit 8
python DataDoP/training_full/paired_win/baselines.py
python DataDoP/training_full/dgca_followup/train_variant.py mix --selector-share 0.75 --output-dir runs/mix75
```

第一条 Python 命令从本机生成的 `train_references.csv` 显示第一个 A 镜头的前 8 条候选。第二条准备原版 GenDoP 的配对参考误差，同一划分可以复用。最后一条从头训练选择器和适配器，训练配置写入 `runs/mix75/protocol.json`。`runs/mix75/training/round2/models/selector_training_only.pt` 是最终选择器，`runs/mix75/training/models/half.pt` 是部署适配器。

保持当前目录，训练后可以查看同一镜头真正学出的权重。`--limit 8` 只限制显示行数，辅助目标仍按全部 32 条计算。在脚本名后加一个本地清单里的 A 集镜头 ID，即可指定目标镜头。

```powershell
python DataDoP/ranking/inspect_mix.py --selector runs/mix75/training/round2/models/selector_training_only.pt --order mix --limit 8
```

作第一次改动时，可以保留候选、划分和训练预算，只把选择器占比从 `0.75` 调成 `0.5`。这个参数控制示范分权，适配器的部署强度由导出的 `half.pt` 决定。每个实验用单独的输出目录，查看新权重时把同一个 `--selector-share` 传给查询脚本。

```powershell
python DataDoP/training_full/dgca_followup/train_variant.py mix --selector-share 0.5 --output-dir runs/mix50
python DataDoP/ranking/inspect_mix.py --selector runs/mix50/training/round2/models/selector_training_only.pt --selector-share 0.5 --limit 8
```

如果研究问题是“只训练一个独立于 GenDoP 的选择器，能否比等权找得更准”，仓库也保留了单独的 `shared_selector` 实验。它使用文本召回和运动直方图，有自己的训练与评测入口。[独立选择器实验说明](../outputs/GenDoP/DataDoP/training_full/EXPERIMENTS.md)

学生提交自己的实现时，从最新 `main` 用 `git switch -c student/your-name-demo-bank` 建分支，将 `your-name` 换成自己的名字。提交改动的源码和说明后，用 `git push -u origin HEAD` 推送自己的分支。
