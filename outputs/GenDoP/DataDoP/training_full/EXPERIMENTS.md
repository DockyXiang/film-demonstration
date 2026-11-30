# 示范库的对照实验

以下命令在本目录执行。先按仓库首页准备 DataDoP、特征、排序和数据划分。全量实验将验证镜头按来源隔离。同一个镜头与原版对比时共用随机种子，生成三次后先在镜头内取平均。

### 独立选择器和冻结适配器对照

独立选择器在 A 集的 19,314 个镜头上训练。每个查询按描述余弦相似度从其他来源选 32 条候选。选择器根据查询文本、候选运动直方图和文本相似度给示范分配权重。B 集的 3,508 个反馈镜头用于比较加权、等权等策略对目标运动直方图的恢复效果。

```bash
python shared_selector/prepare.py
python shared_selector/train.py
python shared_selector/evaluate.py
python shared_adapter/targets.py
```

下一步在 GenDoP 上从头训练小适配器，选择器保持冻结。将下列命令中的 `weighted` 分别换为 `self`、`uniform` 和 `weighted`，即可训练“只用本镜头真值”“等权示范”“冻结选择器加权示范”三组。训练与推理的修正强度均为 0.5。选择器校验使用刚完成训练的 `shared_selector/training.json` 和 `selector.pt` 的 SHA-256。

```bash
python shared_adapter/warm.py weighted
python shared_adapter/rounds.py weighted
python shared_adapter/evaluation.py weighted
```

三组评测都完成后运行 `python shared_adapter/evaluation.py compare`。正式验证同时读取同一划分的原版 GenDoP 采样和历史 mix 验证产物。先完成主实验的验证和论文指标评测。

### 平移 KL 对照

`kl_pilot/study.py` 在平移 token 上计算修正后分布相对冻结原版分布的反向 KL。`K0` 关闭 KL，`K1` 使用统一系数，`K2` 依据各阶段的示范方向一致度调节系数。统一和自适应两组按训练样本匹配平均系数。

| 实验 | 执行顺序 |
|---|---|
| 小规模对照 | `python kl_pilot/warm.py K2` → `python kl_pilot/rounds.py K2`，另两组将参数改为 `K0` 或 `K1`。运行 `python kl_pilot/evaluate.py --help` 查看评测参数。 |
| 全量 K2 | `python kl_pilot/warm.py K2 --full` → `python kl_full/train_rounds.py` → `python kl_full/evaluate_full_k2.py`。 |

### 历史动作对齐和训练反馈配方

| 目录 | 变量和输入 |
|---|---|
| `dgca_followup/rotation_anchor/`、`event_consistent/` | 动作阶段、旋转锚点及事件一致性，读取预先计算的示范分段和不同阶段的适配器。 |
| `dgca_followup/phase_from_start/` | 从初始化比较固定分段和预测分段，含暖启动及短程自生成检查。 |
| `dgca_followup/paired3_pilot/` | 从动作对齐检查点出发，按三个种子对齐参考误差，比较不同更新步数。 |
| `dgca_followup/update_timing/`、`per_draw_feedback/` | 集中或穿插自生成更新；在三次平均反馈之外加入各次采样与同种子原版的误差差值。 |
| `dgca_followup/event_text_guard/`、`paper_metrics/stage_probe/` | 对已生成的成对轨迹诊断动作、阶段语义及论文指标。 |
| `../../pilot1200/ablation_half/`、`../../pilot1200/aligned/` | 1,200 镜头小规模对照、示范损失检查、真实轨迹前缀和自生成前缀的逐步预测。 |

历史配方会校验划分、候选索引、检查点及相应生成产物的指纹。专属检查点和中间采样需在本地按相应前序训练生成；精确重算当时的数值还需要同一份输入和检查点。实际运行产生的报告在各实验自己的目录中。
