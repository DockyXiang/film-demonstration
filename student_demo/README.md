# 示范节奏小实验

**给学生的问题**　同一条相机路径上，借来另一个镜头的节奏，能不能更准确地停下或起步？

### 用已有小包直接跑

将小包 `demo_tempo/data/` 中的 `cases.json` 和 `mix_paths.npz` 拷到本目录的 `data/`。在本目录用 Python 3.10 或更新版本执行以下命令，CPU 即可。

```bash
python -m pip install -r requirements.txt
python run.py
```

三组复用每个镜头的三条冻结 `mix` 轨迹。程序按输入轨迹的累计平移路程重新取样，同步插值朝向，保留首尾位姿。

| 组 | 节奏怎么来 |
|---|---|
| `mix` | 使用原来生成的 30 帧。 |
| `rule` | 在开头或结尾停留镜头时长的 25%，其余时间匀速。 |
| `demo` | 从 32 条候选里取排名最高且停顿顺序相同的有效示范，移用其累计路程进度。缺少匹配时沿用 `mix`。 |

`results/summary.csv` 汇总三组综合误差和逐镜头胜数。综合误差为平均位置误差加平均朝向误差（度数除以 180）。`results/per_shot.csv` 给出描述、示范和起停误差，用累计平移的 5% 和 95% 分别近似起步和停下。`demo_early_late_pct` 的正值表示偏晚，负值表示偏早，单位为镜头时长的百分比。每个镜头先平均三个种子再比较，解码失败的生成计 6 分。

**学生交付**　提交汇总表，在逐镜头表中各找一个改善和退步的例子，解释借来的节奏是否合适。想验证新的示范选法，可从 `methods.py` 中的 `select_demo` 入手。评分代码在 `metrics.py`。

### 从主实验重新准备输入

先按照主仓库说明准备 [DataDoP](https://huggingface.co/datasets/Dubhe-zmc/DataDoP) 镜头、训练划分、GenDoP 环境、CLIP 权重及训练生成的 `half.pt`。在本目录、使用主实验的 Python 环境执行：

```bash
python prepare/prepare_cases.py
python prepare/prepare_mix.py
python run.py
```

第一步从原划分的 3,508 个反馈镜头里按描述抽取 24 个不同来源镜头，先动后停、先停后动各 12 个。在 A 库 19,314 个镜头中按 CLIP 文本相似度筛选前 32 条示范；主实验的检索同时利用文本和首帧。参考位姿只参与评分。第二步用 CUDA、每个镜头的描述和首帧运行冻结的 `mix`，生成三个种子的轨迹。运行两条准备命令时加 `--help` 可查看镜头目录、权重和输出路径参数。
