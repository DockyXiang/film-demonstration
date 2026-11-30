# Path–Tempo 研究实验

这些实验检验沿已知路径改变节奏能否保留几何，以及文字能否控制起步、停顿和转弯时刻。实验输出写入各脚本所在目录。

先按仓库首页准备 DataDoP 原始镜头与划分。默认输入为 `../GenDoP/DataDoP/shots/` 和 `../GenDoP/DataDoP/training_full/data/manifest.csv`。已有其他数据目录可设置 `FILM_DEMO_DATADOP`，独立划分可设置 `PATH_TEMPO_MANIFEST`（几何实验还会读取清单同目录的 `split_audit.json`）。CLIP 编码实验使用 `weights/clip/ViT-B-32.pt`，可用 `FILM_DEMO_WEIGHTS` 指定权重根目录。

从本目录执行下表的脚本。每行从左到右执行。

| 想验证什么 | Python 入口 |
|---|---|
| 对 48 个真实镜头改变快慢和停顿 | `python geometry.py` |
| 冻结 GenDoP，只替换节奏词，与生成后重定时比较 | `python prompt_probe.py` → `python retime.py` |
| 真实描述预测起步、停顿的进度曲线 | `python learn_stop.py` |
| 120 训练、30 测试，比较直接回归和路径节奏分解 | 完成上一行，再运行 `python compare120/train.py`、`python compare120/preview.py` |
| 150 条单转弯路线，比较四种等预算解码器 | 完成 120 镜头实验，再依次运行 `python turn150/turn_data.py`、`python turn150/train_turn.py`、`python turn150/measure.py` |

单转弯模型的外推实验依次运行 `turn150/new_rule_example/` 下的 `run.py`、`compare_joint.py`、`off_grid.py 20 80` 和 `plot_numeric_paths.py`。随后运行 `python turn150/two_bends/experiment.py` 评估双转弯路线，`plot_four_methods.py` 和 `plot.py` 可据此绘图。以上转弯测试中的 DirSpeed 是本项目实现的等预算对照。
