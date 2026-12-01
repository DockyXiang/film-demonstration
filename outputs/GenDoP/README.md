# GenDoP 示范选择与轻量适配器

第一次接手示范库，可先读[学生指南](../../demonstration_bank/README.md)，从一个可运行的镜头例子对照下面的正式训练流程。

历史 `mix` 用 DataDoP 的动作描述和首帧检索示范，训练选择器与适配器，冻结 GenDoP。每个训练镜头从其他来源的 A 集镜头中取 32 条候选。候选按 CLIP 文本余弦与首帧余弦的均值排序。训练时，示范权重由 75% 选择器 softmax 和 25% 等权组成。每条示范把 29 步平移和旋转分成三段，提供三组六维运动目标。

## 数据与训练

先完成仓库根目录的环境配置，并准备 GenDoP 发布权重与 CLIP ViT-B/32。本页命令均在 `outputs/GenDoP` 执行。按这个顺序从原始材料生成本地缓存。

```bash
python DataDoP/download.py
python pilot1200/scripts/prepare_data.py
python DataDoP/cache_features.py
python DataDoP/verify_features.py
python DataDoP/ranking/build_ranking.py index
python DataDoP/ranking/build_ranking.py retrieve
python DataDoP/training_full/warmup.py setup
```

`download.py` 下载固定版本的 28,971 个镜头，每个镜头包含首帧、描述、重建位姿。`prepare_data.py` 重建早期 1,200 个镜头的来源分组，全量划分沿用它的成员关系。全量特征以每四帧取一帧的方式将 120 帧变为 30 帧。`retrieve` 生成跨来源候选排名与训练所需的描述、图像和运动特征。`setup` 生成完整清单、A 集的有序示范索引，以及训练时使用的内存映射文件。

```bash
python DataDoP/training_full/paired_win/baselines.py
python DataDoP/training_full/dgca_followup/train_variant.py mix
```

第一条命令生成冻结原版的三次采样参考误差。第二条在 19,314 条 A 集轨迹上从头训练，使用 3,508 个反馈镜头。前 10 轮用真实前缀预测下一 token，最后两轮使用自生成轨迹和配对的原版参考误差。历史配方训练修正强度为 1.0，部署权重 `DataDoP/training_full/dgca_followup/mix/training/models/half.pt` 已写入 0.5 的推理强度。

## 验证

```bash
python DataDoP/training_full/paired_win/validation_baseline.py
python DataDoP/training_full/dgca_followup/calibrate_strengths.py validation --arm mix --alpha 0.5 --checkpoint DataDoP/training_full/dgca_followup/mix/training/round2/models/adapter.pt
python DataDoP/training_full/dgca_followup/paper_metrics/reproduce_baseline.py
python DataDoP/training_full/dgca_followup/paper_metrics/score_holdout.py
```

验证集由 B 中单独留出的 1,321 个镜头组成，和训练、反馈的来源隔离。综合误差为平均平移误差加平均朝向误差（度数除以 180），无效输出计 6。相同镜头在相同三个种子下平均后判定胜负。总体结果写入 `DataDoP/training_full/dgca_followup/validation/mix/summary.json`。论文四项沿用首个固定种子，另需 `weights/GenDoP/CLaTr/epoch99_motion.ckpt` 及上游评测模块，结果在 `DataDoP/training_full/dgca_followup/paper_metrics/scores_mix.json`。

## 推理

```bash
python inference/infer_mix.py --image frame.png --text "The camera moves to the right and then stops." --seed 173 --output trajectory.json
```

输入首帧和英文运镜描述，输出含 30 帧相机位姿的 JSON。推理只读取冻结模型、CLIP 和 `half.pt`，可用 `--checkpoint` 指定部署文件。外部仓库及权重的默认目录分别是项目根下的 `external/GenDoP` 与 `weights`，也可设置 `GENDOP_REPO`、`FILM_DEMO_WEIGHTS`。

使用同一份 `half.pt` 做纯提示词推理时，将 `--image frame.png` 换成 `--text-only`。这个模式把适配器的首帧特征设为零，保留适配器对文本条件下生成过程的修正。输出 JSON 的 `conditioning` 字段会记录该模式。历史验证使用真实首帧，纯提示词模式的效果需要单独评测。
