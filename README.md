# 学生任务 · 示范能否改善镜头的停顿节奏？

从 [student_demo 的实验说明](student_demo/README.md) 开始。使用老师分发的两个输入文件，可以在 CPU 上比较原始 `mix`、固定停顿规则和匹配示范三组，再找出一个改善和一个退步的镜头。主研究代码的正式入口在 [main 分支](https://github.com/DockyXiang/film-demonstration/tree/main)。

## 主实验背景

训练相机轨迹生成模型时，相似镜头的真实运动能否给目标镜头提供额外监督，并让模型在部署时脱离示范库？这个仓库给出了示范选择、适配器训练与镜头级验证的实现。

主实验使用冻结的 GenDoP。训练时，从 DataDoP 训练库检索示范，选择器给示范分配权重，小适配器学习修正 GenDoP 的轨迹 token 分数。推理时只加载原版生成器和训练好的适配器，输入首帧、运动描述和随机种子即可生成相机轨迹。

| 目录 | 用途 |
|---|---|
| [GenDoP 主实验运行说明](outputs/GenDoP/README.md) | DataDoP 数据准备、特征缓存、示范检索、选择器与适配器训练、反馈与评测 |
| [历史对照和消融](outputs/GenDoP/DataDoP/training_full/EXPERIMENTS.md) | 独立共享选择器、示范加权、逐轨迹反馈和 KL 约束等研究配方 |
| [Path–Tempo 运行说明](outputs/PathTempo_pilot/README.md) | 空间路径与时间进度分解、停顿与转弯控制的小规模研究 |
| [上游兼容补丁](patches/gendop-geometry-ids.patch) | 让 GenDoP 使用与发布权重对应的几何编号，并支持本地文本编码配置 |

学生的三组节奏对照放在 [student-demo 分支](https://github.com/DockyXiang/film-demonstration/tree/student-demo/student_demo)。

### 准备 GenDoP

在本仓库根目录运行下列命令。上游固定在实验使用的提交，补丁可在干净检出上直接应用。

```bash
git clone https://github.com/3DTopia/GenDoP.git external/GenDoP
git -C external/GenDoP checkout 26099d0b5bdb5307701fd81cb41ab2ff0acea0c8
git -C external/GenDoP apply ../../patches/gendop-geometry-ids.patch
```

先安装适配本机 CUDA 的 `torch` 和 `torchvision`，再运行 `python -m pip install -r requirements.txt`。已有 GenDoP 环境可直接复用，通过 `GENDOP_REPO` 指向已应用补丁的源码目录，通过 `FILM_DEMO_WEIGHTS` 指向外部权重根目录。

生成器默认读取 `weights/GenDoP/text_motion.safetensors`，首帧编码使用 `weights/clip/ViT-B-32.pt`。离线文本编码需要 `weights/GenDoP/sd21/tokenizer/` 及 `weights/GenDoP/sd21/text_encoder/config.json`。计算 CLaTr 相关指标时还需要其评测权重。相机位姿、数据清单、特征缓存和各实验检查点在运行机器上准备或生成。[GenDoP 官方项目](https://github.com/3DTopia/GenDoP) · [发布权重](https://huggingface.co/Dubhe-zmc/GenDoP) · [DataDoP](https://huggingface.co/datasets/Dubhe-zmc/DataDoP) · [CLIP](https://github.com/openai/CLIP)

### 历史 mix 配方

```mermaid
flowchart LR
    A["训练镜头的描述和首帧"] --> B["从 A 库检索 32 条示范"]
    B --> C["选择器加权示范的三段运动"]
    C --> D["训练适配器"]
    E["训练镜头的真实轨迹"] --> D
    F["生成轨迹与反馈误差"] --> D
    D --> H["部署适配器"]
    G["新镜头的描述和首帧"] --> I["冻结的 GenDoP 与部署适配器"]
    H --> I
    I --> J["相机轨迹"]
```

每个训练镜头使用 32 条候选示范，以 75% 的选择器权重和 25% 的均匀权重混合。先用真实轨迹前缀训练 10 轮，再用自生成轨迹进行 2 轮反馈更新。这个历史版本的训练强度为 1.0，部署权重 `half.pt` 已包含 0.5 强度。训练、反馈、验证分别使用 19,314、3,508、1,321 个镜头；验证时先对同镜头的三个配对种子求平均，再比较镜头胜负。
