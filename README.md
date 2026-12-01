# Film Demonstration

训练相机轨迹生成模型时，相似镜头的真实运动能否给目标镜头提供额外监督，并让模型在部署时脱离示范库？这个仓库给出了示范选择、适配器训练与镜头级验证的实现。

主实验使用冻结的 GenDoP。训练时，从 DataDoP 训练库检索示范，选择器给示范分配权重，小适配器学习修正 GenDoP 的轨迹 token 分数。推理时只加载原版生成器和训练好的适配器，输入首帧、运动描述和随机种子即可生成相机轨迹。

**想了解或修改示范库，从这里开始。** 在仓库根目录运行 `python tools/demo_bank_walkthrough.py`，可以看到“向右平移再停住”的镜头怎样筛候选、分权重、形成三段运动目标。这个例子只需 Python 标准库。正式代码的对应位置、真实数据建库和从头训练命令见[示范库学生指南](demonstration_bank/README.md)。

### 学生快速开始 · Windows 推理

用有仓库访问权限的 GitHub 账号克隆 `main`。准备好 64 位 Python 3.11–3.13（终端能运行 `python`）、Git，以及驱动支持 CUDA 12.8 的 NVIDIA 显卡。在 PowerShell 运行：

```powershell
git clone https://github.com/DockyXiang/film-demonstration.git
cd film-demonstration
.\setup.cmd
.\run.cmd mix --text-only
```

仓库自带本实验训练好的 [mix 适配器](weights/mix/half.pt)。首次安装会准备独立 Python 环境、固定版本的 GenDoP 源码、约 2.50 GB 的公开模型文件及 CUDA 版 PyTorch 等依赖。推理无需 DataDoP，安装完成后可离线运行。已有本仓库的同学可在 `main` 执行 `git pull --ff-only` 后从 `setup.cmd` 开始。

编辑 [prompt.txt](prompt.txt) 修改英文运镜描述。运行 `.\run.cmd mix` 使用示例首帧，`.\run.cmd gendop` 运行原版文本模型。每次的位姿 JSON 和预览 PNG 放在 `outputs/camera_runs/`。可以对照仓库中的[纯提示词预览](examples/mix_text_only/mix_traj.png)和[30 帧位姿样例](examples/mix_text_only/mix_transforms_pred.json)查看输出格式。自选首帧和权重的命令见[本机使用说明](本机使用.md)。

| 目录 | 用途 |
|---|---|
| [GenDoP 主实验运行说明](outputs/GenDoP/README.md) | DataDoP 数据准备、特征缓存、示范检索、选择器与适配器训练、反馈与评测 |
| [历史对照和消融](outputs/GenDoP/DataDoP/training_full/EXPERIMENTS.md) | 独立共享选择器、示范加权、逐轨迹反馈和 KL 约束等研究配方 |
| [Path–Tempo 运行说明](outputs/PathTempo_pilot/README.md) | 空间路径与时间进度分解、停顿与转弯控制的小规模研究 |
| [上游兼容补丁](patches/gendop-geometry-ids.patch) | 让 GenDoP 使用与发布权重对应的几何编号，并支持本地文本编码配置 |

学生的三组节奏对照放在 [student-demo 分支](https://github.com/DockyXiang/film-demonstration/tree/student-demo/student_demo)。

### 手动准备与训练

在本仓库根目录运行下列命令。上游固定在实验使用的提交，补丁可在干净检出上直接应用。

```bash
git clone https://github.com/3DTopia/GenDoP.git external/GenDoP
git -C external/GenDoP checkout 26099d0b5bdb5307701fd81cb41ab2ff0acea0c8
git -C external/GenDoP apply ../../patches/gendop-geometry-ids.patch
```

如需训练和复算指标，在单独的训练环境中安装适配本机 CUDA 的 `torch` 和 `torchvision`，再运行 `python -m pip install -r requirements.txt`。可通过 `GENDOP_REPO` 指向已应用补丁的源码目录，通过 `FILM_DEMO_WEIGHTS` 指向外部权重根目录。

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

历史 mix 在使用真实首帧的验证中胜过原版 717 / 1,321 个镜头（54.28%），平均综合误差由 0.49017 降至 0.47945。论文四项使用第一个固定种子计算。仓库提供[镜头胜率与误差汇总](reports/mix/validation.json)和[论文四项原始汇总](reports/mix/paper_metrics.json)，复算这些指标需要 DataDoP 的参考轨迹。
