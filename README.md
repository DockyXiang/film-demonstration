# Film Demonstration

这个项目研究一个问题：训练相机轨迹生成模型时，相似镜头的真实运动能否给目标镜头提供额外监督，并让模型在部署时脱离示范库？

主实验使用冻结的 GenDoP。训练时，从 DataDoP 训练库检索示范，选择器给示范分配权重，小适配器学习修正 GenDoP 的轨迹 token 分数。推理时只加载原版生成器和训练好的适配器，输入首帧、运动描述和随机种子即可生成相机轨迹。

| 目录 | 用途 |
|---|---|
| [GenDoP 主实验](outputs/GenDoP/) | DataDoP 数据准备、特征缓存、示范检索、选择器与适配器训练、反馈与评测 |
| [Path–Tempo](outputs/PathTempo_pilot/) | 空间路径与时间进度分解、停顿与转弯控制的小规模研究 |
| [上游兼容补丁](patches/gendop-geometry-ids.patch) | 让 GenDoP 使用与发布权重对应的几何编号，并支持本地文本编码配置 |

### 准备 GenDoP

在本仓库根目录运行下列命令。上游固定在实验使用的提交，补丁可在干净检出上直接应用。

```bash
git clone https://github.com/3DTopia/GenDoP.git external/GenDoP
git -C external/GenDoP checkout 26099d0b5bdb5307701fd81cb41ab2ff0acea0c8
git -C external/GenDoP apply ../../patches/gendop-geometry-ids.patch
```

用与显卡驱动匹配的 PyTorch 环境安装 GenDoP 所需依赖。生成器默认读取 `weights/GenDoP/text_motion.safetensors`，首帧编码使用 `weights/clip/ViT-B-32.pt`。离线文本编码需要 `weights/GenDoP/sd21/tokenizer/` 及 `weights/GenDoP/sd21/text_encoder/config.json`。计算 CLaTr 相关指标时还需要其评测权重。相机位姿、数据清单、特征缓存和各实验检查点在运行机器上准备或生成。[GenDoP 官方项目](https://github.com/3DTopia/GenDoP) · [发布权重](https://huggingface.co/Dubhe-zmc/GenDoP) · [DataDoP](https://huggingface.co/datasets/Dubhe-zmc/DataDoP) · [CLIP](https://github.com/openai/CLIP)

### 历史 mix 配方

每个训练镜头使用 32 条候选示范，以 75% 的选择器权重和 25% 的均匀权重混合。先用真实轨迹前缀训练 10 轮，再用自生成轨迹进行 2 轮反馈更新。这个历史版本的训练强度为 1.0，部署权重 `half.pt` 已包含 0.5 强度。训练、反馈、验证分别使用 19,314、3,508、1,321 个镜头；验证时先对同镜头的三个配对种子求平均，再比较镜头胜负。
