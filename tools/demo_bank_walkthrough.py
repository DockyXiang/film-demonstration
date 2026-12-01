"""用人工示例重走历史 mix 的示范检索和加权过程，只需 Python 标准库。

文本/首帧余弦和选择器 logits 都是手填的教学输入。真实检索见
DataDoP/ranking/build_ranking.py，混合权重见 dgca_followup/train_variant.py。
"""
import argparse
from dataclasses import dataclass
from math import exp


@dataclass(frozen=True)
class Shot:
    name: str
    split: str
    source: str
    text_cosine: float
    image_cosine: float
    logit: float
    dx: tuple[float, float, float]  # 前、中、后三段各自的平均每步横移

    @property
    def similarity(self):
        return (self.text_cosine + self.image_cosine) / 2


QUERY_SOURCE = "film-1"
SHOTS = (
    Shot("同片另一个镜头", "A", QUERY_SOURCE, .99, .99, 2.0, (.07, .03, 0)),
    Shot("反馈集的右移",   "B", "film-2",     .98, .97, 2.0, (.07, .03, 0)),
    Shot("全程匀速右移",   "A", "film-3",     .95, .91, 0.2, (1/29, 1/29, 1/29)),
    Shot("右移后早停",     "A", "film-4",     .94, .86, 2.0, (.075, .025, 0)),
    Shot("右移后慢刹",     "A", "film-5",     .88, .84, 0.9, (.05, .04, 1/90)),
    Shot("全程向左移动",   "A", "film-6",     .61, .65, -0.8, (-1/29, -1/29, -1/29)),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=3, help="教学例取前几条候选，历史 mix 取 32 条")
    parser.add_argument("--selector-share", type=float, default=.75, help="选择器权重所占比例，0 表示均分")
    args = parser.parse_args()
    if not 0 <= args.selector_share <= 1:
        parser.error("--selector-share 应在 0 到 1 之间")

    print("目标镜头 A 来自 film-1，描述为“向右平移，随后停住”。")
    print("本例的余弦相似度、选择器分数和三段横移量均为人工设定。")
    eligible = []
    for shot in SHOTS:
        if shot.split != "A":
            print(f"跳过“{shot.name}”，仅 A 集提供示范。")
        elif shot.source == QUERY_SOURCE:
            print(f"跳过“{shot.name}”，与目标来自同一影片。")
        else:
            eligible.append(shot)
    if not 1 <= args.top_k <= len(eligible):
        parser.error(f"--top-k 应在 1 到 {len(eligible)} 之间")
    ranked = sorted(eligible, key=lambda shot: shot.similarity, reverse=True)
    print("\n按文本与首帧余弦的均值排序")
    for rank, shot in enumerate(ranked, 1):
        kept = "入选" if rank <= args.top_k else "超出候选数"
        print(f"{rank}. {shot.name}  ({shot.text_cosine:.2f} + {shot.image_cosine:.2f}) / 2"
              f" = {shot.similarity:.2f}  {kept}")

    chosen = ranked[:args.top_k]
    peak = max(shot.logit for shot in chosen)
    scores = [exp(shot.logit - peak) for shot in chosen]
    denominator = sum(scores)
    uniform = 1 / len(chosen)
    target = [0.0, 0.0, 0.0]
    print(f"\n每条最终权重 = {args.selector_share:.0%} × softmax + {1 - args.selector_share:.0%} × 均分")
    for shot, score in zip(chosen, scores):
        probability = score / denominator
        weight = args.selector_share * probability + (1 - args.selector_share) * uniform
        print(f"{shot.name}  logit {shot.logit:.1f}  softmax {probability:.1%}"
              f"  均分 {uniform:.1%}  最终 {weight:.1%}  三段横移 {tuple(round(x, 4) for x in shot.dx)}")
        for phase, dx in enumerate(shot.dx):
            target[phase] += weight * dx

    print("\n加权后的三段横移（每步均值）", tuple(round(x, 4) for x in target))
    print("这里展示横移一个分量。正式训练用 A 集统计量标准化三段六维运动，再把加权结果作为适配器运动预测的辅助目标。")
    print("目标镜头自己的轨迹 token 仍提供主监督。试着用 --selector-share 0 查看均分时的变化。")


if __name__ == "__main__":
    main()
