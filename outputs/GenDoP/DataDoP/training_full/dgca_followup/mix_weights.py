"""Combine learned demonstration probabilities with an equal share per candidate."""

DEFAULT_SELECTOR_SHARE = 0.75


def mix_demo_weights(weights, selector_share=DEFAULT_SELECTOR_SHARE):
    return selector_share * weights + (1 - selector_share) / weights.shape[-1]
