"""DGCA with either fixed thirds or prefix-conditioned soft event phases."""
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "pilot1200/scripts"))
from train_adapters import Adapter, Selector, atomic_checkpoint

ALPHA = 0.5
TOKEN_COUNT = 300
FORMAT = "dgca-phase-adapter-v1"


class PhaseAdapter(Adapter):
    """The returned token-logit residual includes the deployment strength."""

    def __init__(self, width=128, learned_phase=True, alpha=ALPHA):
        if alpha != ALPHA:
            raise ValueError("This experiment uses a fixed strength of 0.5.")
        super().__init__(width)
        self.width = width
        self.learned_phase = learned_phase
        self.alpha = alpha
        self.phase_head = nn.Linear(width, 3)
        nn.init.zeros_(self.phase_head.weight)
        nn.init.zeros_(self.phase_head.bias)
        self.register_buffer("stage_centres", torch.tensor([.5, 1.5, 2.5]) / 3, persistent=False)

    def _phase_features(self, h, visual, token_positions):
        positions = token_positions.to(device=h.device, dtype=torch.long)
        image = F.normalize(visual.float(), dim=-1) * math.sqrt(512)
        context = self.hidden(h.float()) + self.image(image)[:, None]
        common = context + self.slot(positions.remainder(10))
        # Both paired arms train the same phase head. Only routing the prediction
        # to the generation head differs. Initial argmax switches at 100 and 200.
        clock = (positions.to(context.dtype) + .5) / TOKEN_COUNT
        clock_logits = -12 * (clock[:, None] - self.stage_centres).square()
        logits = self.phase_head(F.gelu(context)) + clock_logits
        if self.learned_phase:
            probabilities = logits.softmax(-1)
            phase_feature = probabilities @ self.phase.weight
        else:
            stage = torch.div(positions.clamp_min(0), 100, rounding_mode="floor").clamp_max(2)
            phase_feature = self.phase(stage)
            probabilities = F.one_hot(stage, num_classes=3).to(context.dtype).expand(h.shape[0], -1, -1)
        return self.fuse(common + phase_feature), logits, probabilities

    def token_features(self, h, visual, token_positions):
        return self._phase_features(h, visual, token_positions)[0]

    def phase_probabilities(self, h, visual, token_positions):
        return self._phase_features(h, visual, token_positions)[2]

    def predict_with_phase(self, h, visual, token_positions):
        features, logits, _ = self._phase_features(h, visual, token_positions)
        hint = self.hint(features)
        raw = self.correction(torch.cat((features, hint), dim=-1))
        return F.pad(self.alpha * raw, (3, 0)), hint, logits

    def predict(self, h, visual, token_positions):
        delta, hint, _ = self.predict_with_phase(h, visual, token_positions)
        return delta, hint


def phase_loss(logits, phase_labels, mask=None):
    """Supervise the same planned event phases in both experimental arms."""
    if mask is not None:
        logits, phase_labels = logits[mask], phase_labels[mask]
    return F.cross_entropy(logits.float().reshape(-1, 3), phase_labels.long().reshape(-1))


def save_phase_adapter(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_checkpoint(dict(format=FORMAT, width=model.width, alpha=model.alpha,
                           learned_phase=model.learned_phase, state_dict=model.state_dict()), path)


def load_phase_adapter(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["format"] != FORMAT or ck["alpha"] != ALPHA:
        raise ValueError("Incompatible model format or residual strength")
    model = PhaseAdapter(ck["width"], ck["learned_phase"], ck["alpha"])
    model.load_state_dict(ck["state_dict"], strict=True)
    return model.eval()
