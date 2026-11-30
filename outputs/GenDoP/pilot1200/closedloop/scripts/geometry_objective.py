"""A movie-reference trajectory cost and its sampled-policy surrogate."""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

PILOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PILOT / "aligned/scripts"))
from evaluate_aligned import decode, old

GEOMETRY_LENGTH = 300
INVALID_COST = 6.0


def trajectory_cost(native_ids, reference_c2w):
    """Return cost, position ADE, mean angle in degrees and validity for one July sample.

    reference_c2w is the 30-pose, start-frame-aligned, scale-normalized trajectory
    in aligned/features. Both sides must have the same normalized position units.
    A full 301-ID row or an already EOS-truncated row is accepted.
    """
    ids = np.asarray(native_ids).reshape(-1)
    if len(ids) > GEOMETRY_LENGTH + 1:
        raise ValueError("Expected at most 301 native July IDs")
    eos = np.flatnonzero(ids == 2)
    if len(eos):
        ids = ids[:int(eos[0]) + 1]
    pose, _ = decode(ids, "july")
    if pose is None:
        return INVALID_COST, np.nan, np.nan, False
    gt = np.asarray(reference_c2w, dtype=np.float64)
    if gt.shape != (30, 4, 4) or not np.all(np.isfinite(gt)):
        raise ValueError("Expected 30 finite start-aligned normalized reference c2w matrices")
    predicted = old.canonical(pose, False)
    # Do not rescale reference translations a second time. Always retain the
    # original orientation/scale errors outside the common first-camera alignment.
    distances = np.linalg.norm(predicted[:, :3, 3] - gt[:, :3, 3], axis=1)
    relative_rotation = gt[:, :3, :3].transpose(0, 2, 1) @ predicted[:, :3, :3]
    theta = Rotation.from_matrix(relative_rotation).magnitude().mean()
    ade = float(distances.mean())
    return float(ade + theta / np.pi), ade, float(np.rad2deg(theta)), True


def score_function_loss(base_native, delta_external, actions, old_logp, support, step_mask,
                        advantage, clip_ratio=0.2):
    """Minimize costs on stored, freely sampled histories with a clipped actor update.

    The cached behavior support includes all ties at the top-10 cutoff. The
    untruncated native scores under virtual adapter parameters are renormalized
    on this support. Discrete histories, geometry, and behavior policy are fixed.
    The cached final 301st token cannot affect geometry or adapter parameters.
    """
    _, steps, vocab_size = base_native.shape
    if vocab_size != 260 or steps > GEOMETRY_LENGTH or delta_external.shape != base_native.shape:
        raise ValueError("Base and adapter scores must have matching 260-row vocabularies")
    active = step_mask[:, :steps].bool()
    action = actions[:, :steps].long().masked_fill(~active, 3)
    old = old_logp[:, :steps].detach().float().masked_fill(~active, 0)
    if support.dtype == torch.uint8 and support.size(-1) == (vocab_size + 7) // 8:
        indices = torch.arange(vocab_size, device=support.device)
        support = ((support[:, :steps, indices // 8] >> (indices % 8).to(torch.uint8)) & 1).bool()
    else:
        support = support[:, :steps].bool()
    if support.shape != base_native.shape:
        raise ValueError("Expected the original top-k support for every sampled step")
    if bool((active & ~support.gather(-1, action.unsqueeze(-1)).squeeze(-1)).any()):
        raise ValueError("A cached sampled action is outside its recorded support")
    # Logical geometry rows 3..259 correspond to native rows 0..256. Native
    # rows 257..259 retain their backbone scores. No gradient enters the backbone.
    scores = base_native.detach().float() + torch.nn.functional.pad(delta_external[..., 3:].float(), (0, 3))
    # A padded inactive row may have an empty support. Its eventual weight is zero.
    filtered = scores.masked_fill(~support, -torch.inf).masked_fill(~active.unsqueeze(-1), 0)
    sampled_lp = filtered.gather(-1, action.unsqueeze(-1)).squeeze(-1) - filtered.logsumexp(-1)
    log_ratio = (sampled_lp - old).masked_fill(~active, 0)
    # With cached data we use token-wise ratios and PPO clipping. At behavior
    # parameters the derivative recovers the sequence score-function sum / 300.
    ratio = log_ratio.clamp(-40, 40).exp()
    adv = advantage.detach().float().reshape(-1, 1)
    terms = torch.maximum(ratio * adv, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * adv)
    return terms.masked_fill(~active, 0).sum(dim=1).mean() / GEOMETRY_LENGTH
