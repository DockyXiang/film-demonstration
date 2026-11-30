"""Train the full-data adapter on teacher prefixes with fixed motion supervision."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import warmup
import targets

STRENGTH = 0.5
ARMS = ("self", "uniform", "weighted")


def state_digest(model):
    hash_ = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        hash_.update(name.encode("utf-8") + b"\0")
        hash_.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hash_.hexdigest()


def run(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    dgca = warmup.dgca
    out = HERE / arm / "warm"
    out.mkdir(parents=True, exist_ok=True)
    complete, final, resume = out / "complete.json", out / "adapter.pt", out / "resume.pt"
    manifest = warmup.SPLIT / "manifest.csv"
    manifest_hash = warmup.sha(manifest)
    if warmup.read_json(warmup.CACHE / "complete.json")["manifest_sha256"] != manifest_hash:
        raise RuntimeError("Different splits for the teacher cache and manifest")
    contract = dict(arm=arm, manifest_sha256=manifest_hash, target=targets.lineage(arm),
                    implementation=warmup.sha(Path(__file__)), target_implementation=warmup.sha(Path(targets.__file__)),
                    architecture=warmup.sha(Path(dgca.__file__)), seed=warmup.SEED, strength=STRENGTH,
                    epochs=dgca.EPOCHS, batch=dgca.BATCH, hint_weight=dgca.AUX_WEIGHT,
                    sgd_lr=dgca.ADAPTER_LR, momentum=dgca.MOMENTUM, weight_decay=dgca.WEIGHT_DECAY)
    if complete.is_file():
        report = warmup.read_json(complete)
        if report["lineage"] != contract or report["outputs"]["adapter.pt"] != warmup.sha(final):
            raise RuntimeError(f"Warm checkpoint does not match the protocol: {out}")
        return report

    ids = warmup.split_ids(warmup.csv_rows(manifest), "A")
    fixed = targets.load_targets(arm).detach().cuda()
    if len(ids) != 19314 or fixed.shape != (len(ids), 19) or not torch.isfinite(fixed).all():
        raise ValueError("Invalid A supervision")
    learner = warmup.PrefixCache("A", ids)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(warmup.SEED)
    adapter = dgca.Adapter().cuda().train()
    initial_digest = state_digest(adapter)
    params = tuple(adapter.parameters())
    if sum(p.numel() for p in params) != 252039:
        raise ValueError("Unexpected adapter architecture")
    opt = torch.optim.SGD(params, lr=dgca.ADAPTER_LR, momentum=dgca.MOMENTUM,
                          weight_decay=dgca.WEIGHT_DECAY, foreach=False)
    history, previous_seconds = [], 0.
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["lineage"] != contract or saved["initial_state_sha256"] != initial_digest:
            raise RuntimeError(f"Resume checkpoint differs from the protocol: {out}")
        adapter.load_state_dict(saved["adapter"])
        opt.load_state_dict(saved["optimizer"])
        history, previous_seconds = saved["history"], saved["seconds"]
    pos = torch.arange(300, device="cuda")
    steps_epoch = math.ceil(len(ids) / dgca.BATCH)
    total_steps = dgca.EPOCHS * steps_epoch
    started = time.monotonic()
    for epoch in range(len(history), dgca.EPOCHS):
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(warmup.SEED + epoch + 1))
        loss_sums = torch.zeros(2, dtype=torch.float64, device="cuda")
        for j, indices in enumerate(order.split(dgca.BATCH), 1):
            step = epoch * steps_epoch + j
            hidden, base, labels, visual = learner.batch(indices)
            delta, hint = adapter.predict(hidden, visual, pos)
            ce = dgca.ce(base, STRENGTH * delta, labels)
            auxiliary = targets.hint_loss(hint, fixed[indices.cuda()])
            loss = ce + dgca.AUX_WEIGHT * auxiliary
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step == 1:
                norm = torch.stack([p.grad.detach().norm() for p in params]).norm().item()
                if not math.isfinite(norm) or norm == 0:
                    raise FloatingPointError(f"Invalid first update: {norm}")
            opt.step()
            loss_sums += torch.stack([ce.detach(), auxiliary.detach()]).double() * len(indices)
            if step == 1:
                print(f"{arm} first adapter update, gradient norm {norm:.6g}, init {initial_digest}", flush=True)
            if step == 1 or j % 64 == 0 or j == steps_epoch:
                warmup.write_json(out / "progress.json", dict(stage="warmup", arm=arm, epoch=epoch+1,
                                  step=step, steps_total=total_steps, initial_state_sha256=initial_digest,
                                  seconds=previous_seconds + time.monotonic() - started))
        ce_mean, aux_mean = (loss_sums / len(ids)).tolist()
        if not math.isfinite(ce_mean + aux_mean):
            raise FloatingPointError(f"Nonfinite epoch in {arm}: {epoch+1}")
        history.append(dict(epoch=epoch+1, steps=step, ce=ce_mean, hint_tv=aux_mean))
        seconds = previous_seconds + time.monotonic() - started
        dgca.atomic_checkpoint(dict(lineage=contract, initial_state_sha256=initial_digest,
                               adapter=adapter.state_dict(), optimizer=opt.state_dict(),
                               history=history, seconds=seconds), resume)
        print(f"{arm} epoch {epoch+1}: CE {ce_mean:.5f}, hint TV {aux_mean:.5f}", flush=True)

    if not all(torch.isfinite(p).all().item() for p in params):
        raise FloatingPointError(f"Nonfinite parameters in {arm}")
    adapter.cpu()
    dgca.atomic_checkpoint(dict(variant=arm, width=128, seed=warmup.SEED, training_strength=STRENGTH,
                                state_dict=adapter.state_dict(), epochs=dgca.EPOCHS), final)
    report = dict(lineage=contract, epochs=dgca.EPOCHS, steps=total_steps, selector_steps=0, history=history,
                  seconds=previous_seconds + time.monotonic()-started, initial_state_sha256=initial_digest,
                  final_state_sha256=state_digest(adapter), outputs={"adapter.pt": warmup.sha(final)})
    warmup.write_json(complete, report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    run(parser.parse_args().arm)
