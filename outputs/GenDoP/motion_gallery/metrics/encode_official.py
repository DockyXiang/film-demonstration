"""Run the released GenDoP Movement CLaTr encoder and decoder on camera matrices."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project_paths import GENDOP_REPO, WEIGHT_ROOT
import hashlib
import json
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
REPO = GENDOP_REPO
sys.path[:0] = [str(REPO / "evaluate/CLaTr"), str(REPO / ".metricdeps"), str(REPO)]
from clip_extraction import encode_text, load_clip_model
from core.utils import sample_from_dense_cameras
from src.models.actor import ACTORStyleEncoder, ACTORStyleDecoder
from utils.rotation_utils import compute_rotation_matrix_from_ortho6d

CHECKPOINT = WEIGHT_ROOT / "GenDoP/CLaTr/epoch99_motion.ckpt"
HASH = "9cf6e0716950d4de5ebaa5e15e2643355856538813439c7525355c73894f9881"
RNG_SEED = 42


def interpolate(matrices):
    """120 i/120 samples of the official shortest-quaternion arc and linear translation."""
    mats = np.asarray(matrices, dtype=np.float32)
    if mats.shape[1] != 30:
        raise ValueError("Expected 30 generated key poses")
    time = np.arange(120, dtype=np.float32) / 120 * 29
    left = time.astype(int)
    t = (time - left).astype(np.float32)[None, :, None]
    rotations = Rotation.from_matrix(mats[:, :, :3, :3].reshape(-1,3,3)).as_quat().reshape(len(mats),30,4)
    q0, q1 = rotations[:,left], rotations[:,left+1].copy()
    dot = np.sum(q0*q1,axis=-1,keepdims=True)
    q1 *= np.where(dot < 0., -1., 1.)
    angle = np.arccos(np.clip(np.abs(dot),0,1))
    denominator = np.sin(angle) + 1e-10
    linear = ((1-t)*q0 + t*q1)
    arc = (np.sin((1-t)*angle)*q0 + np.sin(t*angle)*q1)/denominator
    q = np.where(np.abs(dot) < 0.9995, arc, linear)
    out = np.broadcast_to(np.eye(4,dtype=np.float32),(len(mats),120,4,4)).copy()
    out[:,:,:3,:3] = Rotation.from_quat(q.reshape(-1,4)).as_matrix().reshape(len(mats),120,3,3)
    position=mats[:,:,:3,3]
    out[:,:,:3,3] = (1-t)*position[:,left] + t*position[:,left+1]
    # Check against the exact scalar export function, including the official last non-endpoint frame.
    sample = torch.from_numpy(mats[:1,:,:3].reshape(1,30,12))
    for i in (0,1,22,59,90,119):
        target = sample_from_dense_cameras(sample,torch.full((1,1),i/120.))[0,0].numpy().reshape(3,4)
        np.testing.assert_allclose(out[0,i,:3], target, atol=6e-6,rtol=5e-6)
    return out


def motion_features(raw):
    raw = torch.as_tensor(raw,dtype=torch.float64)
    if raw.shape[1:] != (120,4,4):
        raise ValueError(raw.shape)
    mats = (torch.linalg.inv(raw[:,:1]) @ raw).float()
    translation = mats[:,:,:3,3]
    velocity = torch.cat((translation[:,:1],translation[:,1:]-translation[:,:-1]),dim=1)
    rot = mats[:,:,:3,:2].transpose(2,3).reshape(len(raw),120,6)
    return torch.cat((rot,velocity),dim=-1).cuda()


def motion_matrices(features):
    n,t,_ = features.shape
    rotation = compute_rotation_matrix_from_ortho6d(features[:,:,:6].reshape(-1,6)).reshape(n,t,3,3)
    out = torch.eye(4,device=features.device).expand(n,t,4,4).clone()
    out[:,:,:3,:3] = rotation
    out[:,:,:3,3] = torch.cumsum(features[:,:,6:],dim=1)
    return out


def text_features(sentences, model):
    texts, masks = [], []
    for start in range(0,len(sentences),32):
        seq, _ = encode_text(sentences[start:start+32],model,None,"cuda")
        padded = torch.zeros(len(seq),77,512,device="cuda")
        mask = torch.zeros(len(seq),77,device="cuda",dtype=torch.bool)
        for i, tokens in enumerate(seq):
            padded[i,:len(tokens)] = tokens
            mask[i,:len(tokens)] = True
        texts.append(padded); masks.append(mask)
    return torch.cat(texts),torch.cat(masks)


def make_models():
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != HASH:
        raise ValueError("Movement checkpoint checksum mismatch")
    state = torch.load(CHECKPOINT,map_location="cpu",weights_only=True)["state_dict"]
    models = torch.nn.ModuleDict({
        "traj_encoder": ACTORStyleEncoder(9,vae=True,num_layers=6),
        "text_encoder": ACTORStyleEncoder(512,vae=True,num_layers=6),
        "traj_decoder": ACTORStyleDecoder(9,num_layers=6),
    })
    models.load_state_dict(state,strict=True)
    return models.eval().requires_grad_(False).cuda()


def extract(name, x, mask, eps, models, outputs, decode):
    encoder=models["traj_encoder" if decode else "text_encoder"]
    latents=[[],[]]; matrices=[[],[]]
    for start in range(0,len(x),32):
        sl=slice(start,start+32)
        mu, logvar = encoder(x[sl],mask[sl]).unbind(1)
        # TEMOS.encode default sample_mean=False, fact=1. Paired policies share eps.
        samples = mu + eps[sl] * logvar.exp().pow(0.5)
        for k,z in enumerate((samples,mu)):
            latents[k].append(z.cpu().numpy())
            if decode:
                recon=models["traj_decoder"](z,mask[sl])
                matrices[k].append(motion_matrices(recon).cpu().numpy())
    for k,target in enumerate(outputs):
        target[name]=np.concatenate(latents[k])
        if decode:
            target[name+"_matrices"]=np.concatenate(matrices[k])


@torch.inference_mode()
def main():
    torch.manual_seed(RNG_SEED)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("medium")
    rng=torch.Generator(device="cuda").manual_seed(RNG_SEED)
    raw=np.load(HERE/"inputs.npz",allow_pickle=False)
    clip_model=load_clip_model(str(WEIGHT_ROOT/"clip/ViT-B-32.pt"),"cuda")
    models=make_models()
    outputs=[{},{}]
    for group in ("gallery","test"):
        prompts=raw[group+"_prompts"].tolist()
        texts,tmask=text_features(prompts,clip_model)
        count=len(prompts)
        noise={role:torch.randn((count,256),device="cuda",generator=rng) for role in ("text","ref","pred")}
        extract(group+"_text",texts,tmask,noise["text"],models,outputs,False)
        mask=torch.ones(count,120,dtype=torch.bool,device="cuda")
        reference="template" if group=="gallery" else "reference"
        for treatment in (reference,"baseline","adapted"):
            name=group+"_"+treatment
            cams=raw[name]
            if cams.shape[1]==30: cams=interpolate(cams)
            feats=motion_features(cams)
            extract(name,feats,mask,noise["ref" if treatment==reference else "pred"],models,outputs,True)
        for out in outputs:
            out[group+"_ids"]=raw[group+"_ids"]
            out[group+"_mask"]=mask.cpu().numpy()
        print("Encoded and reconstructed",group,count,flush=True)
    for out,fn in zip(outputs,("embeddings.npz","embeddings_mean.npz")):
        assert all(np.isfinite(v).all() for k,v in out.items() if not k.endswith("_ids"))
        fname=HERE/fn; tmp=fname.with_suffix(".tmp")
        with tmp.open("wb") as f: np.savez_compressed(f,**out)
        tmp.replace(fname)
    audit={"checkpoint":str(CHECKPOINT),"sha256":HASH,"bytes":CHECKPOINT.stat().st_size,
           "preprocess":"official i/120 interpolation from 30 to 120; raw unscaled JSON translation; inverse first pose then rotation first two columns and translation velocity; FP32 medium; default 6-layer ACTOR encoders and decoder, strict-loaded.",
           "text_encoder":"OpenAI CLIP ViT-B/32; use all post-ln_final token features through EOT exactly via authors' clip_extraction.encode_text",
           "VAE":"official sample_mean=False, fact=1; fixed evaluator seed 42 with common prediction epsilon across policies and independent text/reference epsilon; embeddings_mean bypasses VAE noise for sensitivity",
           "f1":"Use *_matrices 120-pose outputs of CLaTr trajectory decoder; independent reference/prediction branch, valid all",
           "torch":torch.__version__,"cuda":torch.version.cuda}
    (HERE/"encoder_audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    print("saved embeddings and decoder matrices",flush=True)


if __name__=="__main__":
    main()
