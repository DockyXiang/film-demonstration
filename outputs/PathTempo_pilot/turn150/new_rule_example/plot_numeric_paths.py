"""Plot the measured spatial tracks for the numeric 20% and 80% commands."""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from off_grid import OUT, ROOT, Model, TIME, tempo_features, read, trans_arc, interpolate, clear, corner
from train_turn import grid_like
from turn_data import pose_at
from measure import METHOD, pack, plot


def main():
    torch.set_num_threads(2)
    prev=json.loads((OUT/"off_grid_20_80_results.json").read_text(encoding="utf-8"))
    seed=prev["seed"]
    g,native,gold,route=read({"clip_id":prev["clip"]})
    assert prev["route"]==route and prev["target_percent"]==[20,80]
    targets={prompt:pct/100 for prompt,pct in zip(prev["prompts"],prev["target_percent"])}
    native_corner=np.interp(gold["u"],native,TIME)
    ref=[]
    for target in targets.values():
        source_time=np.interp(TIME,[0,target,1],[0,native_corner,1])
        ref.append(pose_at(g,np.interp(source_time,TIME,native)))
    preds={"ref":np.stack(ref)}
    protocol=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"))
    items=protocol["items"][:240]
    manifest=json.loads((ROOT/"split.json").read_text(encoding="utf-8"))
    idx=next(i for i,row in enumerate(items) if manifest[row["index"]]["route"]==route)
    ck=torch.load(ROOT/"first_seed_models.pt",map_location="cpu",weights_only=True)
    assert ck["seed"]==seed
    with np.load(ROOT/"text_features.npz") as features:
        r=torch.from_numpy(features["route"][[idx,idx]])
        t=torch.from_numpy(tempo_features(features["tempo"],items,prev["prompts"]))
    events={}
    for name in METHOD:
        if name in prev["models"]:
            trajectories=np.asarray([e["xyz_quat_xyzw"] for e in prev["models"][name]])
        else:
            model=Model(name,r.shape[1],t.shape[1]).eval()
            model.load_state_dict(ck["states"][name])
            with torch.inference_mode():
                shape,_,u=model(r,t)
                if name=="ds":
                    m=interpolate(shape,grid_like(shape,shape.shape[1]),grid_like(shape,len(TIME)))
                else:
                    m=interpolate(shape,trans_arc(shape),u)
            trajectories=m.numpy()
        assert trajectories.shape==(2,81,7) and np.isfinite(trajectories).all()
        preds[f"{name}_{seed}"]=trajectories
        pairs=[]
        for i,m in enumerate(trajectories):
            c=corner(m[:,:3]);valid=bool(clear(c,False) and c["family"]==gold["family"])
            if name in prev["models"]:
                assert np.isclose(c["time"]*100,prev["models"][name][i]["actual"],atol=1e-5)
            pairs.append(dict(valid=valid,corner=pack(c),raw_position=np.linalg.norm(c["at"]-gold["at"])/gold["length"]))
        events[name]=[pairs]
        print(name,[(p["valid"],round(p["corner"]["time"]*100,1)) for p in pairs])
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
    plot({"clip_id":prev["clip"],"route":route,"tempos":list(targets)},{"seeds":[seed]},
         preds,events,gold,target_times=targets,figure_file=OUT/"spatial_20_80.png",
         example_file=OUT/"spatial_20_80.json")


if __name__=="__main__":main()
