"""Prepare a source-disjoint subset of the public, processed DataDoP release."""
import collections
import concurrent.futures
import csv
import hashlib
import io
import json
import os
import random
import re
import struct
import threading
import time
import zipfile
import zlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from project_paths import GENDOP_REPO

import numpy as np
import requests
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INDEX = DATA / "_index"
SHOTS = DATA / "shots"
SEED = 20261123
REV = "e726e57debb8675bbfdf0919e6f7edb79d98fec6"
REPO = "https://huggingface.co/datasets/Dubhe-zmc/DataDoP/resolve/" + REV
META_URL = "https://raw.githubusercontent.com/3DTopia/GenDoP/main/dataset/metadata.csv"
META_LOCAL = GENDOP_REPO / "dataset/metadata.csv"
SUFFIXES = {"_caption.json": "caption.json", "_transforms_cleaning.json": "poses.json",
            "_rgb.png": "rgb.png"}
FIELDS = ["clip_id", "source_id", "split", "motion_stratum", "duration_s", "archive",
          "start_time", "end_time", "rgb_sha256", "rgb_dhash", "rgb_ahash"]
thread = threading.local()
urls = {}
url_lock = threading.Lock()


def client():
    if not hasattr(thread, "session"):
        thread.session = requests.Session()
    return thread.session


def location(shard, refresh=False):
    if refresh or shard not in urls:
        r = client().get(f"{REPO}/DataDoP/{shard}.zip",
                         params={"pilot": "ranges", "hour": int(time.time() // 2400)},
                         timeout=(10, 24), stream=True, allow_redirects=False)
        with r:
            if r.status_code not in (301, 302, 303, 307, 308):
                raise IOError(f"ZIP redirect status {r.status_code}")
            with url_lock:
                urls[shard] = r.headers["Location"]
    return urls[shard]


def read_range(shard, start, end):
    for attempt in range(6):
        try:
            with client().get(location(shard, refresh=attempt in (2, 4)), stream=True,
                              headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
                              timeout=(10, 30)) as r:
                content_range = r.headers.get("Content-Range", "")
                if r.status_code != 206 or not content_range.startswith(f"bytes {start}-{end}/"):
                    raise IOError(f"{shard} {start}-{end}: {r.status_code}, {content_range}")
                body = r.content
                if len(body) != end-start+1: raise IOError("truncated HTTP range")
                return body
        except (requests.RequestException, IOError, KeyError):
            if attempt == 5: raise
            time.sleep(min(5, .5 * (attempt+1)))


def get_directory(item):
    shard = Path(item["path"]).stem
    path = INDEX / (shard + ".cd")
    size = item["size"]
    if not path.exists():
        end = read_range(shard, size - 22, size - 1)
        sig, _, _, _, _, _, start, comment = struct.unpack("<4s4H2LH", end)
        if sig != b"PK\x05\x06" or comment:
            raise ValueError("unsupported archive end record")
        path.write_bytes(read_range(shard, start, size-1))
    blob = path.read_bytes()
    start = size-len(blob)
    result = {}
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        for f in z.infolist():
            for suffix, local in SUFFIXES.items():
                if f.filename.endswith(suffix):
                    cid = f.filename[:-len(suffix)]
                    result.setdefault(cid,{})[local] = (start + f.header_offset,
                          f.compress_size, f.CRC, f.file_size, f.filename)
                    break
    return shard, result


def seconds(value):
    return sum(float(x)*60**i for i, x in enumerate(value.split(":")[::-1]))


def get_index():
    tree_path = INDEX / "archives.json"
    if not tree_path.exists():
        response = client().get("https://huggingface.co/api/datasets/Dubhe-zmc/DataDoP/tree/"+REV+"/DataDoP",timeout=24)
        response.raise_for_status()
        tree_path.write_text(json.dumps(response.json()),encoding="utf-8")
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    by_clip = {}
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        for shard, entries in pool.map(get_directory, tree):
            for cid, files in entries.items():
                if len(files)==len(SUFFIXES): by_clip[cid]=(shard,files)
    meta = INDEX / "metadata.csv"
    if not meta.exists():
        if META_LOCAL.is_file():
            meta.write_bytes(META_LOCAL.read_bytes())
        else:
            r=client().get(META_URL, timeout=30);r.raise_for_status();meta.write_bytes(r.content)
    valid = INDEX/"valid.txt"
    if not valid.exists():
        r=client().get(REPO+"/DataDoP_valid.txt",timeout=30);r.raise_for_status();valid.write_bytes(r.content)
    valid_ids=set(valid.read_text(encoding="utf-8").split())
    src=collections.defaultdict(list)
    with meta.open(encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            cid=record["ClipID"]; source=record["YouTubeID"].strip()
            if cid in by_clip and cid in valid_ids and source:
                src[source].append(record)
    return src, by_clip


def read_members(shard, files):
    spans=[]
    for dst, (start,n,crc,rawsize,name) in files.items():
        # Released INFO-ZIP local headers have small timestamp and UID extras.
        end=start+30+len(name.encode())+512+n-1
        spans.append((start,end,dst,n,crc,rawsize,name))
    groups=[]
    for part in sorted(spans):
        if groups and part[0]-max(x[1] for x in groups[-1]) < 32768:
            groups[-1].append(part)
        else:groups.append([part])
    output={}
    for group in groups:
        start=min(x[0] for x in group);end=max(x[1] for x in group)
        body=read_range(shard,start,end)
        for local,_,dst,n,crc,rawsize,name in group:
            pos=local-start
            sig,ver,flag,method,_,_,_,_,_,nlen,xlen=struct.unpack_from("<4s5H3L2H",body,pos)
            assert sig==b"PK\x03\x04" and not flag&1
            assert body[pos+30:pos+30+nlen].decode("utf-8")==name
            a=pos+30+nlen+xlen
            compressed=body[a:a+n]
            data=zlib.decompress(compressed,-15) if method==8 else compressed
            if zlib.crc32(data)&0xffffffff!=crc or len(data)!=rawsize:
                raise IOError("invalid member CRC/size: "+name)
            output[dst]=data
    return output


def sample_data(record, entries):
    cid=record["ClipID"];shard,files=entries[cid];target=SHOTS/cid
    cached=target if target.is_dir() else INDEX/"rejected"/cid
    full = ROOT.parent / "DataDoP/shots" / cid
    source = cached if cached.is_dir() else full
    if all((source/file).is_file() for file in files):
        raw={name:(source/name).read_bytes() for name in files}
    else:
        raw=read_members(shard, files)
    for name,(_,_,crc,size,_) in files.items():
        if zlib.crc32(raw[name])&0xffffffff!=crc or len(raw[name])!=size:
            raise ValueError("cached CRC mismatch: "+cid)
    caps=json.loads(raw["caption.json"])
    poses=json.loads(raw["poses.json"])
    if not all(isinstance(caps.get(k),str) and caps[k].strip() for k in ("Movement","Concise Interaction","Detailed Interaction")):
        raise ValueError("incomplete caption")
    mats=np.asarray([frame["transform_matrix"] for frame in poses["frames"]],dtype=np.float64)
    intr=np.asarray([poses[k] for k in ("w","h","fl_x","fl_y","cx","cy")],dtype=float)
    if mats.shape!=(120,4,4) or not np.isfinite(mats).all() or not np.isfinite(intr).all() or min(intr[:4])<=0:
        raise ValueError("nonfinite or wrong shape")
    rot=mats[:,:3,:3]
    if np.max(abs(rot.transpose(0,2,1)@rot-np.eye(3)))>5e-4 or np.max(abs(np.linalg.det(rot)-1))>5e-4 or not np.allclose(mats[:,3,:],[0,0,0,1],atol=1e-6):
        raise ValueError("invalid rotation or homogeneous transform")
    with Image.open(io.BytesIO(raw["rgb.png"])) as img:
        if min(img.size)<32:raise ValueError("invalid image dimension")
        im=img.convert("L")
        arr=np.asarray(im.resize((9,8),Image.Resampling.LANCZOS))
        small=np.asarray(im.resize((8,8),Image.Resampling.LANCZOS))
        dh=np.packbits(arr[:,1:]>arr[:,:-1]).tobytes().hex()
        ah=np.packbits(small>small.mean()).tobytes().hex()
    move=caps["Movement"].lower()
    translation=bool(re.search(r"\b(move[sd]?|moving|shift\w*|translat\w*|advanc\w*|retreat\w*|doll\w*|truck\w*|slid\w*|travel\w*|ascend\w*|descend\w*)\b",move))
    rotation=bool(re.search(r"\b(yaw\w*|roll\w*|pitch\w*|rotat\w*|pan(?:s|ned|ning)?|tilt\w*|turn\w*)\b",move))
    kind=("translation_rotation" if translation and rotation else "rotation" if rotation else
          "translation" if translation else "other")
    row=dict(clip_id=cid,source_id=record["YouTubeID"],split="",motion_stratum=kind,
             duration_s=round(seconds(record["EndTime"])-seconds(record["StartTime"]),4),archive=shard,
             start_time=record["StartTime"],end_time=record["EndTime"],
             rgb_sha256=hashlib.sha256(raw["rgb.png"]).hexdigest(),rgb_dhash=dh,rgb_ahash=ah)
    if cached.is_dir():
        target=cached
    target.mkdir(parents=True,exist_ok=True)
    for name,content in raw.items():
        if not (target/name).exists():
            tmp=target/(name+".part");tmp.write_bytes(content);tmp.replace(target/name)
    return row


def write_csv(path, rows):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(rows)
    tmp.replace(path)


def is_novel(row, hashes):
    dh=int(row["rgb_dhash"],16);ah=int(row["rgb_ahash"],16)
    return all((dh^a).bit_count()>5 or (ah^b).bit_count()>5 for a,b in hashes)


def stratified_split(rows):
    groups=collections.defaultdict(list)
    for row in rows:
        groups[(row["motion_stratum"],row["duration_s"]>=15)].append(row)
    rng=random.Random(SEED+17);order=[]
    for key in sorted(groups):
        block=sorted(groups[key],key=lambda x:x["clip_id"]);rng.shuffle(block);order.extend(block)
    for i in range(0,len(order),6):
        labels=["A"]*4+["B","T"];rng.shuffle(labels)
        for row,split in zip(order[i:i+6],labels):
            row["split"]=split
    return sorted(order,key=lambda r:(r["split"],r["clip_id"]))


def main():
    INDEX.mkdir(parents=True,exist_ok=True);SHOTS.mkdir(exist_ok=True)
    src,entries=get_index();rng=random.Random(SEED)
    sources=sorted(src);rng.shuffle(sources)
    plan=[rng.choice(sorted(src[s],key=lambda x:x["ClipID"])) for s in sources]
    print(f"{len(entries)} complete ZIP entries, {len(sources)} source videos",flush=True)
    good=[];rejected=[];hashes=[];next_idx=0
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        while len(good)<1200:
            window=plan[next_idx:next_idx+1200-len(good)]
            if not window:raise RuntimeError("exhausted unique source IDs")
            next_idx+=len(window)
            futures={pool.submit(sample_data,rec,entries):rec for rec in window}
            candidates={}
            for finished,fut in enumerate(concurrent.futures.as_completed(futures),1):
                rec=futures[fut];cid=rec["ClipID"]
                try:candidates[cid]=fut.result()
                except (ValueError,AssertionError,OSError,KeyError,requests.RequestException) as exc:
                    rejected.append({"clip_id":cid,"reason":str(exc)})
                    print(f"Excluded {cid}: {type(exc).__name__} {str(exc)[:100]}",flush=True)
                if finished%100==0:
                    partial=good+[candidates[c["ClipID"]] for c in window if c["ClipID"] in candidates]
                    write_csv(DATA/"manifest.partial.csv",partial)
                    print(f"{len(partial)} complete records downloaded and validated",flush=True)
            for rec in window:
                row=candidates.get(rec["ClipID"])
                if row is None:continue
                if not is_novel(row,hashes):
                    rejected.append({"clip_id":row["clip_id"],"reason":"near-duplicate frame hashes"});continue
                hashes.append((int(row["rgb_dhash"],16),int(row["rgb_ahash"],16)))
                good.append(row)
            write_csv(DATA/"manifest.partial.csv",good)
            print(f"Verified {len(good)}/1200 across distinct videos",flush=True)
    final=stratified_split(good)
    assert len({r["clip_id"] for r in final})==len({r["source_id"] for r in final})==1200
    assert collections.Counter(r["split"] for r in final)=={"A":800,"B":200,"T":200}
    assert len({r["rgb_sha256"] for r in final})==1200
    selected_ids={r["clip_id"] for r in final}
    for item in rejected:
        cid=item["clip_id"]
        if cid in selected_ids:continue
        rejected_cache=(INDEX/"rejected"/cid).resolve()
        rejected_shot=(SHOTS/cid).resolve()
        if rejected_shot.is_dir() and not rejected_cache.exists():
            assert rejected_shot.is_relative_to(SHOTS.resolve())
            assert rejected_cache.is_relative_to((INDEX/"rejected").resolve())
            rejected_cache.parent.mkdir(parents=True,exist_ok=True)
            rejected_shot.rename(rejected_cache)
    write_csv(DATA/"manifest.csv",final)
    counts={split:dict(collections.Counter(r["motion_stratum"] for r in final if r["split"]==split)) for split in ("A","B","T")}
    report={"seed":SEED,"dataset_revision":REV,"eligible_source_count":len(sources),
            "release_archives":dict(sorted(collections.Counter(r["archive"] for r in final).items())),
            "source_ids_selected":1200,"strategy":"One shot per shuffled YouTube source; filter malformed / duplicated first frames; split by caption-based coarse motion and duration (<15s or >=15s).",
            "near_duplicate_rule":"Screened equal RGB SHA and dHash + aHash (both 64-bit Hamming distance <= 5); visual heuristic, does not establish semantic uniqueness.",
            "rejected":rejected,"stratum_counts":counts,
            "manifest_sha256":hashlib.sha256((DATA/"manifest.csv").read_bytes()).hexdigest(),
            "metadata_sha256":hashlib.sha256((INDEX/"metadata.csv").read_bytes()).hexdigest()}
    (DATA/"data_audit.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(counts),flush=True)

if __name__=="__main__":
    main()
