"""Read the indexed members of the pinned public DataDoP release."""
import concurrent.futures
import io
import json
import struct
import threading
import time
import zipfile
import zlib
from pathlib import Path

import requests

INDEX = Path(__file__).resolve().parent / "_index"
REV = "e726e57debb8675bbfdf0919e6f7edb79d98fec6"
REPO = "https://huggingface.co/datasets/Dubhe-zmc/DataDoP/resolve/" + REV
SUFFIXES = {"_caption.json": "caption.json", "_transforms_cleaning.json": "poses.json",
            "_rgb.png": "rgb.png"}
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


def get_index():
    INDEX.mkdir(parents=True, exist_ok=True)
    tree_path = INDEX / "archives.json"
    if not tree_path.exists():
        response = client().get(
            f"https://huggingface.co/api/datasets/Dubhe-zmc/DataDoP/tree/{REV}/DataDoP", timeout=24
        )
        response.raise_for_status()
        tree_path.write_text(json.dumps(response.json()), encoding="utf-8")
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    by_clip = {}
    with concurrent.futures.ThreadPoolExecutor(10) as pool:
        for shard, entries in pool.map(get_directory, tree):
            for clip_id, files in entries.items():
                if len(files) == len(SUFFIXES):
                    by_clip[clip_id] = (shard, files)
    valid = INDEX / "valid.txt"
    if not valid.exists():
        response = client().get(f"{REPO}/DataDoP_valid.txt", timeout=30)
        response.raise_for_status()
        valid.write_bytes(response.content)
    return valid.read_text(encoding="utf-8").split(), by_clip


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
