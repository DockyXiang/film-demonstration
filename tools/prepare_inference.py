"""Download and verify the public model files for all three camera inference modes."""
import hashlib
import sys
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "outputs/GenDoP"))
from project_paths import WEIGHT_ROOT


# Original July GenDoP release and a byte-identical archive of its SD 2.1
# tokenizer/config. The text encoder weights themselves are in GenDoP.
GENDOP = "https://huggingface.co/Dubhe-zmc/GenDoP/resolve/941c10494e3f714e42dc638660b109befdc43787"
SD21 = "https://huggingface.co/sd2-community/stable-diffusion-2-1-base/resolve/4e63672c03103b6c636b8fb4119ba982469b2955"
CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
CLIP_URL = f"https://openaipublic.azureedge.net/clip/models/{CLIP_SHA256}/ViT-B-32.pt"
SD21_FILES = {
    "text_encoder/config.json": (613, "7e33bfc475f6cf76e69b28b101993ca834d1f22ff4d35caefde32d63d4f42fba"),
    "tokenizer/merges.txt": (524619, "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"),
    "tokenizer/special_tokens_map.json": (460, "f118ab3a983206e4f32583448de6bd6aae4ee21869135cef1f5848a753cdaab6"),
    "tokenizer/tokenizer_config.json": (807, "d562b18a0c6d32a168fce3d7a342fce64579ebacffb98fb71b0affc494fc32d8"),
    "tokenizer/vocab.json": (1059962, "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def download(partial, url, size):
    with partial.open("ab") as output:
        offset = output.tell()
        if offset == size:
            return
        if offset > size:
            output.truncate(0)
            offset = 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        if offset:
            print(f"Resuming at {offset:,} of {size:,} bytes", flush=True)
        with urlopen(Request(url, headers=headers), timeout=90) as source:
            if source.status == 206:
                content_range = source.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes {offset}-") or not content_range.endswith(f"/{size}"):
                    raise ValueError(f"Unexpected server range: {content_range}")
            else:
                # A server may ignore Range and send the complete file.
                output.seek(0)
                output.truncate()
            report_at = time.monotonic() + 10
            while block := source.read(256 * 1024):
                output.write(block)
                if time.monotonic() >= report_at:
                    print(f"  {output.tell():,} / {size:,} bytes ({output.tell() / size:.1%})", flush=True)
                    report_at = time.monotonic() + 10
        if output.tell() != size:
            raise OSError(f"Received {output.tell():,} of {size:,} bytes")


def prepare(path, url, size, expected):
    if path.is_file() and path.stat().st_size == size and sha256(path) == expected:
        print(f"Verified {path}", flush=True)
        return
    print(f"Downloading {path.name} from {url}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            download(partial, url, size)
            break
        except (OSError, HTTPException) as exc:
            if attempt == 2:
                raise
            print(f"Retrying {path.name}: {exc}", flush=True)
            time.sleep(2 ** attempt)
    if sha256(partial) != expected:
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    partial.replace(path)
    print(f"Verified {path}", flush=True)


def main():
    prepare(
        WEIGHT_ROOT / "GenDoP/text_motion.safetensors",
        f"{GENDOP}/checkpoints/text_motion.safetensors?download=true",
        2140709224,
        "3e0e9c970e6fc0b2df924e266f163967f2924ad5692f2ecd84fbd6024a4759ab",
    )
    for filename, (size, expected) in SD21_FILES.items():
        prepare(WEIGHT_ROOT / "GenDoP/sd21" / filename, f"{SD21}/{filename}", size, expected)
    prepare(WEIGHT_ROOT / "clip/ViT-B-32.pt", CLIP_URL, 353976522, CLIP_SHA256)


if __name__ == "__main__":
    try:
        # Keep concurrent setup processes from appending to the same .part.
        WEIGHT_ROOT.mkdir(parents=True, exist_ok=True)
        with (WEIGHT_ROOT / ".prepare.lock").open("a+b") as lock:
            if sys.platform == "win32":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            main()
    except (OSError, HTTPException, ValueError) as error:
        sys.exit(f"Model preparation failed: {error}. Run this command again to retry.")
