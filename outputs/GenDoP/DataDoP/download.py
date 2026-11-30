"""Resume the three processed DataDoP files per released shot on this workstation."""
import json
import os
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from writer_lock import lock_writer

import release_files as release

ROOT = Path(__file__).resolve().parent

SHOTS = ROOT / "shots"
STATUS = ROOT / "progress.json"
TOTAL = 28971


def atomic_write(path, content):
    temp = path.with_name(path.name + ".part")
    temp.write_bytes(content)
    for retry in range(5):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if retry == 4:
                raise
            time.sleep(0.25)


def checked_local(path, member):
    try:
        if path.stat().st_size == member[3]:
            content = path.read_bytes()
            if zlib.crc32(content) == member[2]:
                return content
    except FileNotFoundError:
        pass
    return None


def fetch(key, entry):
    shard, members = entry
    folder = SHOTS / key
    missing = {name: item for name, item in members.items()
               if checked_local(folder / name, item) is None}
    if not missing:
        return "already_verified"
    remote = release.read_members(shard, missing)
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in remote.items():
        atomic_write(folder / name, content)
    return "downloaded"


def run():
    counts = Counter()
    info = {"revision": release.REV, "pid": os.getpid(), "total": TOTAL}

    def status(state, **extra):
        completed = sum(counts.values())
        data = dict(info, state=state, updated=datetime.now().astimezone().isoformat(timespec="seconds"),
                    completed=completed, remaining=TOTAL - completed, counts=dict(counts), **extra)
        atomic_write(STATUS, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))

    try:
        status("indexing")
        keys, entries = release.get_index()
        if len(set(keys)) != len(keys) or len(keys) != TOTAL or not set(keys) <= entries.keys():
            raise ValueError("Published index and release member lists disagree")
        if any(set(entries[k][1]) != set(release.SUFFIXES.values()) for k in keys):
            raise ValueError("Incomplete release member list")
        pending = sorted(keys)
        for attempt in range(1, 5):
            failures = {}
            status("downloading", attempt=attempt)
            last = time.monotonic()
            with ThreadPoolExecutor(max_workers=32) as pool:
                jobs = {pool.submit(fetch, k, entries[k]): k for k in pending}
                for task in as_completed(jobs):
                    try:
                        counts[task.result()] += 1
                    except Exception as exc:
                        # Requests errors can include temporary signed URLs.
                        failures[jobs[task]] = type(exc).__name__
                    if time.monotonic() - last >= 5:
                        status("downloading", attempt=attempt, errors_this_pass=len(failures))
                        last = time.monotonic()
            if not failures:
                if sum(counts.values()) != TOTAL:
                    raise RuntimeError("Shot count mismatch")
                status("complete")
                return
            pending = sorted(failures)
            if attempt < 4:
                status("retrying", attempt=attempt, to_retry=len(failures))
                time.sleep(15 * attempt)
        atomic_write(ROOT / "remaining.json", json.dumps(failures, indent=2).encode("utf-8"))
        status("incomplete", outstanding=len(failures), details="remaining.json")
        raise SystemExit(1)
    except Exception as exc:
        status("error", error=type(exc).__name__)
        raise


if __name__ == "__main__":
    with (ROOT / "download.lock").open("a+b") as lock:
        if lock.seek(0, 2) == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        lock_writer(lock.fileno())
        run()
