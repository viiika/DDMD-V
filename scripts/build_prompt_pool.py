# Copyright 2026 Jinbin Bai and The MeissonFlow Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build a fixed caption pool from Koala-36M csv shards for index-based prompt sampling.

Every non-empty caption is kept with probability 1 / keep_every (default 1: all of them), decided
by a random stream seeded per shard, and a caption whose text repeats one already kept (compared
case- and whitespace-insensitively) is dropped, so every row of the pool is a different prompt.
Captions are stored one per line (line breaks inside a caption become spaces) with their byte
offsets, so a trainer can memory-map the pool and read any caption by index.

    python scripts/build_prompt_pool.py --csv_dir data/Koala-36M-v1 --out data/koala_prompt_pool

Output: captions.txt, offsets.npy (int64 [n + 1]), meta.json. With the defaults Koala-36M gives
36,033,374 captions (27,162 repeated texts dropped; captions.txt md5
fbf0d913bc8a4b776ba8fb5f6831db89) in about ten minutes.
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import random
import sys
import time
from array import array
from multiprocessing import Pool

import numpy as np


def _scan(job):
    path, seed, keep_every, field, tmp = job
    csv.field_size_limit(sys.maxsize)
    rng = random.Random(f"{seed}:{os.path.basename(path)}")
    rows = kept = 0
    with open(path, encoding="utf-8", newline="") as f, open(tmp, "w", encoding="utf-8") as out:
        reader = csv.DictReader(f)
        if field not in reader.fieldnames:
            raise KeyError(f"{path} has no column {field!r}")
        for row in reader:
            caption = (row.get(field) or "").strip()
            if not caption:
                continue
            rows += 1
            if rng.random() * keep_every < 1.0:
                out.write(caption.replace("\r\n", " ").replace("\n", " ").replace("\r", " ") + "\n")
                kept += 1
    return os.path.basename(path), rows, kept


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--keep_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--caption_field", default="caption")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    files = sorted(glob.glob(os.path.join(args.csv_dir, "*.csv")))
    if not files:
        raise SystemExit(f"no csv files in {args.csv_dir}")
    os.makedirs(args.out, exist_ok=True)
    tmp = [os.path.join(args.out, f".part{i:03d}") for i in range(len(files))]
    jobs = [(f, args.seed, args.keep_every, args.caption_field, t) for f, t in zip(files, tmp)]
    t0 = time.time()
    with Pool(min(args.workers, len(files))) as pool:
        stats = pool.map(_scan, jobs)

    # concatenate in shard order, dropping repeated texts; offsets are recorded while writing
    captions = os.path.join(args.out, "captions.txt")
    md5, seen, offsets, pos, repeats = hashlib.md5(), set(), array("q", [0]), 0, []
    with open(captions + ".tmp", "wb", buffering=1 << 24) as out:
        for t in tmp:
            dropped = 0
            with open(t, "rb", buffering=1 << 24) as f:
                for line in f:
                    key = hashlib.md5(b" ".join(line.lower().split())).digest()
                    if key in seen:
                        dropped += 1
                        continue
                    seen.add(key)
                    out.write(line)
                    md5.update(line)
                    pos += len(line)
                    offsets.append(pos)
            repeats.append(dropped)
    os.replace(captions + ".tmp", captions)
    for t in tmp:
        os.remove(t)
    # write-then-rename: a run reading an older pool through its memory map is never overwritten
    with open(os.path.join(args.out, "offsets.npy.tmp"), "wb") as f:
        np.save(f, np.frombuffer(offsets, dtype=np.int64))
    os.replace(os.path.join(args.out, "offsets.npy.tmp"), os.path.join(args.out, "offsets.npy"))
    meta = {
        "source": [{"file": os.path.basename(f), "bytes": os.path.getsize(f), "rows": s[1],
                    "kept": s[2], "repeats_dropped": r} for f, s, r in zip(files, stats, repeats)],
        "keep_every": args.keep_every, "seed": args.seed, "caption_field": args.caption_field,
        "captions": len(offsets) - 1, "repeats_dropped": sum(repeats), "captions_md5": md5.hexdigest(),
        "built": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out, "meta.json.tmp"), "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(os.path.join(args.out, "meta.json.tmp"), os.path.join(args.out, "meta.json"))
    print(json.dumps({k: v for k, v in meta.items() if k != "source"}), flush=True)


if __name__ == "__main__":
    main()
