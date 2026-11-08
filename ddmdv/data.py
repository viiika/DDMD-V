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

"""Training data: the prompt pool and the cached teacher pairs used by the critic."""

import glob
import hashlib
import json
import mmap
import os
import re

import numpy as np
import torch

from ddmdv.sampling import EpochSampler


def motion_prefix(score, fmt="g"):
    """URSA text-to-video conditioning prefix: ``"motion=9, "`` (fmt g, used for training) or
    ``"motion=9.0, "`` (1f, the teacher's native form, used to generate the teacher cache)."""
    if fmt not in ("g", "1f"):
        raise ValueError(f"motion prefix format must be 'g' or '1f', got {fmt!r}")
    return f"motion={score:g}, " if fmt == "g" else f"motion={score:.1f}, "


def set_motion_prefix(prompt, fmt):
    """Rewrite an existing ``motion=<x>, `` prefix in the given format."""
    return re.sub(r"^motion=([0-9]+(?:\.[0-9]+)?), ",
                  lambda m: motion_prefix(float(m.group(1)), fmt), prompt, count=1)


class PromptPool:
    """Fixed caption pool (``scripts/build_prompt_pool.py``, one distinct caption per row) with
    index-based sampling.

    Sample ``k`` of a run (k = 0, 1, 2, ...) is ``pool[perm_e[k % n]]`` with ``e = k // n`` and
    ``perm_e`` a permutation of the pool seeded by ``(seed, e)``, so the first n samples are all
    different and every later pass is a fresh shuffle. The trainer numbers its samples globally,

        k = (step - 1) * S + (micro * world + rank) * B + b,      S = accum * world * B,

    so every GPU and micro-batch gets different prompts for any number of GPUs and every layout with
    the same S (4 x 1 x 20, 8 x 1 x 10, ...) trains on the same prompts in each update. The trainer
    stores the number of samples drawn in each checkpoint and continues from it on resume.
    Captions are read from a memory map; no DataLoader workers are involved.
    """

    def __init__(self, directory, seed):
        self.offsets = np.load(os.path.join(directory, "offsets.npy"), mmap_mode="r")
        self.n = len(self.offsets) - 1
        if self.n <= 0:
            raise ValueError(f"empty prompt pool: {directory}")
        with open(os.path.join(directory, "captions.txt"), "rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        meta = os.path.join(directory, "meta.json")
        self.meta = json.load(open(meta)) if os.path.exists(meta) else {}
        self.deduplicated = "repeats_dropped" in self.meta   # every row a different caption text
        self.seed = int(seed)
        self._epoch, self._perm = 0, self._permutation(0)
        # what a checkpoint records: the pool and the order it is drawn in (NumPy does not promise
        # the same random stream across versions, so the first shuffle is fingerprinted)
        order = hashlib.md5(np.ascontiguousarray(self._perm[:4096]).tobytes()).hexdigest()[:16]
        self.identity = {"captions": self.n, "md5": self.meta.get("captions_md5"), "order": order}

    def __len__(self):
        return self.n

    def caption(self, row):
        start, end = int(self.offsets[row]), int(self.offsets[row + 1]) - 1   # drop the newline
        return self.data[start:end].decode("utf-8")

    def _permutation(self, epoch):
        return np.random.default_rng([self.seed, int(epoch)]).permutation(self.n)

    def row(self, k):
        """Pool row of global sample ``k``."""
        epoch, i = divmod(int(k), self.n)
        if epoch != self._epoch:
            self._epoch, self._perm = epoch, self._permutation(epoch)
        return int(self._perm[i])

    @staticmethod
    def first_sample(step, per_step, step0=0, k0=0):
        """Global number of the first sample of ``step`` (counted from 1) for a launch that resumed
        from step ``step0`` with ``k0`` samples drawn; a fresh run has step0 = k0 = 0."""
        return int(k0) + (int(step) - 1 - int(step0)) * int(per_step)

    @staticmethod
    def sample_ids(first, micro, rank, world, batch):
        """Global sample numbers of one micro-batch of a step whose first sample is ``first``."""
        base = int(first) + (int(micro) * int(world) + int(rank)) * int(batch)
        return list(range(base, base + int(batch)))

    def prompts(self, first, micro, rank, world, batch):
        """Captions of micro-batch ``micro`` on ``rank`` of the step starting at sample ``first``."""
        return [self.caption(self.row(k)) for k in self.sample_ids(first, micro, rank, world, batch)]


class PromptCollator:
    """List of captions -> left-padded token ids [B, L] (CPU)."""

    def __init__(self, tokenizer, max_length, prefix=""):
        self.tokenizer, self.prefix = tokenizer, prefix
        self.kwargs = dict(max_length=int(max_length), padding="max_length",
                           padding_side="left", truncation=True, return_tensors="pt")

    def __call__(self, prompts):
        return self.tokenizer([self.prefix + p for p in prompts], **self.kwargs).input_ids


class TeacherCache:
    """Cached teacher generations: (prompt, source grid, 50-step teacher output).

    Shards ``pairs_*.pt`` are written by ``scripts/gen_teacher_cache.py``; each holds a list
    of ``{"prompt", "x_init", "y", "seed"}``. Every rank loads the whole cache and draws through
    a global per-epoch permutation (``ddmdv.sampling.EpochSampler``), so one pass over the cache
    shows each pair once and a resumed run draws exactly what an uninterrupted one would.
    Stored prompts are rewritten to the training prefix ``"motion=9, "``: the critic never sees
    the prompt, it only conditions the student's field, which must match the training prefix.
    """

    def __init__(self, directory, tokenizer, max_length, shape, seed):
        paths = sorted(glob.glob(os.path.join(directory, "pairs_*.pt")))
        if not paths:
            raise FileNotFoundError(f"no pairs_*.pt in {directory}")
        self.items = []
        for path in paths:
            self.items.extend(torch.load(path, map_location="cpu"))
        if tuple(self.items[0]["y"].shape) != tuple(shape):
            raise ValueError(f"cached grids are {tuple(self.items[0]['y'].shape)}, "
                             f"training uses {tuple(shape)}")
        for item in self.items:
            item["prompt"] = set_motion_prefix(item["prompt"], "g")
            item["txt"] = tokenizer([item["prompt"]], max_length=int(max_length),
                                    padding="max_length", padding_side="left",
                                    truncation=True, return_tensors="pt").input_ids[0]
        self.sampler = EpochSampler(len(self.items), seed)

    def __len__(self):
        return len(self.items)

    def sample(self, step, micro, micro_per_step, world, rank, n, device):
        """Pairs for adversarial micro-batch ``micro`` of ``step`` (counted from the anchor step).

        Returns ``txt`` [n, L], ``x_init`` [n, T, H, W] and ``y`` [n, T, H, W].
        """
        idx = self.sampler.indices(step, micro, micro_per_step, world, rank, n)
        batch = [self.items[int(i)] for i in idx]
        txt = torch.stack([b["txt"] for b in batch]).to(device)
        x_init = torch.stack([b["x_init"].long() for b in batch]).to(device)
        y = torch.stack([b["y"].long() for b in batch]).to(device)
        return txt, x_init, y
