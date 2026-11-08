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

"""Epoch sampling of the teacher cache: global, without replacement, resume-invariant.

Every rank holds the full cache. Draw number q, counted globally from the anchor step, is item
``perm_e[q mod N]`` of epoch ``e = q // N``, where ``perm_e`` is a permutation seeded by
``(seed, e)``. Each adversarial micro-batch consumes ``world * P`` consecutive draws and rank r
takes its own P of them, so

* one epoch (N draws) shows every cached pair exactly once;
* the pairs of a step depend only on the step index past the anchor, so an interrupted and
  resumed run sees exactly the pairs an uninterrupted run would;
* the pairs of a step depend on the number of draws per step only, not on how it is split
  across GPUs, adversarial micro-batches and P.
"""

import torch


class EpochSampler:
    def __init__(self, n, seed):
        self.n = int(n)
        self.seed = int(seed)
        self._perms = {}

    def perm(self, epoch):
        p = self._perms.get(epoch)
        if p is None:
            g = torch.Generator().manual_seed(self.seed * 1_000_003 + 977 + int(epoch))
            p = torch.randperm(self.n, generator=g)
            self._perms = {k: v for k, v in self._perms.items() if k >= epoch - 1}
            self._perms[epoch] = p
        return p

    def indices(self, step, micro, micro_per_step, world, rank, p):
        """Indices for adversarial micro-batch ``micro`` of ``step`` (0 = first step after the anchor)."""
        base = ((int(step) * int(micro_per_step) + int(micro)) * int(world) + int(rank)) * int(p)
        out = []
        for q in range(base, base + int(p)):
            e, i = divmod(q, self.n)
            out.append(int(self.perm(e)[i]))
        return torch.tensor(out, dtype=torch.long)
