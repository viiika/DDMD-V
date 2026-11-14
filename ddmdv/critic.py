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

"""Spatiotemporal adversarial supervision in FSQ embedding space.

The critic compares student token fields with cached teacher generations for the same text
condition and source grid. Real fields are codebook embeddings ``E[y]``; the student field is
the raw expected embedding of its logits, ``h = sum_k pi_k E_k``, which passes the adversarial
gradient back to the categorical logits.

Optional input masking (``adversarial.token_replacement``, off by default): before
discrimination both fields receive the same token replacement, positions replaced with
probability rho ~ U(replace_min, replace_max) by the same random codes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class _ExpectedEmbedding(torch.autograd.Function):
    """h = softmax(z) @ E with the closed-form backward dL/dz = p * (E g - <h, g>).

    Chunked over rows so the [M, K] probabilities are never held for autograd.
    """

    @staticmethod
    def forward(ctx, z, emb, chunk):
        out = torch.empty((z.shape[0], emb.shape[1]), device=z.device, dtype=torch.float32)
        for s in range(0, z.shape[0], chunk):
            out[s:s + chunk] = torch.softmax(z[s:s + chunk].float(), dim=-1) @ emb
        ctx.save_for_backward(z, emb, out)
        ctx.chunk = chunk
        return out

    @staticmethod
    def backward(ctx, grad_out):
        z, emb, out = ctx.saved_tensors
        grad_z = torch.empty_like(z)
        g = grad_out.float()
        for s in range(0, z.shape[0], ctx.chunk):
            e = s + ctx.chunk
            p = torch.softmax(z[s:e].float(), dim=-1)
            dot = (out[s:e] * g[s:e]).sum(-1, keepdim=True)
            grad_z[s:e] = (p * (g[s:e] @ emb.t() - dot)).to(z.dtype)
        return grad_z, None, None


def student_field(z, emb, chunk=8192):
    """Differentiable student FSQ field [P, N, D] (raw expected embedding) from logits [P, N, K]."""
    P, N, K = z.shape
    return _ExpectedEmbedding.apply(z.reshape(P * N, K), emb, chunk).view(P, N, emb.shape[1])


def shared_replacement(shape, codebook_size, rate, device, generator=None):
    """One (mask, replacement codes) draw applied to both real and student fields."""
    mask = torch.rand(shape, device=device, generator=generator) < rate
    codes = torch.randint(0, codebook_size, shape, device=device, generator=generator,
                          dtype=torch.long)
    return mask, codes


def replace_tokens(tokens, mask, codes):
    return torch.where(mask, codes, tokens)


def replace_field(field, mask, codes, emb):
    replaced = emb.index_select(0, codes.reshape(-1)).view(*codes.shape, emb.shape[1])
    return torch.where(mask.unsqueeze(-1), replaced, field)


def to_grid(field, shape):
    """[P, N, D] -> [P, D, T, H, W]."""
    P, N, D = field.shape
    return field.view(P, *shape, D).permute(0, 4, 1, 2, 3).contiguous()


class SpatiotemporalCritic(nn.Module):
    """Spectrally normalised 3D patch critic on 6 x 13 x 40 x 64 FSQ fields (Table 4).

    Returns [P, 32] patch logits for the default geometry. ``t_kernel=1`` removes the
    temporal extent of every convolution.
    """

    def __init__(self, in_ch=6, width=96, n_layers=3, t_kernel=3):
        super().__init__()
        pad = (t_kernel // 2, 1, 1)
        layers = [spectral_norm(nn.Conv3d(in_ch, width, (t_kernel, 4, 4), (1, 2, 2), pad)),
                  nn.LeakyReLU(0.2, inplace=True)]
        c = width
        for i in range(n_layers):
            c_out = min(c * 2, width * 4)
            stride = (2 if i > 0 else 1, 2, 2)
            layers += [spectral_norm(nn.Conv3d(c, c_out, (t_kernel, 4, 4), stride, pad)),
                       nn.GroupNorm(min(32, c_out // 4), c_out),
                       nn.LeakyReLU(0.2, inplace=True)]
            c = c_out
        layers += [spectral_norm(nn.Conv3d(c, 1, (t_kernel, 3, 3), 1, pad))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).flatten(1)


def critic_loss(real_logits, fake_logits):
    return F.softplus(fake_logits).mean() + F.softplus(-real_logits).mean()


def adversarial_loss(fake_logits):
    return F.softplus(-fake_logits).mean()
