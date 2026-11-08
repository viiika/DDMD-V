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

"""On-policy categorical distribution matching.

Teacher and auxiliary denoiser are evaluated at the same corrupted state x_t. With
``a = softmax(aux logits)``, ``b = softmax(teacher logits)`` and ``r = log a - log b``, the
derivative of ``D_eta(a, b) = (1 - eta) KL(b || a) + eta KL(a || b)`` w.r.t. the auxiliary
logits is

    g = (1 - eta) (a - b) + eta * a * (r - <a, r>)                       (Eq. 7)

``g`` is detached and transferred to the student logits at the original source grid through
the linear surrogate ``<z_student, sg(g)>`` (Eq. 8). Everything is chunked over rows and over
the 64k vocabulary so no fp32 [B*N, K] tensor is materialised.
"""

import torch

T_LOW, T_HIGH = 0.05, 0.995


def guided_logits(z_cond, z_uncond, scale, t=None, trunc=1.0):
    """Classifier-free guidance on the teacher, combined in fp32 (the caller casts back once).

    Sample b is guided with ``scale`` when ``t[b] < trunc`` and left at scale 1 (the conditional
    logits) when ``t[b] >= trunc``; ``t=None`` or ``trunc >= 1`` guides every sample.
    """
    if t is None or trunc >= 1.0:
        return z_uncond.float() + scale * (z_cond - z_uncond).float()
    s = torch.where(t >= trunc, torch.ones_like(t), torch.full_like(t, scale)).float()
    return z_uncond.float() + s.view(-1, *([1] * (z_cond.dim() - 1))) * (z_cond - z_uncond).float()


def sample_t(batch_size, device, t_max=0.65):
    """Corruption times on URSA's metric path (t=0: source, t=1: clean data).

    ``t = 0.05 + (clamp(u, 0.05, 0.995) - 0.05) * (t_max - 0.05) / 0.945`` with ``u ~ U(0, 1)``:
    uniform on (0.05, t_max), with 5% of the draws exactly at 0.05 and 0.5% exactly at t_max.
    """
    t = torch.rand(batch_size, device=device).clamp(T_LOW, T_HIGH)
    return T_LOW + (t - T_LOW) * (t_max - T_LOW) / (T_HIGH - T_LOW)


def _logsumexp(z, vocab_chunk):
    m = torch.full((z.size(0), 1), -float("inf"), device=z.device, dtype=torch.float32)
    s = torch.zeros((z.size(0), 1), device=z.device, dtype=torch.float32)
    for j in range(0, z.size(1), vocab_chunk):
        c = z[:, j:j + vocab_chunk].float()
        m_new = torch.maximum(m, c.max(dim=-1, keepdim=True).values)
        s = s * torch.exp(m - m_new) + torch.exp(c - m_new).sum(dim=-1, keepdim=True)
        m = m_new
    return torch.log(s) + m


def distribution_matching(z_s, z_t, z_a, eta=0.5, row_chunk=16384, vocab_chunk=32768):
    """Surrogate distribution-matching loss, summed over tokens.

    Args:
        z_s: student logits [B, N, K] at the source grid (carries gradient).
        z_t: guided teacher logits [B, N, K] at x_t.
        z_a: auxiliary logits [B, N, K] at x_t.
        eta: 0 = forward KL, 0.5 = balanced Jeffreys (default), 1 = reverse KL.

    Returns:
        (sum_n <z_n, sg(g_n)>, sum_n |g_n|^2), each a scalar.
    """
    K = z_s.size(-1)
    z_flat, t_flat, a_flat = z_s.reshape(-1, K), z_t.reshape(-1, K), z_a.reshape(-1, K)
    dev = z_s.device
    loss = torch.zeros((), device=dev, dtype=torch.float32)
    grad_sq = torch.zeros((), device=dev, dtype=torch.float32)
    for i in range(0, z_flat.size(0), row_chunk):
        z_row, z_t_row, z_a_row = (x[i:i + row_chunk] for x in (z_flat, t_flat, a_flat))
        lse_t = _logsumexp(z_t_row, vocab_chunk)
        lse_a = _logsumexp(z_a_row, vocab_chunk)
        # <a, r> = KL(a || b), needed before the per-token direction can be formed.
        kl_ab = torch.zeros((z_row.size(0), 1), device=dev, dtype=torch.float32)
        for j in range(0, K, vocab_chunk):
            log_b = z_t_row[:, j:j + vocab_chunk].float() - lse_t
            log_a = z_a_row[:, j:j + vocab_chunk].float() - lse_a
            kl_ab = kl_ab + (torch.exp(log_a) * (log_a - log_b)).sum(dim=-1, keepdim=True)
        for j in range(0, K, vocab_chunk):
            log_b = z_t_row[:, j:j + vocab_chunk].float() - lse_t
            log_a = z_a_row[:, j:j + vocab_chunk].float() - lse_a
            a, b = torch.exp(log_a), torch.exp(log_b)
            g = ((1.0 - eta) * (a - b) + eta * (a * (log_a - log_b - kl_ab))).detach()
            loss = loss + (z_row[:, j:j + vocab_chunk].float() * g).sum()
            grad_sq = grad_sq + (g * g).sum()
    return loss, grad_sq
