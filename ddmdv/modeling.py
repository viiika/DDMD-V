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

"""Teacher, student and auxiliary networks, and the URSA token layout.

URSA consumes ``[text tokens | BOV | visual tokens]`` with visual codes shifted by the text
vocabulary size, and predicts each visual token from the position before it. All three
networks share this layout, so the helpers below are the single place where it is built.
"""

import copy
import os

import torch
import torch.nn.functional as F

TEMPORAL_STRIDE = 4
SPATIAL_STRIDE = 8


def isolate_remote_code_cache():
    """Give every process its own diffusers dynamic-module cache.

    URSA checkpoints load their components through ``trust_remote_code``; diffusers copies
    those modules into one shared directory, which races when several ranks load at once.
    Must run before diffusers is imported.
    """
    rank = os.environ.get("LOCAL_RANK") or os.environ.get("RANK") or "0"
    root = os.path.join(os.environ.get("TMPDIR", "/tmp"), "ddmdv_hf_modules")
    os.environ["HF_MODULES_CACHE"] = os.path.join(root, f"rank{rank}")
    os.makedirs(os.environ["HF_MODULES_CACHE"], exist_ok=True)


def latents_shape(num_frames, height, width):
    """Token grid (T, H, W) of a clip; 49x320x512 gives 13x40x64."""
    return (
        (num_frames - 1) // TEMPORAL_STRIDE + 1,
        height // SPATIAL_STRIDE,
        width // SPATIAL_STRIDE,
    )


def load_pipeline(path, dtype=torch.bfloat16):
    from diffnext.pipelines import URSAPipeline

    return URSAPipeline.from_pretrained(path, torch_dtype=dtype, trust_remote_code=True)


def load_raw_codebook(path):
    """The raw FSQ embedding table [K, 6] (the scheduler stores an L2-normalised copy)."""
    state = torch.load(os.path.join(path, "scheduler", "scheduler_model.pth"),
                       map_location="cpu", weights_only=False)
    return state["path.emb"].float()


def build_inputs(transformer, txt_ids, tokens, shape):
    """Return ``input_ids`` [B, L+N+1] and ``rope_pos`` [B, L+N+1, 3]."""
    B, L = txt_ids.shape
    N = shape[0] * shape[1] * shape[2]
    device = txt_ids.device
    cfg = transformer.config
    img_ids = F.pad(tokens.reshape(B, N) + cfg.lm_vocab_size, (1, 0), value=cfg.bov_token_id)
    input_ids = torch.cat([txt_ids, img_ids], dim=1)
    txt_pos = torch.arange(L, device=device).view(-1, 1).expand(-1, 3)
    blk_pos = transformer.model.flex_rope.get_pos(shape, txt_pos.size(0))
    rope_pos = torch.cat([txt_pos, blk_pos[0].to(device)], dim=0)
    return input_ids, rope_pos.unsqueeze(0).expand(B, -1, -1).contiguous()


def visual_logits(output, num_tokens):
    """Slice the transformer output to the visual-token logits [B, N, K]."""
    logits = output[0] if isinstance(output, (tuple, list)) else output.sample
    return logits[:, -(num_tokens + 1):-1]


def enable_gradient_checkpointing(transformer):
    backbone = transformer.model
    for method in ("gradient_checkpointing_enable", "enable_input_require_grads"):
        if hasattr(backbone, method):
            getattr(backbone, method)()
    for obj in (transformer, backbone, transformer.config, backbone.config):
        if hasattr(obj, "use_cache"):
            obj.use_cache = False
    for layer in backbone.layers:
        layer.gradient_checkpointing = True
        layer.self_attn.gradient_checkpointing = True
        layer.mlp.gradient_checkpointing = True


def reset_flex_attention(transformer):
    """Plain causal attention over independent sequences (no packed offsets)."""
    attn = transformer.flex_attn
    attn.offsets = attn.block_mask = attn.cu_offsets = None


class DistillationModels:
    """Frozen teacher, trainable one-step student and auxiliary denoiser.

    The student and the auxiliary denoiser both start from the teacher weights; the
    auxiliary copy receives a small Gaussian perturbation so the two are not identical at
    step 0.
    """

    def __init__(self, teacher_path, dtype=torch.bfloat16, aux_init_noise=0.0):
        pipe = load_pipeline(teacher_path, dtype)
        self.tokenizer = pipe.tokenizer
        self.scheduler = pipe.scheduler
        self.teacher = pipe.transformer.eval().requires_grad_(False)
        self.student = copy.deepcopy(self.teacher).train().requires_grad_(True)
        self.aux = copy.deepcopy(self.student).train().requires_grad_(True)
        if aux_init_noise > 0:
            with torch.no_grad():
                for p in self.aux.parameters():
                    p.add_(torch.randn_like(p) * aux_init_noise)
        for model in (self.teacher, self.student, self.aux):
            reset_flex_attention(model)

    @property
    def codebook_size(self):
        return self.scheduler.codebook_size


def resolve_student_checkpoint(path):
    """Accept a ``checkpoint-N`` directory or a ``student.pt`` file."""
    path = os.path.join(path, "student.pt") if os.path.isdir(path) else path
    if not os.path.isfile(path):
        raise FileNotFoundError(f"student checkpoint not found: {path}")
    return path


def load_student(pipe, checkpoint):
    """Load distilled student weights into a URSA pipeline's transformer."""
    state = torch.load(resolve_student_checkpoint(checkpoint), map_location="cpu")
    missing, unexpected = pipe.transformer.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"student checkpoint does not match URSA: {len(missing)} missing, "
                           f"{len(unexpected)} unexpected keys (e.g. {(missing or unexpected)[:3]})")
    return pipe
