# ------------------------------------------------------------------------
# Copyright (c) 2024-present, BAAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ------------------------------------------------------------------------
"""3D transformer model for URSA."""

import torch
from torch import nn

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.modeling_outputs import Transformer2DModelOutput

from diffnext.models.embeddings import FlexRotaryEmbedding
from diffnext.models.text_encoders.qwen3 import Qwen3Config, Qwen3Model


class URSATransformer3DModel(ModelMixin, ConfigMixin):
    """3D transformer model for URSA."""

    @register_to_config
    def __init__(
        self,
        hidden_size=2048,
        intermediate_size=6144,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_hidden_layers=28,
        max_window_layers=28,
        rope_theta=1000000,
        vocab_size=215669,
        lm_vocab_size=151669,
        lm_head_size=64000,
        bov_token_id=151652,
        attn_implementation=None,
        **kwargs,
    ):
        super().__init__()
        qwen_config = Qwen3Config.from_dict(self._internal_dict)
        if not hasattr(qwen_config, "rope_theta"):  # transformers>=5 moves it into rope_parameters
            qwen_config.rope_theta = float(self._internal_dict.get("rope_theta", 10000.0))
        self.model = Qwen3Model(qwen_config)
        self.model.flex_rope = self.flex_rope = FlexRotaryEmbedding.from_config(self.model.config)
        [setattr(layer.self_attn, "is_causal", False) for layer in self.model.layers]
        self.lm_head = nn.Linear(hidden_size, lm_head_size, bias=False)

    def forward(self, input_ids, inputs_embeds=None, **kwargs) -> Transformer2DModelOutput:
        outputs = self.model(input_ids, inputs_embeds=inputs_embeds, **kwargs)
        return Transformer2DModelOutput(sample=self.lm_head(outputs[0]))
