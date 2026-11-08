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

"""DDMD-V training entry point.

    accelerate launch --config_file configs/accelerate/zero2.yaml --num_processes 8 \
        train.py config=configs/ddmd_v.yaml [key=value ...]
"""

import os

from ddmdv.modeling import isolate_remote_code_cache

isolate_remote_code_cache()

from diffnext.engine import engine_utils  # noqa: E402
from diffnext.utils import accelerate_utils, omegaconf_utils  # noqa: E402

from ddmdv.config import load_config  # noqa: E402
from ddmdv.trainer import DDMDVTrainer  # noqa: E402


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    config = load_config()
    os.makedirs(config.experiment.output_dir, exist_ok=True)
    accelerator = accelerate_utils.build_accelerator(config)
    accelerate_utils.build_wandb(config, accelerator=accelerator)
    logger = accelerate_utils.set_logger(config.experiment.output_dir, accelerator=accelerator)
    seed = int(config.training.seed) + accelerator.process_index
    engine_utils.manual_seed(seed, (accelerator.device.index, seed))
    if accelerator.is_main_process:
        omegaconf_utils.save_config(config, os.path.join(config.experiment.output_dir, "config.yaml"))
    logger.info(f"Config:\n{omegaconf_utils.config_to_yaml(config)}")
    use_attention_kernel(str(config.system.get("attention", "cudnn")), logger)
    DDMDVTrainer(config, accelerator, logger).train()


def use_attention_kernel(name, logger):
    """Process-wide SDPA preference. At the training length (33,601 tokens, full attention, GQA 16/8) attention is
    ~80% of a student forward+backward; on Hopper the cuDNN kernel is 1.6x faster per layer than PyTorch's built-in
    FlashAttention-2 (1.46x per student forward+backward) and its bf16 gradients are at least as close to fp32.
    ``default`` leaves the choice to PyTorch."""
    global _ATTENTION_PREFERENCE
    if name == "cudnn":
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # a generator-based context manager: keep it referenced, or garbage collection exits it at once
        _ATTENTION_PREFERENCE = sdpa_kernel([SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
                                             SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH],
                                            set_priority=True)
        _ATTENTION_PREFERENCE.__enter__()
        if not torch.backends.cuda.cudnn_sdp_enabled():
            raise RuntimeError("could not enable the cuDNN attention kernel")
    elif name != "default":
        raise ValueError(f"system.attention must be 'cudnn' or 'default', got {name!r}")
    logger.info(f"attention kernel preference: {name}")


_ATTENTION_PREFERENCE = None


if __name__ == "__main__":
    main()
