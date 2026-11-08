#!/usr/bin/env bash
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

# Launch DDMD-V training on one node (default: 8 GPUs x 1 video x 10 micro-batches = 80 videos per update).
#   bash scripts/train.sh configs/ddmd_v.yaml [key=value ...]
#   MASTER_PORT=29500 bash scripts/train.sh configs/ddmd_v.yaml training.max_train_steps=4000
# Same per-update counts on 4 GPUs (80 videos, 40 cached pairs, 5 auxiliary and 5 critic updates):
#   NPROC=4 bash scripts/train.sh configs/ddmd_v.yaml training.gradient_accumulation_steps=20 adversarial.critic_accum=2
# or, with 2 videos per micro-batch:
#   NPROC=4 bash scripts/train.sh configs/ddmd_v.yaml data.batch_size_per_gpu=2 data.cache_batch_per_gpu=2
# Negative prompt (instead of "") as the unconditional branch of the teacher target: add distill.teacher_uncond=negative
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
CONFIG="${1:?usage: scripts/train.sh <config.yaml> [key=value ...]}"
shift
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
accelerate launch --config_file configs/accelerate/zero2.yaml \
  --num_machines 1 --machine_rank 0 --num_processes "${NPROC:-8}" \
  --main_process_port "${MASTER_PORT:-29500}" \
  train.py config="$CONFIG" "$@"
