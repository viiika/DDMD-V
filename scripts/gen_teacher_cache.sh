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

# Generate the critic's teacher cache with one generator process per GPU.
#   bash scripts/gen_teacher_cache.sh                      # 8 GPUs x 1,200 = 9,600 pairs
#   NGPU=4 PAIRS_PER_GPU=2400 bash scripts/gen_teacher_cache.sh
#   MOTION_FORMAT=g bash scripts/gen_teacher_cache.sh      # teacher prefix "motion=9, " instead of "motion=9.0, "
# Interrupted generators resume from their last complete shard when relaunched.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
NGPU="${NGPU:-8}"
PAIRS_PER_GPU="${PAIRS_PER_GPU:-1200}"
TEACHER="${TEACHER:-./checkpoints/URSA-1.7B}"
PROMPTS="${PROMPTS:-./data/Koala-36M-v1/*.csv}"
OUT="${OUT:-./data/teacher_cache_49f_9600}"
MOTION_FORMAT="${MOTION_FORMAT:-1f}"
mkdir -p "$OUT/logs"
for g in $(seq 0 $((NGPU - 1))); do
  CUDA_VISIBLE_DEVICES=$g HF_MODULES_CACHE="${TMPDIR:-/tmp}/ddmdv_hf_modules/gen$g" \
  python scripts/gen_teacher_cache.py \
    --teacher "$TEACHER" --out_dir "$OUT" --csv_glob "$PROMPTS" \
    --num_pairs "$PAIRS_PER_GPU" --rank "$g" --motion_prefix_format "$MOTION_FORMAT" > "$OUT/logs/rank$g.log" 2>&1 &
done
wait
echo "teacher cache written to $OUT"
