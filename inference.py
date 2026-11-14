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

"""Text-to-video sampling with DDMD-V.

Released one-step model (Hugging Face repo id or a local copy of it):

    python inference.py --prompt "A sleek spacecraft flies past a vast ringed planet, cinematic tracking shot."

A training checkpoint, loaded into the URSA teacher pipeline:

    python inference.py --model BAAI/URSA-1.7B-FSQ320 --checkpoint experiments/ddmd_v/checkpoints/checkpoint-2000 \
        --prompts_file prompts.txt

The URSA teacher itself (100-NFE reference): ``--model BAAI/URSA-1.7B-FSQ320 --steps 50 --guidance_scale 7``.
Video ``i`` uses seed ``--seed + i``; prompts get the ``motion=<score>, `` prefix the model was trained with.
"""

import argparse
import os
import re
import time

import torch

from ddmdv.modeling import load_pipeline, load_student
from diffnext.utils import export_to_video

NEGATIVE_PROMPT = ("worst quality, low quality, inconsistent motion, static, still, "
                   "blurry, jittery, distorted, ugly")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", "--teacher", dest="model", default="MeissonFlow/Mei",
                   help="URSA-layout pipeline: Hugging Face repo id or local directory")
    p.add_argument("--checkpoint", default=None,
                   help="optional student.pt (or a checkpoint-N directory) loaded into the pipeline's transformer")
    p.add_argument("--prompt", action="append", default=None, help="repeatable")
    p.add_argument("--prompts_file", default=None, help="one prompt per line")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--guidance_scale", type=float, default=1.0, help="> 1 enables CFG with the negative prompt")
    p.add_argument("--motion", type=float, default=9.0, help="motion score prefix; < 0 disables it")
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--height", type=int, default=320)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    p.add_argument("--out_dir", default="./samples")
    return p.parse_args()


def video_name(index, prompt):
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:48]
    return f"{index:03d}_{slug}.mp4"


def main():
    args = parse_args()
    prompts = list(args.prompt or [])
    if args.prompts_file:
        with open(args.prompts_file, encoding="utf-8") as f:
            prompts += [ln.strip() for ln in f if ln.strip()]
    if not prompts:
        raise SystemExit("pass --prompt or --prompts_file")
    os.makedirs(args.out_dir, exist_ok=True)

    t0 = time.time()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    pipe = load_pipeline(args.model, dtype).to("cuda")
    if args.checkpoint:
        load_student(pipe, args.checkpoint)
    print(f"loaded {args.model}{' + ' + args.checkpoint if args.checkpoint else ''} in {time.time() - t0:.1f}s")

    negative = NEGATIVE_PROMPT if args.guidance_scale > 1 else None  # unused without guidance
    for i, text in enumerate(prompts):
        prompt = f"motion={args.motion:.1f}, {text}" if args.motion >= 0 else text
        generator = torch.Generator("cuda").manual_seed(args.seed + i)
        torch.cuda.synchronize()
        t0 = time.time()
        frames = pipe(prompt=prompt, negative_prompt=negative, height=args.height, width=args.width,
                      num_frames=args.num_frames, num_inference_steps=args.steps,
                      guidance_scale=args.guidance_scale, generator=generator).frames[0]
        torch.cuda.synchronize()
        seconds = time.time() - t0
        path = export_to_video(frames, os.path.join(args.out_dir, video_name(i, text)), fps=args.fps)
        print(f"[{seconds:.2f}s] {path}")


if __name__ == "__main__":
    main()
