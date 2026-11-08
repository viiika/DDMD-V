# DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator

[![arXiv](https://img.shields.io/badge/arXiv-2410.08261-b31b1b.svg)](https://arxiv.org/abs/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Huggingface-Model_Mei-yellow)](https://huggingface.co/MeissonFlow/Mei)
[![GitHub](https://img.shields.io/badge/GitHub-Repo-181717?logo=github)](https://github.com/viiika/DDMD-V)


## Introduction

**DDMD-V** (Discrete Distribution Matching Distillation for Video) distills the uniform discrete video diffusion model [URSA](https://github.com/baaivision/URSA) into a comparable one-step generator **Mei**.
It trains the one-step student with two complementary signals: On-policy categorical distribution matching, and Spatiotemporal adversarial supervision.

## Results

## Installation

```bash
conda create -n ddmdv python=3.14 -y
conda activate ddmdv
pip install -r requirements.txt
pip install -e .
```


## Inference

Download the URSA teacher (also provides the tokenizer, scheduler and VAE for inference):

```bash
hf download BAAI/URSA-1.7B-FSQ320 --local-dir checkpoints/URSA-1.7B
```

Place the distilled student state dict at `checkpoints/ddmd_v/student.pt`, or pass a training
checkpoint directory containing `student.pt`:

```bash
python inference.py --checkpoint checkpoints/ddmd_v/student.pt \
    --prompt "A sleek spacecraft flies past a vast ringed planet, cinematic tracking shot."
```

The default generates 49 frames at 320×512 in one step, saved to `samples/`.
Use `--prompts_file prompts.txt` for one prompt per line and `--out_dir` to change the output.

## Training

Requires CUDA GPUs and a CUDA toolkit with `nvcc` under `CUDA_HOME`.
Download the [Koala-36M](https://huggingface.co/datasets/Koala-36M/Koala-36M-v1) caption CSVs
to `data/Koala-36M-v1/`, then prepare the prompt pool and teacher cache:

```bash
python scripts/build_prompt_pool.py --csv_dir data/Koala-36M-v1 --out data/koala_prompt_pool
bash scripts/gen_teacher_cache.sh
```

`gen_teacher_cache.sh` defaults to 8 GPUs × 1,200 pairs, written to
`data/teacher_cache_49f_9600/`. Set `NGPU=4 PAIRS_PER_GPU=2400` to use 4 GPUs.

Launch distillation with the default 8-GPU recipe (8 GPUs × 1 video × 10 accumulated micro-batches
= 80 videos per update, the layout of the released model):

```bash
bash scripts/train.sh configs/ddmd_v.yaml
```

On 4 GPUs, the following keeps every per-update count (80 videos, 40 cached pairs, 5 auxiliary and
5 critic updates):

```bash
NPROC=4 bash scripts/train.sh configs/ddmd_v.yaml training.gradient_accumulation_steps=20 adversarial.critic_accum=2
```

Override configuration values on the command line, e.g. `training.max_train_steps=4000`.
Checkpoints are saved to `experiments/ddmd_v/checkpoints/checkpoint-<step>/`.
Resume with `experiment.resume_iter=<step>` using the same number of GPUs.

## Citation

TODO

## Acknowledgements

The teacher model and the `diffnext` library come from
[URSA](https://github.com/baaivision/URSA). The distillation builds on
[DMD/DMD2](https://github.com/tianweiy/DMD2) and [Di[M]O](https://github.com/yuanzhi-zhu/DiMO).

## License

Apache License 2.0. See [LICENSE](LICENSE).
