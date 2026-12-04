# DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator

[![arXiv](https://img.shields.io/badge/arXiv-2612.06298-b31b1b.svg)](https://arxiv.org/abs/2612.06298)
[![Hugging Face](https://img.shields.io/badge/🤗%20Huggingface-Model_Mei-yellow)](https://huggingface.co/MeissonFlow/Mei)
[![Demo](https://img.shields.io/badge/🤗%20Huggingface-Demo-blue)](https://huggingface.co/spaces/MeissonFlow/Mei)
[![GitHub](https://img.shields.io/badge/GitHub-Repo-181717?logo=github)](https://github.com/viiika/DDMD-V)

## News

- **[2027]** A stronger model will be coming soon. 
- **[2026.12]** **Mei**: 3rd-generation MeissonFlow foundation model released! [[Paper](https://arxiv.org/abs/2612.06298)] [[Code](https://github.com/viiika/DDMD-V)] [[Model](https://huggingface.co/MeissonFlow/Mei)] [[Demo](https://huggingface.co/spaces/MeissonFlow/Mei)]
- **[2026.02]** **Prism**: test-time scaling method for the 1st and 2nd-generation MeissonFlow foundation models released! [[Paper](https://arxiv.org/abs/2602.01842)] [[Code](https://github.com/viiika/Prism)]
- **[2025.10]** **From Masks to Worlds**: our roadmap from masked generation to world models released! [[Paper](https://arxiv.org/abs/2510.20668)] [[Code](https://github.com/M-E-AGI-Lab/Awesome-World-Models)]
- **[2025.10]** **Lumina-DiMOO**: the scaled version, an omni discrete diffusion model for multimodal generation and understanding. [[Paper](https://arxiv.org/abs/2510.06308)] [[Code](https://github.com/Alpha-VLLM/Lumina-DiMOO)] [[Model](https://huggingface.co/Alpha-VLLM/Lumina-DiMOO)]
- **[2025.05]** **Muddit**: 2nd-generation MeissonFlow foundation model released! [[Paper](https://arxiv.org/abs/2505.23606)] [[Code](https://github.com/M-E-AGI-Lab/Muddit)] [[Model](https://huggingface.co/MeissonFlow/Muddit)]
- **[2024.10]** **Meissonic**: 1st-generation MeissonFlow foundation model released! [[Paper](https://arxiv.org/abs/2410.08261)] [[Code](https://github.com/viiika/Meissonic)] [[Model](https://huggingface.co/MeissonFlow/Meissonic)]


## Introduction

**DDMD-V** (Discrete Distribution Matching Distillation for Video) distills the uniform discrete video diffusion model [URSA](https://github.com/baaivision/URSA) into a comparable one-step generator **Mei**.
It trains the one-step student with two complementary signals: On-policy categorical distribution matching, and Spatiotemporal adversarial supervision.

## Results

| Model | Steps | NFE | Latency per video (1×H200) | VBench Total |
|---|---|---|---|---|
| URSA-1.7B (teacher) | 50 | 100 | 72.26 s | 81.75 |
| Mei (DDMD-V) | 1 | 1 | 0.93 s | 82.25 |

More samples are on the [demo page](https://huggingface.co/spaces/MeissonFlow/Mei).

## Installation

```bash
conda create -n ddmdv python=3.14 -y
conda activate ddmdv
pip install -r requirements.txt
pip install -e .
```


## Inference

The released one-step model [Mei](https://huggingface.co/MeissonFlow/Mei) is a complete URSA pipeline
(transformer, tokenizer, scheduler, VAE) and is downloaded on first use:

```bash
python inference.py --prompt "A sleek spacecraft flies past a vast ringed planet, cinematic tracking shot."
```

The default generates 49 frames at 320×512 in one step, saved to `samples/`.
Use `--prompts_file prompts.txt` for one prompt per line, `--out_dir` to change the output and
`--model <dir>` for a local copy of the weights.
To sample a training checkpoint, load its `student.pt` into the URSA teacher pipeline:

```bash
python inference.py --model BAAI/URSA-1.7B-FSQ320 \
    --checkpoint experiments/ddmd_v/checkpoints/checkpoint-2000 --prompt "..."
```

## Training

Requires CUDA GPUs and a CUDA toolkit with `nvcc` under `CUDA_HOME`. Download the URSA teacher:

```bash
hf download BAAI/URSA-1.7B-FSQ320 --local-dir checkpoints/URSA-1.7B
```

Then download the [Koala-36M](https://huggingface.co/datasets/Koala-36M/Koala-36M-v1) caption CSVs
to `data/Koala-36M-v1/`, then prepare the prompt pool and teacher cache:

```bash
python scripts/build_prompt_pool.py --csv_dir data/Koala-36M-v1 --out data/koala_prompt_pool
bash scripts/gen_teacher_cache.sh
```

`gen_teacher_cache.sh` defaults to 8 GPUs × 1,200 pairs, written to
`data/teacher_cache_49f_9600/`.

Launch distillation with the default 8-GPU recipe (8 GPUs × 1 video × 10 accumulated micro-batches
= 80 videos per update, the layout of the released model):

```bash
bash scripts/train.sh configs/ddmd_v.yaml
```

Override configuration values on the command line, e.g. `training.max_train_steps=4000`.
The critic's input masking (the same random token replacement on real and student fields, rate ρ ~ U(0, 0.5)) is optional and off by default; enable it with `adversarial.token_replacement=true`.
Checkpoints are saved to `experiments/ddmd_v/checkpoints/checkpoint-<step>/`.
Resume with `experiment.resume_iter=<step>` using the same number of GPUs.

## Citation

If you find this work helpful, please consider citing:

```bibtex
@article{bai2026ddmdv,
  title={DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator},
  author={Bai, Jinbin and Zhu, Yuanzhi and Lu, Zheng and Feng, Aosong and Zhou, Zijian and Li, Jason and Yang, Ming-Hsuan},
  journal={arXiv preprint arXiv:2612.06298},
  year={2026}
}
```

## Acknowledgements

The teacher model and the `diffnext` library come from
[URSA](https://github.com/baaivision/URSA). The distillation builds on
[DMD/DMD2](https://github.com/tianweiy/DMD2) and [Di[M]O](https://github.com/yuanzhi-zhu/DiMO).

## License

Apache License 2.0. See [LICENSE](LICENSE).
