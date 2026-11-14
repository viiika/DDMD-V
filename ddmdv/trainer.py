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

"""DDMD-V trainer (Algorithm 1).

Each micro-step:
  1. sample a uniform source grid, draw a student video x_hat ~ Cat(softmax(G(source, c)));
  2. re-corrupt it on URSA's metric path, x_t ~ q_t(.|x_hat);
  3. evaluate the guided teacher at x_t and update the auxiliary denoiser to reconstruct x_hat;
  4. adversarial branch on an independent cached teacher pair: update the critic, then form
     the student's adversarial loss against the updated critic;
  5. re-evaluate the auxiliary at x_t and backpropagate the distribution-matching surrogate
     into the student.
The student loss is L_DM + lambda_adv * L_adv. The student steps once every
``gradient_accumulation_steps`` micro-steps; the auxiliary denoiser and the critic step on their
own cadence (5:1 each).

Student, auxiliary and critic each own a DeepSpeed ZeRO-2 engine.
"""

import collections
import datetime
import os
import shutil

import deepspeed
import torch
import torch.nn.functional as F

from diffnext.engine import engine_utils
from diffnext.engine.lr_scheduler import ConstantLR
from diffnext.utils import accelerate_utils, profiler

from ddmdv import critic as adv
from ddmdv.data import PromptCollator, PromptPool, TeacherCache, motion_prefix
from ddmdv.matching import distribution_matching, guided_logits, sample_t
from ddmdv.modeling import (DistillationModels, build_inputs, enable_gradient_checkpointing,
                            latents_shape, load_raw_codebook, visual_logits)

# negative prompt of scripts/gen_teacher_cache.py and evaluations/vbench/sample.py
NEGATIVE_PROMPT = ("worst quality, low quality, inconsistent motion, static, still, "
                   "blurry, jittery, distorted, ugly")

ENGINES = ("student", "aux", "disc")  # ds_<name>/ directories inside a checkpoint


def _strip_auto(obj):
    """Drop Accelerate's "auto" placeholders; every value DeepSpeed needs is set explicitly."""
    if isinstance(obj, dict):
        return {k: _strip_auto(v) for k, v in obj.items() if not (isinstance(v, str) and v == "auto")}
    return obj


class DDMDVTrainer:
    def __init__(self, config, accelerator, logger):
        self.config, self.accelerator, self.logger = config, accelerator, logger
        self.device = accelerator.device
        self.rank, self.world = accelerator.process_index, accelerator.num_processes
        data, dm, adv_cfg = config.data, config.distill, config.adversarial
        opt, system = config.optim, config.system

        self.accum = int(config.training.gradient_accumulation_steps)
        self.aux_updates = int(dm.aux_updates_per_student)
        self.pair_every = int(adv_cfg.pair_every)
        self.critic_accum = int(adv_cfg.critic_accum)
        if self.accum % self.aux_updates:
            raise ValueError("aux_updates_per_student must divide gradient_accumulation_steps")
        if self.accum % self.pair_every or (self.accum // self.pair_every) % self.critic_accum:
            raise ValueError("pair_every and critic_accum must tile gradient_accumulation_steps")
        self.aux_accum = self.accum // self.aux_updates

        # ---- networks -------------------------------------------------------------------
        dtype = accelerate_utils.precision_to_dtype(config.training.mixed_precision)
        logger.info(f"loading teacher from {config.model.teacher}")
        self.models = DistillationModels(config.model.teacher, dtype, float(dm.aux_init_noise))
        self.teacher = self.models.teacher.to(self.device)
        self.scheduler = self.models.scheduler
        self.scheduler.to(device=self.device)
        self.tokenizer = self.models.tokenizer
        self.shape = latents_shape(int(data.num_frames), int(data.height), int(data.width))
        self.N = self.shape[0] * self.shape[1] * self.shape[2]
        self.K = self.models.codebook_size
        # unconditional branch of the guided teacher target: "" (default, as for the released model) or the
        # negative prompt that the teacher cache and the evaluated 50-step teacher use
        uncond = {"empty": "", "negative": NEGATIVE_PROMPT}[str(dm.get("teacher_uncond", "empty"))]
        logger.info(f"teacher CFG unconditional prompt: {uncond!r}")
        self.uncond_ids = self.tokenizer([uncond], max_length=int(data.max_prompt_length),
                                         padding="max_length", padding_side="left",
                                         truncation=True, return_tensors="pt").input_ids
        if system.gradient_checkpointing:
            enable_gradient_checkpointing(self.models.student)
            enable_gradient_checkpointing(self.models.aux)

        self.output_dir = config.experiment.output_dir
        self.global_step = int(config.experiment.resume_iter)
        if self.global_step > 0:
            ckpt = self._checkpoint_dir(self.global_step)
            logger.info(f"resuming student and auxiliary weights from {ckpt}")
            for name, module in (("student", self.models.student), ("aux", self.models.aux)):
                module.load_state_dict(torch.load(os.path.join(ckpt, f"{name}.pt"), map_location="cpu"))

        self.lambda_adv = float(adv_cfg.lambda_adv)
        self.token_replacement = bool(adv_cfg.get("token_replacement", False))
        self.eta = float(dm.eta)
        self.codebook = load_raw_codebook(config.model.teacher).to(self.device)

        # ---- teacher cache for the critic -------------------------------------------------
        self.seed = int(config.training.seed)
        self.cache = TeacherCache(data.teacher_cache, self.tokenizer, data.max_prompt_length,
                                  self.shape, self.seed)
        # cache epochs are counted from the step training first started at; "pair_step0" is the
        # same anchor under the name used by the original training script
        self.cache_step0 = self.global_step
        saved = {}
        if self.global_step > 0:
            state = os.path.join(self._checkpoint_dir(self.global_step), "train_state.pt")
            if os.path.exists(state):
                saved = torch.load(state, map_location="cpu")
                self.cache_step0 = int(saved.get("cache_step0", saved.get("pair_step0", self.global_step)))
        draws = (self.accum // self.pair_every) * self.world * min(
            int(data.cache_batch_per_gpu), len(self.cache))
        logger.info(f"teacher cache: {len(self.cache)} pairs, {draws} draws per step, one pass "
                    f"every {len(self.cache) / draws:.1f} steps (counted from step {self.cache_step0})")

        # ---- DeepSpeed engines --------------------------------------------------------------
        ds_plugin = getattr(accelerator.state, "deepspeed_plugin", None)
        base_ds = _strip_auto(dict(getattr(ds_plugin, "deepspeed_config", {}) or {}))
        base_ds.pop("gradient_accumulation_steps", None)
        base_ds.pop("train_batch_size", None)
        base_ds["gradient_clipping"] = float(opt.grad_clip)
        self.micro_bs = int(data.batch_size_per_gpu)

        def make_engine(module, lr, betas, weight_decay, accum, ds_cfg):
            ds_cfg = dict(ds_cfg)
            ds_cfg["gradient_accumulation_steps"] = int(accum)
            ds_cfg["train_micro_batch_size_per_gpu"] = self.micro_bs
            ds_cfg["train_batch_size"] = self.micro_bs * self.world * int(accum)
            optimizer = torch.optim.AdamW([{"params": list(module.parameters()), "lr": float(lr),
                                            "betas": tuple(betas), "weight_decay": weight_decay}])
            engine, optimizer, _, _ = deepspeed.initialize(
                model=module, optimizer=optimizer, config=ds_cfg,
                model_parameters=[p for p in module.parameters() if p.requires_grad])
            return engine, optimizer

        betas, wd = list(opt.betas), float(opt.weight_decay)
        self.engine_s, self.opt_s = make_engine(self.models.student, opt.lr_student, betas, wd,
                                                self.accum, base_ds)
        self.engine_a, self.opt_a = make_engine(self.models.aux, opt.lr_aux, betas, wd,
                                                self.aux_accum, base_ds)
        critic = adv.SpatiotemporalCritic(in_ch=self.codebook.shape[1], width=int(adv_cfg.width),
                                          n_layers=int(adv_cfg.layers), t_kernel=int(adv_cfg.t_kernel))
        critic = critic.to(device=self.device, dtype=torch.float32)
        fp32_ds = {k: v for k, v in base_ds.items() if k not in ("bf16", "fp16")}
        self.engine_d, _ = make_engine(critic, adv_cfg.lr, (0.0, 0.99), 0.0, self.critic_accum, fp32_ds)
        self.adv_generator = torch.Generator(device=self.device).manual_seed(7717 + self.rank)
        logger.info(f"critic: {sum(p.numel() for p in critic.parameters()) / 1e6:.2f}M params, "
                    f"input=raw expected embedding, t_kernel={adv_cfg.t_kernel}, "
                    f"lambda_adv={self.lambda_adv}, token replacement "
                    + (f"rho~U({adv_cfg.replace_min}, {adv_cfg.replace_max})" if self.token_replacement else "off"))
        if self.global_step > 0:
            self._load_optimizer_states()

        # constant LR after a linear warmup; the auxiliary scheduler counts auxiliary updates
        self.sched_s = ConstantLR(lr_max=float(opt.lr_student), warmup_steps=int(opt.warmup_steps))
        self.sched_a = ConstantLR(lr_max=float(opt.lr_aux),
                                  warmup_steps=int(opt.warmup_steps) * self.aux_updates)
        self.sched_s._step_count = self.global_step
        self.sched_a._step_count = self.global_step * self.aux_updates

        # ---- prompts: index-based draws from a fixed pool, different on every GPU -----------
        prefix = motion_prefix(float(data.motion_score), "g")
        self.prompt_pool = PromptPool(data.prompt_pool, seed=int(config.training.seed))
        self.collate = PromptCollator(self.tokenizer, data.max_prompt_length, prefix)
        self.prompts_per_step = self.micro_bs * self.world * self.accum
        # samples are numbered globally from the first step of the run; a resumed run continues
        # from the count stored in its checkpoint, on the same pool
        pool_id = saved.get("prompt_pool")
        if pool_id is not None and pool_id != self.prompt_pool.identity:
            raise ValueError(f"prompt pool {data.prompt_pool} {self.prompt_pool.identity} is not the "
                             f"pool this run was trained on {pool_id}")
        self.prompt_step0 = self.global_step
        self.prompt_k0 = int(saved.get("prompt_samples", self.global_step * self.prompts_per_step))
        steps_left = (len(self.prompt_pool) - self.prompt_k0) // self.prompts_per_step
        logger.info(f"prompt pool: {len(self.prompt_pool)} captions, {self.prompts_per_step} different "
                    f"prompts per step, {self.prompt_k0} drawn before this launch")
        if not self.prompt_pool.deduplicated:
            logger.warning("the prompt pool has no deduplication record (meta.json): rows may repeat "
                           "caption texts; rebuild it with scripts/build_prompt_pool.py")
        elif self.global_step + steps_left < int(config.training.max_train_steps):
            logger.warning(f"the pool runs out at step {self.global_step + steps_left}; prompts "
                           f"repeat after that")
        self.metrics = collections.OrderedDict()
        self.lr_used = {"student": 0.0, "aux": 0.0}   # learning rates of the latest updates, for the log
        logger.info(f"tokens per video {self.N} ({self.shape}), vocabulary {self.K}, prompt prefix "
                    f"{prefix!r}, effective batch {self.micro_bs * self.world * self.accum}, "
                    f"aux:student {self.aux_updates}:1, critic:student "
                    f"{self.accum // (self.pair_every * self.critic_accum)}:1")

    # ------------------------------------------------------------------------------------------
    def _checkpoint_dir(self, step):
        return os.path.join(self.output_dir, "checkpoints", f"checkpoint-{step}")

    def _engines(self):
        return list(zip(ENGINES, (self.engine_s, self.engine_a, self.engine_d)))

    def _load_optimizer_states(self):
        """Restore the student, auxiliary and critic engines (Adam moments included); a missing
        or unreadable state is an error, a resume never restarts an optimizer cold."""
        ckpt = self._checkpoint_dir(self.global_step)
        for name, engine in self._engines():
            path = os.path.join(ckpt, f"ds_{name}")
            loaded, _ = engine.load_checkpoint(path, tag="engine", load_module_strict=False,
                                               load_optimizer_states=True,
                                               load_lr_scheduler_states=False)
            if loaded is None:
                raise RuntimeError(f"could not restore the {name} engine from {path}/engine")
            self.logger.info(f"restored {name} engine state from {path}/engine")

    def _student_backward(self, loss, boundary):
        """Backward into the student engine; the loss is already divided by the accumulation."""
        self.engine_s.set_gradient_accumulation_boundary(bool(boundary))
        self.engine_s.backward(loss, scale_wrt_gas=False)

    def _forward(self, engine, ids, rope_pos):
        return visual_logits(engine(ids, rope_pos=rope_pos), self.N)

    # ------------------------------------------------------------------------------------------
    def micro_step(self, step, micro_idx):
        dm, system = self.config.distill, self.config.system
        B, N, K, device = self.micro_bs, self.N, self.K, self.device
        is_last = micro_idx == self.accum - 1
        stats = {}

        self.lr_used["student"] = self.sched_s.get_lr()
        for g in self.opt_s.param_groups:
            g["lr"] = self.lr_used["student"]
        first = PromptPool.first_sample(step, self.prompts_per_step, self.prompt_step0, self.prompt_k0)
        captions = self.prompt_pool.prompts(first, micro_idx, self.rank, self.world, B)
        txt = self.collate(captions).to(device, non_blocking=True)
        txt_uncond = self.uncond_ids.expand(B, -1).to(device)

        # 1. student sample from a uniform categorical source
        x_init = torch.randint(0, K, (B, *self.shape), device=device, dtype=torch.long)
        ids_init, rope_init = build_inputs(self.teacher, txt, x_init, self.shape)
        with torch.no_grad():
            probs = F.softmax(self._forward(self.engine_s, ids_init, rope_init), dim=-1)
            x_hat = torch.multinomial(probs.view(-1, K), 1).view(B, *self.shape)
            flat = probs.view(-1, K)
            ent = maxp = 0.0
            for i in range(0, flat.size(0), 2048):
                p = flat[i:i + 2048].float()
                ent += float(-(p * (p + 1e-8).log()).sum())
                maxp += float(p.max(dim=-1).values.sum())
            stats["student/entropy"] = ent / flat.size(0)
            stats["student/max_prob"] = maxp / flat.size(0)
            del probs, flat

        # 2. re-corrupt on the teacher's metric path
        t = sample_t(B, device, float(dm.t_max))
        with torch.no_grad():
            x_t = self.scheduler.add_noise(x_hat, t)

        # 3. guided teacher target at x_t
        with torch.no_grad():
            ids_dual, rope_dual = build_inputs(self.teacher, torch.cat([txt, txt_uncond]),
                                               torch.cat([x_t, x_t]), self.shape)
            z_dual = self._forward(self.teacher, ids_dual, rope_dual)
            z_cond, z_uncond = z_dual[:B].clone(), z_dual[B:].clone()
            ids_t, rope_t = ids_dual[:B], rope_dual[:B]
            del z_dual
            warmup = int(dm.teacher_cfg_warmup_steps)
            p_guided = min(1.0, step / warmup) if warmup > 0 else 1.0
            use_guided = torch.rand(B, device=device) < p_guided
            z_guided = guided_logits(z_cond, z_uncond, float(dm.teacher_cfg_scale), t=t,
                                     trunc=float(dm.get("teacher_cfg_trunc", 0.95)))
            z_teacher = torch.where(use_guided.view(-1, 1, 1), z_guided, z_cond).to(z_cond.dtype)
            del z_cond, z_uncond, z_guided

        # 4. auxiliary denoiser: reconstruct the student sample from x_t
        self.lr_used["aux"] = self.sched_a.get_lr()
        for g in self.opt_a.param_groups:
            g["lr"] = self.lr_used["aux"]
        z_aux = self._forward(self.engine_a, ids_t, rope_t)
        loss_aux = F.cross_entropy(z_aux.reshape(B * N, K), x_hat.reshape(B * N))
        aux_boundary = (micro_idx + 1) % self.aux_accum == 0
        self.engine_a.set_gradient_accumulation_boundary(aux_boundary)
        self.engine_a.backward(loss_aux)
        if aux_boundary:
            self.engine_a.step()
            self.sched_a.step()
        stats["loss/aux_ce"] = float(loss_aux.detach())
        del z_aux, loss_aux

        # 5. spatiotemporal adversarial supervision on an independent cached teacher pair
        if (micro_idx + 1) % self.pair_every == 0:
            stats.update(self._adversarial(micro_idx))

        # 6. distribution matching at the original source grid
        with torch.no_grad():
            z_aux = self._forward(self.engine_a, ids_t, rope_t)
        z_s = self._forward(self.engine_s, ids_init, rope_init)
        dm_sum, grad_sq = distribution_matching(
            z_s, z_teacher, z_aux, eta=self.eta,
            row_chunk=int(system.row_chunk), vocab_chunk=int(system.vocab_chunk))
        loss_dm = dm_sum / (B * N)
        stats["logits/student_max"] = float(z_s.detach().max())
        del z_aux, z_teacher
        self._student_backward(loss_dm / self.accum, boundary=is_last)
        if is_last:
            self.engine_s.step()
            self.sched_s.step()
        stats.update({"loss/dm": float(loss_dm.detach()), "dm/grad_norm": float(grad_sq.sqrt()),
                      "teacher/guided_frac": float(use_guided.float().mean())})
        del z_s
        return stats

    def _adversarial(self, micro_idx):
        cfg = self.config.adversarial
        P = min(int(self.config.data.cache_batch_per_gpu), len(self.cache))
        N, K, device, emb = self.N, self.K, self.device, self.codebook
        txt, x_init, y = self.cache.sample(
            self.global_step - 1 - self.cache_step0, micro_idx // self.pair_every,
            self.accum // self.pair_every, self.world, self.rank, P, device)
        self.adv_generator.manual_seed(7717 + self.rank + 1_000_003 * self.global_step + 7919 * micro_idx)
        ids, rope = build_inputs(self.teacher, txt, x_init, self.shape)
        z_pair = self._forward(self.engine_s, ids, rope)

        stats = {}
        real_tokens = y.reshape(P, N)
        fake = adv.student_field(z_pair, emb, int(self.config.system.critic_chunk))
        if self.token_replacement:  # optional input masking: the same replacement on both fields
            rate = float(torch.empty((), device=device).uniform_(
                float(cfg.replace_min), float(cfg.replace_max), generator=self.adv_generator).item())
            mask, codes = adv.shared_replacement((P, N), K, rate, device, self.adv_generator)
            real_tokens = adv.replace_tokens(real_tokens, mask, codes)
            fake = adv.replace_field(fake, mask, codes, emb)
            stats["critic/replace_rate"] = rate
        real = adv.to_grid(emb.index_select(0, real_tokens.reshape(-1)).view(P, N, -1), self.shape)
        fake = adv.to_grid(fake, self.shape)

        # critic update on a detached student field
        d_real = self.engine_d(real)
        d_fake = self.engine_d(fake.detach())
        loss_d = adv.critic_loss(d_real, d_fake)
        critic_boundary = ((micro_idx + 1) // self.pair_every) % self.critic_accum == 0
        self.engine_d.set_gradient_accumulation_boundary(critic_boundary)
        self.engine_d.backward(loss_d)
        if critic_boundary:
            self.engine_d.step()

        # student adversarial loss against the updated critic
        loss_adv = adv.adversarial_loss(self.engine_d(fake))
        self._student_backward(self.lambda_adv * loss_adv / (self.accum / self.pair_every),
                               boundary=False)
        with torch.no_grad():
            accuracy = ((d_real > 0).float().mean() + (d_fake < 0).float().mean()) / 2
        stats.update({"critic/loss": float(loss_d.detach()), "critic/real_logit": float(d_real.mean()),
                      "critic/fake_logit": float(d_fake.mean()), "critic/accuracy": float(accuracy),
                      "loss/adv": float(loss_adv.detach())})
        del z_pair, real, fake, d_real, d_fake, loss_d, loss_adv
        return stats

    # ------------------------------------------------------------------------------------------
    def train(self):
        cfg = self.config.experiment
        max_steps = int(self.config.training.max_train_steps)
        timer = profiler.Timer()
        self.logger.info(f"training from step {self.global_step} to {max_steps}")
        while self.global_step < max_steps:
            self.global_step += 1
            # every random stream (torch, critic, cache, prompts) is a function of (seed, rank, step),
            # so a resumed run draws exactly what an uninterrupted one would
            step_seed = self.seed + self.rank + 1_000_003 * self.global_step
            engine_utils.manual_seed(step_seed, (self.device.index, step_seed))
            with timer.tic_and_toc():
                for micro_idx in range(self.accum):
                    stats = self.micro_step(self.global_step, micro_idx)
            stats = self._all_ranks_mean(stats)
            for k, v in stats.items():
                self.metrics.setdefault(k, profiler.SmoothedValue()).update(v)
            if self.global_step % int(cfg.log_every) == 0:
                self._log(timer)
            if self.global_step % int(cfg.save_every) == 0:
                self.save(self.global_step)
        self.accelerator.wait_for_everyone()
        self.save(self.global_step, tag="final")
        self.accelerator.end_training()

    def _all_ranks_mean(self, stats):
        if self.world <= 1:
            return stats
        keys = sorted(stats)
        local = torch.tensor([float(stats[k]) for k in keys], device=self.device)
        torch.distributed.all_reduce(local)
        return {k: float(v) / self.world for k, v in zip(keys, local.tolist())}

    def _log(self, timer):
        # global_step counts completed steps (1, 2, ...); profiler.get_progress assumes a 0-based index
        max_steps = int(self.config.training.max_train_steps)
        eta = datetime.timedelta(seconds=int(timer.average_time * max(0, max_steps - self.global_step)))
        self.logger.info(f"Iteration {self.global_step}, lr_student={self.lr_used['student']:.2e} "
                         f"lr_aux={self.lr_used['aux']:.2e}, < PROGRESS: {self.global_step / max_steps:.2%} | "
                         f"SPEED: {timer.average_time:.3f}s / step | ETA: {eta} >")
        for k, v in self.metrics.items():
            self.logger.info(f"    {k}: {v}")
        logs = {k: v.median for k, v in self.metrics.items()}
        logs["lr_student"] = self.lr_used["student"]
        self.accelerator.log(logs, step=self.global_step)
        self.metrics.clear()

    def save(self, step, tag=None):
        """Write ``student.pt``, ``aux.pt``, DeepSpeed engine states and ``train_state.pt``."""
        ckpt = os.path.join(self.output_dir, "checkpoints", f"checkpoint-{tag or step}")
        for name, engine in self._engines():  # collective: every rank participates
            engine.save_checkpoint(os.path.join(ckpt, f"ds_{name}"), tag="engine")
        self._prune_optimizer_states()
        if not self.accelerator.is_main_process:
            return
        torch.save(self.models.student.state_dict(), os.path.join(ckpt, "student.pt"))
        torch.save(self.models.aux.state_dict(), os.path.join(ckpt, "aux.pt"))
        torch.save({"global_step": step, "cache_step0": getattr(self, "cache_step0", 0),
                    "prompt_samples": self.prompt_k0 + (step - self.prompt_step0) * self.prompts_per_step,
                    "prompt_pool": self.prompt_pool.identity},
                   os.path.join(ckpt, "train_state.pt"))
        self.logger.info(f"saved {ckpt}")

    def _prune_optimizer_states(self):
        """Keep student/aux engine states only for the newest ``keep_optimizer_states`` checkpoints."""
        keep = int(self.config.experiment.keep_optimizer_states)
        root = os.path.join(self.output_dir, "checkpoints")
        steps = sorted((int(d.split("-")[1]) for d in os.listdir(root)
                        if d.startswith("checkpoint-") and d.split("-")[1].isdigit()), reverse=True)
        for old in steps[keep:]:
            for name in ("student", "aux"):
                path = os.path.join(root, f"checkpoint-{old}", f"ds_{name}")
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
