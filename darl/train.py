# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: Apache-2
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

"""DARL post-training.

Per step: take a batch of training windows, draw ``K`` paths per series from
the sampler (``darl.sampler``: ``qge``, the kernel around the trainable decision
path, or ``pl``, the forecaster's own quantile distribution), charge each path
with the task's decision layer on the realized future, form group-relative
advantages (``darl.advantage_normalization``: ``none`` = leave-one-out, ``std`` =
divided by the group standard deviation), and take one gradient step on
``-mean(A * log pi)``. With ``qge`` the pretrained model is kept frozen and only
sets the kernel widths. Every ``eval_interval`` steps the q50 decision cost
on the fixed validation subset is measured; the best checkpoint is kept.

    python -m darl.train --config configs/callcenter/moirai2.yaml --output runs/callcenter_moirai2
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn

from .backbones import build_policy, save_policy
from .config import load_config
from .evaluate import validation_cost
from .objective import advantages, reinforce_loss
from .tasks import build_task


def lr_schedule(
    name: str, warmup: int, total: int, min_ratio: float = 0.0, decay_fraction: float = 1 / 3
):
    def constant_with_warmup(step):
        return step / max(1, warmup) if step < warmup else 1.0

    decay_start = max(warmup, total - int(round(decay_fraction * total)))

    def constant_then_cosine(step):
        if step < warmup:
            return step / max(1, warmup)
        if step < decay_start:
            return 1.0
        progress = min(1.0, (step - decay_start) / max(1, total - decay_start))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    schedules = dict(
        constant_with_warmup=constant_with_warmup, constant_then_cosine=constant_then_cosine
    )
    if name not in schedules:
        raise ValueError(f"lr scheduler must be one of {sorted(schedules)}")
    return schedules[name]


def parameter_groups(
    model: nn.Module, weight_decay: float, *, decay_embeddings: bool
) -> list[dict]:
    """Weight decay on matrix weights only; never on biases or norm scales.

    Embedding tables are decayed for Chronos-2 and not for Moirai 2.0, as in the
    original training code of each backbone.
    """
    decay, no_decay = [], []
    for module in model.modules():
        for name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad:
                continue
            embedding = isinstance(module, nn.Embedding) and not decay_embeddings
            if name.endswith("bias") or parameter.ndim < 2 or embedding:
                no_decay.append(parameter)
            else:
                decay.append(parameter)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(cfg, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output / "config.yaml", resolve=True)
    training, darl, opt = cfg.training, cfg.darl, cfg.optimizer
    seed_everything(int(training.seed))
    task = build_task(cfg)
    policy = build_policy(cfg, trainable=True, bounds=task.forecast_bounds())
    device = policy.device
    groups = parameter_groups(
        policy.model, float(opt.weight_decay), decay_embeddings=cfg.model.family == "chronos2"
    )
    optimizer = torch.optim.AdamW(
        groups, lr=float(opt.lr), betas=tuple(opt.betas), eps=float(opt.eps)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_schedule(
            str(opt.lr_scheduler),
            int(opt.warmup_steps),
            int(training.max_steps),
            float(opt.get("min_lr_ratio", 0.0)),
        ),
    )
    autocast = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if training.get("precision", "fp32") == "bf16-mixed" and device.type == "cuda"
        else contextlib.nullcontext()
    )
    generator = torch.Generator(device=device).manual_seed(int(training.seed))
    group, horizon = int(darl.group_size), task.horizon
    parameters = [p for p in policy.model.parameters() if p.requires_grad]
    history_path = output / "validation_history.jsonl"
    best = {"step": None, "value": math.inf}

    def validate(step: int) -> None:
        value = validation_cost(task, policy)
        with history_path.open("a") as stream:
            stream.write(json.dumps({"step": step, "validation_cost": value}) + "\n")
        print(f"[validation] step {step}: q50 cost {value:.6f}", flush=True)
        if step > 0 and value < best["value"]:
            previous = best["step"]
            best.update(step=step, value=value)
            save_policy(policy, output / f"checkpoint-{step}")
            if previous is not None and previous != step:
                shutil.rmtree(output / f"checkpoint-{previous}", ignore_errors=True)
            (output / "best_checkpoint.json").write_text(
                json.dumps(
                    {
                        "step": step,
                        "validation_cost": value,
                        "checkpoint": str(output / f"checkpoint-{step}"),
                    }
                )
                + "\n"
            )

    validate(0)
    loader = task.train_loader(int(cfg.data.get("seed", training.seed)))
    step, epoch, started = 0, 0, time.time()
    running = []
    while step < int(training.max_steps):
        loader.sampler.set_epoch(epoch)
        for batch in loader:
            prepared = policy.prepare(batch.contexts, horizon)
            with autocast:
                actions = policy.rollout(prepared, group, generator)  # (series, K, H)
            score = task.score(batch, policy.execute(actions))
            adv = advantages(
                score.cost,
                score.step_cost,
                task.advantage,
                minimum_spread=float(darl.get("minimum_spread", 1e-6)),
                normalization=str(darl.get("advantage_normalization", "none")),
            )
            adv = adv.repeat_interleave(task.series_per_prompt, dim=0).to(device)  # per series
            optimizer.zero_grad(set_to_none=True)
            total = actions.numel()
            per_chunk = int(darl.get("micro_batch_prompts", 1)) * task.series_per_prompt
            for start in range(0, actions.shape[0], per_chunk):
                stop = min(start + per_chunk, actions.shape[0])
                with autocast:
                    log_probs = policy.log_prob(
                        policy.select(prepared, start, stop), actions[start:stop]
                    )
                reinforce_loss(log_probs, adv[start:stop], total).backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, float(opt.max_grad_norm))
            optimizer.step()
            scheduler.step()
            step += 1
            running.append(float(score.cost.mean()))
            if step % int(training.log_interval) == 0:
                print(
                    f"step {step} | rollout cost {np.mean(running):.5f} | grad norm {float(grad_norm):.4f} "
                    f"| lr {scheduler.get_last_lr()[0]:.2e} | {time.time() - started:.0f}s",
                    flush=True,
                )
                running = []
            if step % int(training.eval_interval) == 0 or step == int(training.max_steps):
                validate(step)
            if step >= int(training.max_steps):
                break
        epoch += 1
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--override", nargs="*", default=[], help="key.sub=value overrides")
    args = parser.parse_args(argv)
    best = train(load_config(args.config, args.override), args.output)
    print(f"best checkpoint: step {best['step']} (validation q50 cost {best['value']:.6f})")


if __name__ == "__main__":
    main()
