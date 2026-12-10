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

"""REINFORCE with group-relative advantages for DARL.

For one input, ``K`` paths are drawn from the sampler and each is charged its
realized decision cost ``l_k``. With reward ``r_k = -l_k``, ``darl.advantage_normalization``
selects the advantage:

* ``none`` (default): the leave-one-out baseline ``b_k = mean_{j != k} r_j``,

      A_k = r_k - b_k = K / (K - 1) * (r_k - mean_j r_j),

  an unbiased score-function estimator;
* ``std``: GRPO's group standardization,

      A_k = (r_k - mean_j r_j) / std_j r_j   (population standard deviation),

  which rescales every group to unit spread (biased; the estimator of the
  qgestd checkpoints).

The loss is
``-mean(A_k * log pi(y_k))`` over paths, series and time steps. One gradient step
is taken per rollout, so the importance ratio of a clipped surrogate would be
exactly one and is omitted; there is no KL penalty.

``outcome`` gives every time step of a path the same advantage. ``return_to_go``
is used when the cost is a sum over time steps (call-center staffing): the
advantage of step ``t`` uses only the cost from ``t`` onward, which a sample at
``t`` can influence through the autoregressive rollout; it is centered (and, with
``std``, scaled) per time step. With ``none`` both are unbiased.
"""

from __future__ import annotations

import torch

ESTIMATORS = ("outcome", "return_to_go")
NORMALIZATIONS = ("none", "std")


def leave_one_out(
    rewards: torch.Tensor, *, minimum_spread: float = 1e-6, normalization: str = "none"
) -> torch.Tensor:
    """Group-relative advantages over the group axis (dim 1) of ``(batch, group[, horizon])``.

    ``normalization="none"`` gives leave-one-out advantages, ``"std"`` divides the
    centered rewards by the group's population standard deviation instead. Groups
    whose rewards agree within ``minimum_spread`` carry no preference and get zero
    advantage.
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError(
            f"advantage normalization must be one of {NORMALIZATIONS}, got {normalization!r}"
        )
    if rewards.ndim not in (2, 3) or rewards.shape[1] < 2:
        raise ValueError(
            f"rewards must be (batch, group>=2[, horizon]), got {tuple(rewards.shape)}"
        )
    if not torch.isfinite(rewards).all():
        raise ValueError("rewards contain non-finite values")
    rewards = rewards.detach()
    group = rewards.shape[1]
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    spread = rewards.std(dim=1, correction=0, keepdim=True)
    scaled = (
        centered * (group / (group - 1))
        if normalization == "none"
        else centered / spread.clamp_min(minimum_spread)
    )
    return torch.where(spread > minimum_spread, scaled, torch.zeros_like(centered))


def advantages(
    costs: torch.Tensor,
    step_costs: torch.Tensor | None,
    estimator: str,
    *,
    minimum_spread: float = 1e-6,
    normalization: str = "none",
) -> torch.Tensor:
    """Advantages from path costs ``(batch, group)`` or per-step costs ``(batch, group, horizon)``."""
    if estimator == "outcome":
        return leave_one_out(-costs, minimum_spread=minimum_spread, normalization=normalization)
    if estimator == "return_to_go":
        if step_costs is None:
            raise ValueError("return_to_go needs per-step costs")
        returns = (-step_costs).flip(-1).cumsum(-1).flip(-1)
        return leave_one_out(returns, minimum_spread=minimum_spread, normalization=normalization)
    raise ValueError(f"advantage estimator must be one of {ESTIMATORS}, got {estimator!r}")


def reinforce_loss(
    log_probs: torch.Tensor, advantages: torch.Tensor, total_actions: int
) -> torch.Tensor:
    """``-sum(A * log pi) / total_actions`` for a chunk of ``(series, group, horizon)`` log-densities.

    ``advantages`` is ``(series, group)`` or ``(series, group, horizon)``. Summing
    chunk losses divided by the number of actions in the whole rollout gives the
    mean over the rollout, so micro-batching does not change the gradient.
    """
    if advantages.ndim == 2:
        advantages = advantages.unsqueeze(-1)
    return -(advantages.detach() * log_probs).sum() / total_actions
