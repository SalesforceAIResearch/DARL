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

"""Backbones: a uniform DARL policy interface over Moirai 2.0 and Chronos-2.

Every policy exposes ``quantile_levels``, ``forecast(contexts, horizon)``
(deterministic quantiles, ``(series, quantile, horizon)``), ``prepare``,
``rollout``, ``log_prob``, ``execute`` and ``select``; a trainable policy also
holds the frozen pretrained ``reference`` that sets the kernel widths.
"""

from __future__ import annotations

from pathlib import Path

import torch


def build_policy(
    cfg,
    checkpoint: str | Path | None = None,
    *,
    trainable: bool = False,
    device: str = "cuda",
    bounds: tuple[float, float] | None = None,
):
    """Policy for ``cfg.model`` loaded from ``checkpoint`` (default: ``cfg.model.pretrained``).

    ``bounds`` clips Chronos-2 forecasts before the decision layer (call center).
    ``darl.sampler`` picks the sampling distribution (``qge`` with options
    ``darl.kernel``, or ``pl`` with options ``darl.pl``).
    """
    model_cfg = cfg.model
    source = checkpoint or model_cfg.pretrained
    darl = cfg.get("darl")
    sampler = str(darl.get("sampler", "qge")) if darl is not None else "qge"
    options = darl.get("pl" if sampler == "pl" else "kernel") if darl is not None else None
    kernel = dict(options) if options is not None else None
    device = device if torch.cuda.is_available() else "cpu"
    if model_cfg.family == "moirai2":
        from .moirai2 import Moirai2Policy, load_moirai2

        return Moirai2Policy(
            load_moirai2(source, device),
            context_length=int(model_cfg.context_length),
            missing_value_strategy=str(model_cfg.get("missing_value_strategy", "zero")),
            left_padding_strategy=str(model_cfg.get("left_padding_strategy", "zero_unobserved")),
            time_id_strategy=str(model_cfg.get("time_id_strategy", "sequential")),
            sampler=sampler,
            kernel=kernel,
            trainable=trainable,
        )
    if model_cfg.family == "chronos2":
        from .chronos2 import Chronos2Policy, load_chronos2

        return Chronos2Policy(
            load_chronos2(source, device),
            context_length=int(model_cfg.context_length),
            series_per_group=int(model_cfg.get("series_per_group", 1)),
            bounds=bounds,
            sampler=sampler,
            kernel=kernel,
            trainable=trainable,
        )
    raise ValueError(f"Unknown model family {model_cfg.family!r}")


def save_policy(policy, directory: str | Path) -> None:
    from .chronos2 import Chronos2Policy, save_chronos2

    if isinstance(policy, Chronos2Policy):
        save_chronos2(policy.model, directory)
    else:
        from .moirai2 import save_moirai2

        save_moirai2(policy.model, directory)
