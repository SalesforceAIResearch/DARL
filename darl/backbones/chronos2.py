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

"""DARL policy around Chronos-2 (``chronos-forecasting`` package).

Chronos-2 predicts the whole horizon in one forward pass (up to its native
direct horizon), so a DARL rollout draws every step from the kernel around the
q50 head at once and the replay re-evaluates the same forward with gradients.
Series can be grouped (``series_per_group``) so that, e.g., a VM's CPU and
memory histories attend to each other through Chronos-2's group attention.

``bounds`` optionally clips forecasts before they reach the decision layer
(call center: ``[0, 2 x training maximum]``). The kernel density is always
evaluated at the unclipped draw.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch

from ..kernel import make_sampler


def load_chronos2(source: str | Path, device: torch.device | str = "cpu"):
    """Load the Chronos-2 module from a local directory or a Hugging Face repo id (e.g. ``amazon/chronos-2``)."""
    from chronos import Chronos2Pipeline

    path = Path(source).expanduser()
    if path.is_file():
        path = path.parent
    target = str(path) if path.exists() else str(source)
    return Chronos2Pipeline.from_pretrained(
        target, device_map=str(device), torch_dtype=torch.float32
    ).model.eval()


def save_chronos2(model, directory: str | Path) -> None:
    model.save_pretrained(str(directory), safe_serialization=True)


class Chronos2Policy:
    def __init__(
        self,
        model,
        *,
        context_length: int = 4000,
        series_per_group: int = 1,
        bounds: tuple[float, float] | None = None,
        sampler: str = "qge",
        kernel: dict | None = None,
        trainable: bool = False,
    ) -> None:
        self.model = model.eval()
        self.device = next(model.parameters()).device
        config = model.config.chronos_config
        self.quantile_levels = tuple(float(q) for q in config["quantiles"])
        self.median_index = self.quantile_levels.index(0.5)
        self.output_patch_size = int(config["output_patch_size"])
        self.max_horizon = self.output_patch_size * int(config["max_output_patches"])
        self.context_length = int(context_length)
        if not 0 < self.context_length <= int(config["context_length"]):
            raise ValueError("context_length is outside Chronos-2's supported range")
        self.series_per_group = int(series_per_group)
        self.bounds = None if bounds is None else (float(bounds[0]), float(bounds[1]))
        self.kernel = make_sampler(self.quantile_levels, sampler, kernel)
        self.trainable = trainable
        # The frozen pretrained copy supplies the QGE kernel widths; the PL sampler does not use one.
        self.reference = (
            copy.deepcopy(model).requires_grad_(False).eval()
            if trainable and self.kernel.uses_reference
            else None
        )
        if not trainable:
            model.requires_grad_(False)

    # ------------------------------------------------------------------ inputs
    def prepare(self, contexts, horizon: int) -> dict:
        if not 0 < horizon <= self.max_horizon:
            raise ValueError(f"Chronos-2 direct horizon is 1..{self.max_horizon}, got {horizon}")
        contexts = torch.as_tensor(contexts, device=self.device, dtype=torch.float32)
        if contexts.ndim != 2 or contexts.shape[0] % self.series_per_group:
            raise ValueError("contexts must be (series, time) with complete groups")
        contexts = contexts[:, -self.context_length :]
        if torch.isinf(contexts).any() or not torch.isfinite(contexts).any(dim=-1).all():
            raise ValueError("Each context needs finite observations and no infinities")
        group_ids = torch.arange(contexts.shape[0], device=self.device) // self.series_per_group
        return dict(context=contexts, group_ids=group_ids, horizon=int(horizon))

    def _quantiles(self, module, prepared: dict) -> torch.Tensor:
        """``(series, horizon, quantile)``; Chronos-2 undoes its own context normalization."""
        horizon = prepared["horizon"]
        output = module(
            context=prepared["context"],
            group_ids=prepared["group_ids"],
            num_output_patches=math.ceil(horizon / self.output_patch_size),
        )
        return output.quantile_preds[..., :horizon].float().transpose(1, 2)

    def execute(self, values: torch.Tensor) -> torch.Tensor:
        """Values passed to the decision layer (clipped when bounds are set)."""
        return values if self.bounds is None else values.clamp(*self.bounds)

    # ------------------------------------------------------------------ deterministic forecast
    @torch.no_grad()
    def forecast(self, contexts, horizon: int) -> np.ndarray:
        quantiles = self.execute(self._quantiles(self.model, self.prepare(contexts, horizon)))
        return quantiles.transpose(1, 2).cpu().numpy()

    # ------------------------------------------------------------------ DARL rollout and replay
    @torch.no_grad()
    def rollout(
        self, prepared: dict, group: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        if not self.trainable:
            raise RuntimeError("Rollouts need a trainable policy (trainable=True)")
        quantiles = self._quantiles(self.model, prepared)[:, None].expand(-1, group, -1, -1)
        frozen = self._frozen(prepared, group)
        values, _ = self.kernel.sample(self.kernel.parameters(quantiles, frozen), generator)
        return values

    def log_prob(self, prepared: dict, actions: torch.Tensor) -> torch.Tensor:
        group = actions.shape[1]
        quantiles = self._quantiles(self.model, prepared)[:, None].expand(-1, group, -1, -1)
        frozen = self._frozen(prepared, group)
        return self.kernel.log_prob(
            self.kernel.parameters(quantiles, frozen), actions.to(self.device)
        )

    @torch.no_grad()
    def _frozen(self, prepared: dict, group: int) -> torch.Tensor | None:
        """Reference quantiles for the QGE widths (``None`` for samplers without a reference)."""
        if self.reference is None:
            return None
        return self._quantiles(self.reference, prepared)[:, None].expand(-1, group, -1, -1)

    @staticmethod
    def select(prepared: dict, start: int, stop: int) -> dict:
        return dict(
            context=prepared["context"][start:stop],
            group_ids=prepared["group_ids"][start:stop] - prepared["group_ids"][start],
            horizon=prepared["horizon"],
        )
