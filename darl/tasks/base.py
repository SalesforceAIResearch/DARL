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

"""Task interface: data windows plus a fixed decision layer and its realized cost.

A task turns batches of windows into model contexts and scores *paths* (any
forecast trajectories the decision layer consumes: kernel samples during
training, quantile or shifted paths during evaluation). The same ``score`` is
used for the training reward, validation and the final evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch


@dataclass
class Batch:
    contexts: torch.Tensor  # (series, time); NaN marks missing history
    units: list[str]  # one per prompt (queue, VM or customer)
    windows: list[str]  # one per prompt
    data: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.units)


@dataclass
class Score:
    cost: torch.Tensor  # (prompt, path) realized, normalized decision cost
    step_cost: torch.Tensor | None = (
        None  # (prompt, path, horizon) when the cost is a sum over steps
    )
    diagnostics: dict[str, torch.Tensor] = field(default_factory=dict)  # (prompt, path)


class Task:
    name: str
    unit: str
    series_per_prompt: int = 1
    horizon: int
    advantage: str = "outcome"  # see darl.objective

    def train_loader(self, seed: int):
        raise NotImplementedError

    def eval_loader(self, split: str, *, subset: bool = False):
        """Ordered windows of ``split`` ('validation' or 'test'); ``subset`` is the fixed validation subset used during training."""
        raise NotImplementedError

    def score(self, batch: Batch, paths: torch.Tensor) -> Score:
        """Charge paths ``(series, path, horizon)`` on the realized future of ``batch``."""
        raise NotImplementedError

    def forecast_bounds(self) -> tuple[float, float] | None:
        return None

    @staticmethod
    def summarize(frame: pd.DataFrame) -> dict[str, float]:
        """Operational diagnostics of one model, split and path from the per-window frame."""
        return {}


def unit_macro(frame: pd.DataFrame, column: str, unit: str = "unit") -> float:
    """Average windows within each unit, then units equally."""
    return float(frame.groupby(unit)[column].mean().mean())


def evenly_spaced(total: int, maximum: int | None) -> np.ndarray:
    if maximum is None or maximum >= total:
        return np.arange(total, dtype=np.int64)
    return np.linspace(0, total - 1, maximum, dtype=np.int64)
