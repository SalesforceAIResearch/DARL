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

"""DARL policy around the Moirai 2.0 decoder.

Moirai 2.0 predicts ``num_predict_token`` (4) patches of 16 steps from each
token, so a horizon longer than 64 steps is generated block by block:

* the deterministic forecast feeds its own q50 back as context (median
  feedback), so the decision path depends on the q50 head only;
* a DARL rollout samples each block from the sampler (QGE kernel or PL) and feeds the
  *sample* back, giving ``K`` autoregressive paths per series;
* the replay teacher-forces a stored path in one causal forward pass and reads
  each block's quantiles at the anchor token that generated it, which gives
  the same densities as the rollout, now with gradients.

Normalization statistics come from the observed context only, so generated
values never change them and rollout and replay describe the same policy.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from uni2ts.model.moirai2 import Moirai2Module

from ..kernel import make_sampler

# Constructor arguments of uni2ts' Moirai2Module, as stored in the released config.json.
ARCHITECTURE_KEYS = (
    "d_model",
    "d_ff",
    "num_layers",
    "patch_size",
    "max_seq_len",
    "num_predict_token",
    "quantile_levels",
    "attn_dropout_p",
    "dropout_p",
    "scaling",
)


@dataclass
class Prepared:
    """Model inputs for one batch of series, shared by rollout and replay."""

    tensors: dict[str, torch.Tensor]
    context_tokens: int
    horizon: int

    @property
    def num_series(self) -> int:
        return self.tensors["target"].shape[0]

    def select(self, start: int, stop: int) -> Prepared:
        return Prepared(
            {k: v[start:stop] for k, v in self.tensors.items()}, self.context_tokens, self.horizon
        )


def _causal_mean_impute(values: np.ndarray) -> np.ndarray:
    """Fill each missing value with the mean of everything before it (leading gap: first observation)."""
    result = values.astype(np.float32, copy=True)
    missing = ~np.isfinite(result)
    if not missing.any():
        return result
    observed = np.flatnonzero(~missing)
    if observed.size == 0:
        result.fill(0.0)
        return result
    first = int(observed[0])
    result[:first] = result[first]
    running_sum, running_count = float(result[: first + 1].sum()), first + 1
    for i in range(first + 1, result.size):
        if missing[i]:
            result[i] = running_sum / running_count
        running_sum += float(result[i])
        running_count += 1
    return result


def load_moirai2(source: str | Path, device: torch.device | str = "cpu") -> Moirai2Module:
    """Load a pretrained or fine-tuned Moirai 2.0 decoder (uni2ts ``Moirai2Module``).

    ``source`` is a directory with ``config.json`` and ``model.safetensors`` (or
    ``model.pt``), a weight file inside such a directory, or a Hugging Face repo id
    such as ``Salesforce/moirai-2.0-R-small``.
    """
    path = Path(source).expanduser()
    if path.is_file():
        directory, weights = path.parent, path
    elif path.is_dir():
        directory = path
        weights = next(
            (path / n for n in ("model.safetensors", "model.pt") if (path / n).is_file()), None
        )
        if weights is None:
            raise FileNotFoundError(f"No model.safetensors or model.pt in {path}")
    else:
        from huggingface_hub import hf_hub_download

        directory = Path(hf_hub_download(str(source), "config.json")).parent
        weights = Path(hf_hub_download(str(source), "model.safetensors"))
    config = json.loads((directory / "config.json").read_text())
    kwargs = {k: config[k] for k in ARCHITECTURE_KEYS if k in config}
    kwargs["quantile_levels"] = tuple(float(q) for q in kwargs["quantile_levels"])
    model = Moirai2Module(**kwargs)
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(weights), device="cpu")
    else:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = state.get("model", state)
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=torch.float32).eval()


def save_moirai2(model: Moirai2Module, directory: str | Path) -> None:
    """Write ``config.json`` and ``model.safetensors`` in the layout of the released checkpoint."""
    model.save_pretrained(str(directory))


class Moirai2Policy:
    """Deterministic forecasts, kernel rollouts and differentiable replay for Moirai 2.0."""

    def __init__(
        self,
        model: Moirai2Module,
        *,
        context_length: int = 4000,
        missing_value_strategy: str = "zero",
        left_padding_strategy: str = "zero_unobserved",
        time_id_strategy: str = "sequential",
        sampler: str = "qge",
        kernel: dict | None = None,
        trainable: bool = False,
    ) -> None:
        for name, value, choices in (
            ("missing_value_strategy", missing_value_strategy, ("zero", "causal_mean")),
            ("left_padding_strategy", left_padding_strategy, ("zero_unobserved", "first_value")),
            ("time_id_strategy", time_id_strategy, ("sequential", "observed")),
        ):
            if value not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {value!r}")
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.patch_size = model.patch_size
        self.quantile_levels = tuple(float(q) for q in model.quantile_levels)
        self.median_index = self.quantile_levels.index(0.5)
        self.context_length = int(context_length)
        self.missing_value_strategy = missing_value_strategy
        self.left_padding_strategy = left_padding_strategy
        self.time_id_strategy = time_id_strategy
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
    def _effective_context_length(self, horizon: int) -> int:
        future_tokens = math.ceil(horizon / self.patch_size)
        available = self.model.max_seq_len - future_tokens
        if available < 1:
            raise ValueError(f"Horizon {horizon} leaves no context token")
        return (
            min(max(1, math.ceil(self.context_length / self.patch_size)), available)
            * self.patch_size
        )

    def prepare(self, contexts: torch.Tensor | np.ndarray, horizon: int) -> Prepared:
        """Model inputs for ``(series, time)`` histories (NaN = missing)."""
        histories = np.asarray(torch.as_tensor(contexts).detach().cpu().float().numpy())
        if histories.ndim != 2:
            raise ValueError(f"contexts must be (series, time), got {histories.shape}")
        patch = self.patch_size
        context_length = self._effective_context_length(horizon)
        context_tokens = context_length // patch
        future_tokens = math.ceil(horizon / patch)
        padded_future = future_tokens * patch
        targets, observed_rows, padding_rows = [], [], []
        for history in histories:
            values = history[-context_length:]
            observed = np.isfinite(values)
            filled = (
                _causal_mean_impute(values)
                if self.missing_value_strategy == "causal_mean"
                else values
            )
            if self.missing_value_strategy == "zero":
                filled = np.where(observed, filled, 0.0)
            filled = filled.astype(np.float32)
            pad = context_length - len(filled)
            if self.left_padding_strategy == "first_value":
                target_pad, observed_pad = (
                    np.full(pad, filled[0], np.float32),
                    np.full(pad, observed[0], bool),
                )
            else:
                target_pad, observed_pad = np.zeros(pad, np.float32), np.zeros(pad, bool)
            targets.append(
                np.concatenate([target_pad, filled, np.zeros(padded_future, np.float32)])
            )
            observed_rows.append(
                np.concatenate([observed_pad, observed, np.ones(padded_future, bool)])
            )
            padding_rows.append(np.concatenate([np.ones(pad, bool), np.zeros(len(filled), bool)]))
        n, tokens = len(histories), context_tokens + future_tokens
        target = np.stack(targets).reshape(n, tokens, patch)
        observed = np.stack(observed_rows).reshape(n, tokens, patch)
        padding = np.stack(padding_rows).reshape(n, context_tokens, patch)
        sample_id = np.concatenate(
            [(~padding.all(-1)).astype(np.int64), np.ones((n, future_tokens), np.int64)], -1
        )
        if self.time_id_strategy == "observed":
            past = (
                np.maximum.accumulate(observed[:, :context_tokens].any(-1), axis=-1).cumsum(-1) - 1
            )
            past = np.maximum(past, 0).astype(np.int64)
            future = np.arange(1, future_tokens + 1, dtype=np.int64)[None] + past.max(
                -1, keepdims=True
            )
            time_id = np.concatenate([past, future], -1)
        else:
            time_id = np.broadcast_to(np.arange(tokens, dtype=np.int64), (n, tokens)).copy()
        in_context = np.concatenate(
            [np.ones((n, context_tokens), bool), np.zeros((n, future_tokens), bool)], -1
        )
        device = self.device
        tensors = {
            "target": torch.from_numpy(target).to(device),
            "observed_mask": torch.from_numpy(observed).to(device),
            "sample_id": torch.from_numpy(sample_id).to(device),
            "time_id": torch.from_numpy(time_id).to(device),
            "variate_id": torch.zeros((n, tokens), dtype=torch.long, device=device),
            # uni2ts scales by the observed values outside the prediction mask, i.e. the observed context.
            "prediction_mask": torch.from_numpy(~in_context).to(device),
        }
        return Prepared(tensors, context_tokens, int(horizon))

    def _predict(self, module, tensors) -> torch.Tensor:
        """``(series, tokens, heads, quantiles, patch)``."""
        out = module(**tensors, training_mode=False)
        return out.unflatten(-1, (module.num_predict_token, module.num_quantiles, self.patch_size))

    # ------------------------------------------------------------------ deterministic forecast
    @torch.no_grad()
    def forecast(self, contexts, horizon: int) -> np.ndarray:
        """Quantile forecast ``(series, quantile, horizon)``; later blocks condition on the q50 prefix."""
        prepared = self.prepare(contexts, horizon)
        tensors, ctx = dict(prepared.tensors), prepared.context_tokens
        future_tokens = math.ceil(horizon / self.patch_size)
        heads = self.model.num_predict_token
        first_count = min(heads, future_tokens)
        first = self._predict(self.model, tensors)[:, ctx - 1, :first_count]
        patches = torch.empty(
            (first.shape[0], future_tokens, *first.shape[2:]), device=self.device, dtype=first.dtype
        )
        patches[:, :first_count] = first
        if future_tokens > first_count:
            tensors["target"] = tensors["target"].clone()
            tensors["target"][:, ctx : ctx + first_count] = first[:, :, self.median_index]
            assigned = first_count
            while assigned < future_tokens:
                count = min(heads, future_tokens - assigned)
                block = self._predict(self.model, tensors)[:, ctx + assigned - 1, :count].float()
                patches[:, assigned : assigned + count] = block
                tensors["target"][:, ctx + assigned : ctx + assigned + count] = block[
                    :, :, self.median_index
                ].to(tensors["target"].dtype)
                assigned += count
        values = patches.permute(0, 2, 1, 3).flatten(2)[:, :, :horizon]
        return values.float().cpu().numpy()

    # ------------------------------------------------------------------ DARL rollout and replay
    @staticmethod
    def execute(values: torch.Tensor) -> torch.Tensor:
        """Values passed to the decision layer (Moirai 2.0 forecasts are used as is)."""
        return values

    @staticmethod
    def select(prepared: Prepared, start: int, stop: int) -> Prepared:
        return prepared.select(start, stop)

    @staticmethod
    def _expand(tensor: torch.Tensor, group: int) -> torch.Tensor:
        return (
            tensor.unsqueeze(1)
            .expand(tensor.shape[0], group, *tensor.shape[1:])
            .reshape(tensor.shape[0] * group, *tensor.shape[1:])
            .clone()
        )

    @torch.no_grad()
    def rollout(
        self, prepared: Prepared, group: int, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """``group`` kernel paths per series, ``(series, group, horizon)``, each block fed back as context."""
        if not self.trainable:
            raise RuntimeError("Rollouts need a trainable policy (trainable=True)")
        ctx, horizon = prepared.context_tokens, prepared.horizon
        future_tokens = math.ceil(horizon / self.patch_size)
        heads = self.model.num_predict_token
        particles = {k: self._expand(v, group) for k, v in prepared.tensors.items()}
        drawn, assigned = [], 0
        while assigned < future_tokens:
            count = min(heads, future_tokens - assigned)
            anchor = ctx + assigned - 1
            quantiles = self._predict(self.model, particles)[:, anchor, :count].permute(0, 1, 3, 2)
            frozen = (
                None
                if self.reference is None
                else self._predict(self.reference, particles)[:, anchor, :count].permute(0, 1, 3, 2)
            )
            values, _ = self.kernel.sample(self.kernel.parameters(quantiles, frozen), generator)
            values = values.to(particles["target"].dtype)
            particles["target"][:, ctx + assigned : ctx + assigned + count] = values
            drawn.append(values.float())
            assigned += count
        paths = torch.cat(drawn, dim=1).flatten(1)[:, :horizon]
        return paths.reshape(prepared.num_series, group, horizon)

    def log_prob(self, prepared: Prepared, actions: torch.Tensor) -> torch.Tensor:
        """Differentiable log-density of stored paths ``(series, group, horizon)`` under the current weights."""
        series, group, horizon = actions.shape
        ctx = prepared.context_tokens
        future_tokens = math.ceil(horizon / self.patch_size)
        heads = self.model.num_predict_token
        particles = {k: self._expand(v, group) for k, v in prepared.tensors.items()}
        padded = torch.zeros((series * group, future_tokens * self.patch_size), device=self.device)
        padded[:, :horizon] = actions.to(self.device, torch.float32).reshape(
            series * group, horizon
        )
        patches = padded.reshape(series * group, future_tokens, self.patch_size)
        particles["target"][:, ctx : ctx + future_tokens] = patches.to(particles["target"].dtype)
        anchors = ctx + torch.arange(0, future_tokens, heads, device=self.device) - 1

        def at_anchors(predictions: torch.Tensor) -> torch.Tensor:
            return predictions[:, anchors].flatten(1, 2)[:, :future_tokens].permute(0, 1, 3, 2)

        quantiles = at_anchors(self._predict(self.model, particles))
        frozen = None
        if self.reference is not None:
            with torch.no_grad():
                frozen = at_anchors(self._predict(self.reference, particles))
        log_probs = self.kernel.log_prob(self.kernel.parameters(quantiles, frozen), patches)
        return log_probs.flatten(1)[:, :horizon].reshape(series, group, horizon)
