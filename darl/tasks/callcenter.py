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

"""Call-center staffing (USBank, six pooled queues, day-ahead 15-minute intervals).

Decision layer: each 15-minute interval is staffed with the fewest agents whose
Erlang-C service level (answer within 20 s) reaches the target 0.8, given the
forecast call count and the queue's planning handle time (AHT), with 30 %
shrinkage and at most 85 % occupancy. The realized cost of interval ``t`` is

    under_t + 1[SL_t >= 0.8] over_t + 1[SL_t < 0.8] (pi_b + pi_s ((0.8 - SL_t) / 0.8)^2)

with ``under``/``over`` the agent-hours below/above the hindsight staffing
(realized calls and AHT), ``SL_t`` the service level the forecast staffing
achieves on the realized calls, and ``pi_b = pi_s = 2``. Closed slots and
missing targets are not scored. A window's cost is divided by its queue's cost
scale (mean hindsight staffing in agent-hours per open training interval).

Data preparation starts from two user-built wide 15-minute CSV files (one column
per queue): ``usbank_6cat_calls_15min_wide.csv`` and
``usbank_6cat_aht_15min_wide.csv`` (AHT in seconds), both with an ``interval``
timestamp column. See the README, "Data", for the format.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from math import ceil, exp, floor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .base import Batch, Score, Task, unit_macro

SLOTS_PER_DAY = 96
CALLS_FILE = "usbank_6cat_calls_15min_wide.csv"
AHT_FILE = "usbank_6cat_aht_15min_wide.csv"
SPLITS = {
    "train": ("2001-03-26", "2003-06-15"),
    "validation": ("2003-06-16", "2003-07-27"),
    "test": ("2003-07-28", "2003-10-26"),
}


# ============================================================================ Erlang C
class ErlangC:
    """Erlang-C queue for one interval (calls, AHT and ASA in minutes)."""

    def __init__(self, calls: float, aht: float, asa: float, interval: int, shrinkage: float = 0.0):
        self.aht, self.asa, self.shrinkage = aht, asa, shrinkage
        self.intensity = calls / interval * aht

    def _productive(self, positions: int, scale: bool) -> int:
        return floor((1 - self.shrinkage) * positions) if scale else positions

    def waiting_probability(self, positions: int, scale: bool = False) -> float:
        n = self._productive(positions, scale)
        if n <= self.intensity:
            return 1.0
        inverse_b = 1.0
        for k in range(1, n + 1):
            inverse_b = 1 + inverse_b * k / self.intensity
        b = 1 / inverse_b
        return n * b / (n - self.intensity * (1 - b) + 1e-20)

    def service_level(self, positions: int, scale: bool = False) -> float:
        n = self._productive(positions, scale)
        if n <= self.intensity:
            return 0.0
        wait = self.waiting_probability(n)
        return min(1.0, max(0.0, 1 - wait * exp(-(n - self.intensity) * (self.asa / self.aht))))

    def required_positions(self, service_level: float, max_occupancy: float) -> int:
        positions = round(self.intensity + 1)
        while self.service_level(positions) < service_level:
            positions += 1
        raw = ceil(positions)
        if self.intensity / raw > max_occupancy:
            raw = ceil(self.intensity / max_occupancy)
        return ceil(raw / (1 - self.shrinkage))


@dataclass(frozen=True)
class StaffingRule:
    interval_minutes: int = 15
    target_service_level: float = 0.8
    asa_seconds: float = 20.0
    shrinkage: float = 0.3
    max_occupancy: float = 0.85

    def _queue(self, calls: int, aht: float) -> ErlangC:
        return ErlangC(
            max(int(calls), 1), aht, self.asa_seconds / 60, self.interval_minutes, self.shrinkage
        )

    def agents(self, calls: int, aht: float) -> int:
        """Fewest scheduled agents meeting the target (calls truncated, at least one)."""
        return self._queue(calls, aht).required_positions(
            self.target_service_level, self.max_occupancy
        )

    def service_level(self, calls: int, aht: float, agents: int) -> float:
        return self._queue(calls, aht).service_level(agents, scale=True)


@dataclass(frozen=True)
class CostWeights:
    understaff: float = 1.0
    overstaff: float = 1.0
    breach_penalty: float = 2.0
    shortfall: float = 2.0


class StaffingCost:
    """Vectorized decision layer and realized cost with per-key caches."""

    def __init__(self, rule: StaffingRule, weights: CostWeights, default_aht: float = 3.66):
        self.rule, self.weights, self.default_aht = rule, weights, float(default_aht)
        self._agents: dict[tuple[int, float], int] = {}
        self._service: dict[tuple[int, float, int], float] = {}

    def _agents_for(self, calls: int, aht: float) -> int:
        key = (max(int(calls), 1), float(aht))
        if key not in self._agents:
            self._agents[key] = self.rule.agents(*key)
        return self._agents[key]

    def _service_for(self, calls: int, aht: float, agents: int) -> float:
        key = (max(int(calls), 1), float(aht), int(agents))
        if key not in self._service:
            self._service[key] = self.rule.service_level(*key)
        return self._service[key]

    @staticmethod
    def _calls(values: torch.Tensor) -> torch.Tensor:
        if not torch.isfinite(values).all():
            raise ValueError("Call values must be finite")
        return torch.trunc(values.detach().float()).to("cpu", torch.int64).clamp_min(1)

    def _map(self, function, *columns: torch.Tensor) -> torch.Tensor:
        """Apply a scalar function to unique rows of stacked keys."""
        keys = torch.stack([c.reshape(-1).to(torch.float64) for c in columns], -1)
        unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
        values = torch.tensor([function(*row) for row in unique.tolist()], dtype=torch.float32)
        return values[inverse].reshape(columns[0].shape)

    def __call__(self, paths, actual, actual_aht, planning_aht, score_mask, cost_scale) -> Score:
        """paths ``(B, P, H)`` forecast calls; actual/AHT/mask ``(B, H)``; planning AHT and scale ``(B,)``."""
        device = paths.device
        actual = torch.where(score_mask, actual, torch.zeros_like(actual))
        actual_aht = torch.where(
            score_mask, actual_aht, torch.full_like(actual_aht, self.default_aht)
        )
        calls = self._calls(actual)
        aht = actual_aht.detach().to("cpu", torch.float64)
        hindsight = self._map(lambda c, a: self._agents_for(c, a), calls, aht)  # (B, H)
        forecast_calls = self._calls(paths)  # (B, P, H)
        plan_aht = planning_aht.to("cpu", torch.float64).view(-1, 1, 1).expand(forecast_calls.shape)
        staffed = self._map(
            lambda c, a: self._agents_for(c, a), forecast_calls, plan_aht
        )  # (B, P, H)
        service = self._map(
            lambda c, a, n: self._service_for(c, a, n),
            calls.unsqueeze(1).expand(staffed.shape),
            aht.unsqueeze(1).expand(staffed.shape),
            staffed,
        )  # (B, P, H)
        hindsight, staffed, service = (t.to(device) for t in (hindsight, staffed, service))
        scored = score_mask.to(device, torch.float32).unsqueeze(1)
        hours = self.rule.interval_minutes / 60.0
        difference = staffed - hindsight.unsqueeze(1)
        over = difference.clamp_min(0) * hours * scored
        under = (-difference).clamp_min(0) * hours * scored
        meets = (service >= self.rule.target_service_level).float() * scored
        breach = (service < self.rule.target_service_level).float() * scored
        shortfall = (self.rule.target_service_level - service).clamp_min(
            0
        ) / self.rule.target_service_level
        w = self.weights
        step = (
            w.understaff * under
            + w.overstaff * meets * over
            + w.breach_penalty * breach
            + w.shortfall * breach * shortfall.square()
        )
        scale = cost_scale.to(device, torch.float32).view(-1, 1)
        count = scored.sum(-1).clamp_min(1.0)
        return Score(
            cost=step.sum(-1) / scale,
            step_cost=step / scale.unsqueeze(-1),
            diagnostics=dict(
                missed=breach.sum(-1) / count,
                service_level=(service * scored).sum(-1) / count,
                under_hours=under.sum(-1),
                over_hours=over.sum(-1),
            ),
        )


# ============================================================================ data preparation
def prepare(
    source: str | Path,
    output: str | Path,
    *,
    context_length: int = 4000,
    horizon: int = 96,
    closed_zero_share: float = 0.9,
    splits: dict = SPLITS,
) -> dict:
    """Write arrays, window files and ``metadata.json`` from the wide exports.

    * Calendar split: a window belongs to the split of its target day; its
      history may reach into earlier splits.
    * Origins: every midnight with ``context_length`` history (missing history is kept as NaN).
    * A slot is closed for a queue if it has zero calls on at least
      ``closed_zero_share`` of training days; closed slots are never scored.
    * AHT: seconds -> minutes; missing, non-positive and zero-call intervals take
      the queue's training median; planning AHT is the queue's training mean of
      the cleaned AHT over intervals with observed calls.
    * Cost scale: mean hindsight staffing (planning AHT) in agent-hours per open
      training interval.
    """
    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} must be new or empty")
    calls_frame = pd.read_csv(source / CALLS_FILE, parse_dates=["interval"]).set_index("interval")
    aht_frame = pd.read_csv(source / AHT_FILE, parse_dates=["interval"]).set_index("interval")
    if list(calls_frame.columns) != list(aht_frame.columns) or not calls_frame.index.equals(
        aht_frame.index
    ):
        raise ValueError("Call and AHT exports must share queues and timestamps")
    index = pd.DatetimeIndex(calls_frame.index)
    if (
        not index.equals(pd.date_range(index[0], index[-1], freq="15min"))
        or index[0] != index[0].normalize()
    ):
        raise ValueError("Exports must be one regular 15-minute grid starting at midnight")
    queues = [str(c) for c in calls_frame.columns]
    calls = calls_frame.to_numpy(np.float64)
    aht_minutes = aht_frame.to_numpy(np.float64) / 60.0

    rows, previous = {}, 0
    for name in ("train", "validation", "test"):
        first, last = (pd.Timestamp(d) for d in splits[name])
        start, stop = (
            int(index.searchsorted(first)),
            int(index.searchsorted(last + pd.Timedelta(days=1))),
        )
        if start >= stop or index[start] != first or start < previous:
            raise ValueError(f"Invalid split {name}")
        rows[name], previous = (start, stop), stop
    train_stop = rows["train"][1]
    in_train = (np.arange(len(calls)) < train_stop)[:, None]

    # AHT cleaning and planning AHT
    valid = np.isfinite(aht_minutes) & (aht_minutes > 0)
    finite = np.isfinite(calls)
    imputed = ~valid | ~finite | (np.nan_to_num(calls) == 0)
    fit = in_train & finite & (np.nan_to_num(calls) > 0) & valid
    cleaned, medians, planning = np.empty_like(aht_minutes), [], []
    for q in range(len(queues)):
        median = float(np.median(aht_minutes[fit[:, q], q]))
        cleaned[:, q] = np.where(imputed[:, q], median, aht_minutes[:, q])
        medians.append(median)
        planning.append(float(cleaned[in_train[:, 0] & finite[:, q], q].mean()))

    # operating hours
    days = train_stop // SLOTS_PER_DAY
    by_day = calls[: days * SLOTS_PER_DAY].reshape(days, SLOTS_PER_DAY, -1)
    zero = np.isfinite(by_day) & (np.nan_to_num(by_day) == 0)
    share = zero.sum(0) / np.maximum(np.isfinite(by_day).sum(0), 1)
    open_slots = (share < closed_zero_share).T  # (queue, 96)

    # cost scale
    rule = StaffingRule()
    slot = np.arange(train_stop) % SLOTS_PER_DAY
    scales = []
    for q in range(len(queues)):
        values = calls[:train_stop, q]
        eligible = np.isfinite(values) & open_slots[q, slot]
        unique, counts = np.unique(
            np.maximum(values[eligible].astype(np.int64), 1), return_counts=True
        )
        positions = np.array([rule.agents(int(c), planning[q]) for c in unique], np.float64)
        scales.append(
            float((positions * counts).sum() / counts.sum()) * rule.interval_minutes / 60.0
        )

    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "calls.npy", calls.astype(np.float32))
    np.save(output / "aht_minutes.npy", cleaned.astype(np.float32))
    np.save(output / "open_slots.npy", open_slots)
    counts = {}
    for name, (start, stop) in rows.items():
        first = max(start, context_length)
        first += (-first) % SLOTS_PER_DAY
        windows = []
        for origin in range(first, stop - horizon + 1, SLOTS_PER_DAY):
            target = calls[origin : origin + horizon]
            scorable = np.isfinite(target) & open_slots[:, np.arange(horizon) % SLOTS_PER_DAY].T
            windows += [(int(q), int(origin)) for q in np.flatnonzero(scorable.any(0))]
        windows = np.asarray(windows, np.int64).reshape(-1, 2)
        np.save(output / f"windows_{name}.npy", windows)
        counts[name] = int(len(windows))

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    metadata = dict(
        queues=queues,
        start=index[0].isoformat(),
        context_length=context_length,
        horizon=horizon,
        splits={k: list(v) for k, v in splits.items()},
        window_counts=counts,
        closed_zero_share=closed_zero_share,
        aht_fill_minutes=dict(zip(queues, medians, strict=True)),
        planning_aht_minutes=dict(zip(queues, planning, strict=True)),
        cost_scale=dict(zip(queues, scales, strict=True)),
        training_max_calls=float(np.nanmax(calls[:train_stop])),
        sources={f: digest(source / f) for f in (CALLS_FILE, AHT_FILE)},
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


# ============================================================================ datasets
class CallCenterWindows(Dataset):
    def __init__(self, root: str | Path, split: str, context_length: int, horizon: int):
        root = Path(root)
        self.metadata = json.loads((root / "metadata.json").read_text())
        self.queues = self.metadata["queues"]
        self.context_length, self.horizon = int(context_length), int(horizon)
        self.calls = np.load(root / "calls.npy", mmap_mode="r")
        self.aht = np.load(root / "aht_minutes.npy", mmap_mode="r")
        self.open_slots = np.load(root / "open_slots.npy")
        self.planning_aht = np.array(
            [self.metadata["planning_aht_minutes"][q] for q in self.queues]
        )
        self.cost_scale = np.array([self.metadata["cost_scale"][q] for q in self.queues])
        self.windows = np.load(root / f"windows_{split}.npy")
        self.by_queue = [
            np.flatnonzero(self.windows[:, 0] == q)
            for q in range(len(self.queues))
            if (self.windows[:, 0] == q).any()
        ]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        queue, origin = (int(v) for v in self.windows[i])
        h = self.horizon
        future = np.array(self.calls[origin : origin + h, queue], np.float32)
        slots = (origin + np.arange(h)) % SLOTS_PER_DAY
        return dict(
            context=np.array(self.calls[origin - self.context_length : origin, queue], np.float32),
            future=future,
            aht=np.array(self.aht[origin : origin + h, queue], np.float32),
            mask=np.isfinite(future) & self.open_slots[queue, slots],
            planning_aht=self.planning_aht[queue],
            cost_scale=self.cost_scale[queue],
            unit=self.queues[queue],
            window=f"{self.queues[queue]}/{origin}",
        )


class QueueBalancedSampler(Sampler):
    """Uniform queue, then a uniform window of that queue; deterministic per (seed, epoch)."""

    def __init__(self, dataset: CallCenterWindows, seed: int):
        self.dataset, self.seed, self.epoch = dataset, int(seed), 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        groups = self.dataset.by_queue
        chosen = rng.integers(len(groups), size=len(self))
        indices = np.empty(len(self), np.int64)
        for g, candidates in enumerate(groups):
            where = np.flatnonzero(chosen == g)
            indices[where] = rng.choice(candidates, size=len(where))
        return iter(indices.tolist())


def collate(samples) -> Batch:
    def stack(key, dtype=torch.float32):
        return torch.as_tensor(np.stack([s[key] for s in samples]), dtype=dtype)

    return Batch(
        contexts=stack("context"),
        units=[s["unit"] for s in samples],
        windows=[s["window"] for s in samples],
        data=dict(
            future=stack("future"),
            aht=stack("aht"),
            mask=stack("mask", torch.bool),
            planning_aht=torch.tensor([s["planning_aht"] for s in samples], dtype=torch.float64),
            cost_scale=torch.tensor([s["cost_scale"] for s in samples], dtype=torch.float64),
        ),
    )


class CallCenterTask(Task):
    name, unit, series_per_prompt, advantage = "callcenter", "queue", 1, "return_to_go"

    def __init__(self, cfg):
        data, decision = cfg.data, cfg.decision
        self.root, self.context_length, self.horizon = (
            data.root,
            int(data.context_length),
            int(data.horizon),
        )
        self.batch_size, self.eval_batch_size = (
            int(data.train_batch_size),
            int(data.get("eval_batch_size", 8)),
        )
        self.clip_multiplier = cfg.model.get("clip_to_training_max")
        self.cost = StaffingCost(
            StaffingRule(
                interval_minutes=int(decision.interval_minutes),
                target_service_level=float(decision.target_service_level),
            ),
            CostWeights(
                understaff=float(decision.understaff_weight),
                overstaff=float(decision.overstaff_weight),
                breach_penalty=float(decision.breach_penalty),
                shortfall=float(decision.shortfall_weight),
            ),
            default_aht=float(decision.get("default_aht_minutes", 3.66)),
        )

    def _windows(self, split):
        return CallCenterWindows(self.root, split, self.context_length, self.horizon)

    def train_loader(self, seed: int):
        dataset = self._windows("train")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=QueueBalancedSampler(dataset, seed),
            drop_last=True,
            collate_fn=collate,
        )

    def eval_loader(self, split: str, *, subset: bool = False):
        return DataLoader(
            self._windows(split), batch_size=self.eval_batch_size, shuffle=False, collate_fn=collate
        )

    def forecast_bounds(self):
        if not self.clip_multiplier:
            return None
        metadata = json.loads((Path(self.root) / "metadata.json").read_text())
        return (0.0, float(self.clip_multiplier) * metadata["training_max_calls"])

    def score(self, batch: Batch, paths: torch.Tensor) -> Score:
        d = {k: v.to(paths.device) for k, v in batch.data.items()}
        return self.cost(
            paths, d["future"], d["aht"], d["planning_aht"], d["mask"], d["cost_scale"]
        )

    @staticmethod
    def summarize(frame: pd.DataFrame) -> dict[str, float]:
        return {
            "missed_pct": 100 * unit_macro(frame, "missed"),
            "under_hours": unit_macro(frame, "under_hours"),
            "over_hours": unit_macro(frame, "over_hours"),
        }
