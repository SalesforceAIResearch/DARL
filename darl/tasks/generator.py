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

"""Generator commitment with advance procurement (GIFT-Eval Electricity, hourly, 48 h).

Each customer owns a generator of capacity ``P`` (the 0.9 quantile of its
training load). From the forecast, an exact dynamic program commits the
generator hour by hour (start-up cost 0.4 P, running cost 0.24 P per hour,
minimum run 4 h, every episode starts off and finishes its minimum run inside
the horizon) and buys in advance, at the grid price 1.0, the forecast load the
generator will not cover. In real time the generator covers what the advance
purchase does not (generation price 0.6, up to ``P``); a remaining shortfall is
bought at 4x the grid price and a surplus resold at 0.5x. The window cost is
normalized by grid price x ``P`` x horizon.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .base import Batch, Score, Task, evenly_spaced

SPLITS = {
    "train": ("2011-01-01", "2014-01-01"),
    "val": ("2014-01-01", "2014-07-01"),
    "test": ("2014-07-01", "2015-01-01"),
}
RAW_TO_KW = 0.25  # the GIFT-Eval series sum four 15-minute kW readings per hour


# ============================================================================ decision layer
@dataclass(frozen=True)
class Commitment:
    grid_price: float = 1.0
    generation_price: float = 0.6
    running_cost: float = 0.24  # per kW of capacity per hour on
    startup_cost: float = 0.4  # per kW of capacity per start
    minimum_run_hours: int = 4
    buy_price_ratio: float = 4.0  # real-time shortfall, x grid price
    sell_price_ratio: float = 0.5  # real-time surplus resale, x grid price

    def schedule(self, demand: np.ndarray, capacity: np.ndarray) -> np.ndarray:
        """Cost-minimizing on/off plan for forecast demand ``(..., H)``; capacity broadcasts to ``(...)``."""
        y = np.clip(np.asarray(demand, np.float64), 0, None)
        p = np.broadcast_to(np.asarray(capacity, np.float64), y.shape[:-1])
        shape, h = y.shape, y.shape[-1]
        gain = (
            (self.grid_price - self.generation_price) * np.minimum(y / p[..., None], 1)
            - self.running_cost
        ).reshape(-1, h)
        n, m = len(gain), int(self.minimum_run_hours)
        # state 0 off, 1 on and free to stop, j > 1: j - 1 more hours must run
        value = np.full((n, m + 1), -np.inf)
        value[:, :2] = 0
        choose = np.zeros((h, n, 2), bool)
        for t in range(h - 1, -1, -1):
            nxt = np.empty_like(value)
            begin = gain[:, t] - self.startup_cost + value[:, m]
            stay = gain[:, t] + value[:, 1]
            choose[t, :, 0] = begin > value[:, 0]
            choose[t, :, 1] = stay > value[:, 0]
            nxt[:, 0] = np.maximum(value[:, 0], begin)
            nxt[:, 1] = np.maximum(value[:, 0], stay)
            for state in range(2, m + 1):
                nxt[:, state] = gain[:, t] + value[:, state - 1]
            value = nxt
        on = np.zeros((n, h), bool)
        state, rows = np.zeros(n, int), np.arange(n)
        for t in range(h):
            locked = state > 1
            take = locked | choose[t, rows, np.minimum(state, 1)]
            on[:, t] = take
            state = np.where(locked, state - 1, np.where(take, np.where(state == 0, m, 1), 0))
        return on.reshape(shape)

    def plan(self, forecast: np.ndarray, capacity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Commitment and advance purchase from the forecast alone."""
        y = np.clip(np.asarray(forecast, np.float64), 0, None)
        p = np.broadcast_to(np.asarray(capacity, np.float64), y.shape[:-1])
        on = self.schedule(y, p)
        return on, np.maximum(y - on * p[..., None], 0)

    def realize(
        self, on: np.ndarray, advance: np.ndarray, actual: np.ndarray, capacity: np.ndarray
    ) -> dict:
        y = np.clip(np.asarray(actual, np.float64), 0, None)
        p = np.broadcast_to(np.asarray(capacity, np.float64), y.shape[:-1])
        u = np.broadcast_to(on, y.shape)
        generation = np.minimum(np.maximum(y - advance, 0), u * p[..., None])
        shortfall = np.maximum(y - advance - generation, 0)
        surplus = np.maximum(advance + generation - y, 0)
        starts = u & ~np.concatenate([np.zeros((*u.shape[:-1], 1), bool), u[..., :-1]], -1)
        h = y.shape[-1]
        cost = (
            self.grid_price * advance.sum(-1)
            + self.generation_price * generation.sum(-1)
            + self.running_cost * p * u.sum(-1)
            + self.startup_cost * p * starts.sum(-1)
        )
        cost = cost / (self.grid_price * p * h)
        cost = cost + (
            self.buy_price_ratio * shortfall.sum(-1) - self.sell_price_ratio * surplus.sum(-1)
        ) / (p * h)
        return dict(
            cost=cost,
            balancing_kwh=shortfall.sum(-1),
            resale_kwh=surplus.sum(-1),
            demand_kwh=y.sum(-1),
            startups_per_day=starts.sum(-1) * 24 / h,
        )


# ============================================================================ data preparation
def _dst_artifacts(start: datetime, stop: datetime) -> np.ndarray:
    """Hour offsets of the fabricated 01:00 value on the last Sunday of March and October."""
    out = []
    for year in range(start.year, stop.year + 1):
        for month in (3, 10):
            last = datetime(year, month + 1, 1) - timedelta(days=1)
            sunday = last - timedelta(days=(last.weekday() + 1) % 7)
            out.append(int(((sunday + timedelta(hours=1)) - start).total_seconds() / 3600))
    return np.array(out, np.int64)


def _origins(start, length, active, context, horizon, split, artifacts):
    begin, end = (datetime.fromisoformat(x) for x in SPLITS[split])
    lo = max(int((begin - start).total_seconds() / 3600), active + context)
    hi = min(length, int((end - start).total_seconds() / 3600))
    first = ((lo + 23) // 24) * 24
    candidates = np.arange(
        first, hi - horizon + 1, 24 if split == "train" else horizon, dtype=np.int64
    )
    keep = ~((candidates[:, None] <= artifacts) & (artifacts < candidates[:, None] + horizon)).any(
        1
    )
    return candidates[keep]


def prepare(
    source: str | Path,
    output: str | Path,
    *,
    context: int = 4000,
    horizon: int = 48,
    capacity_quantile: float = 0.9,
) -> dict:
    """Customers, capacities and windows from the GIFT-Eval ``electricity/H`` Arrow shards.

    Training windows start every midnight; validation and test windows tile
    their period without overlap. Windows whose target contains a DST artifact
    are dropped (in contexts the artifact is masked as missing). Customers
    and capacities are chosen from training data only.
    """
    import pyarrow as pa

    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} must be new or empty")
    shards = sorted(source.glob("*.arrow"))
    rows = []
    for shard in shards:
        with pa.memory_map(str(shard), "r") as stream:
            rows.extend(pa.ipc.open_stream(stream).read_all().to_pylist())
    values, customers, windows = [], [], {s: [] for s in SPLITS}
    for row in sorted(rows, key=lambda r: r["item_id"]):
        raw = np.asarray(row["target"], np.float32)
        start = row["start"].replace(tzinfo=None)
        end = min(len(raw), int((datetime(2014, 1, 1) - start).total_seconds() / 3600))
        positive = np.flatnonzero(np.isfinite(raw[:end]) & (raw[:end] > 0))
        if not len(positive):
            continue
        active = int(positive[0])
        train = raw[active:end]
        if len(train) < context + horizon or not np.isfinite(train).all() or (train < 0).any():
            continue
        capacity = float(np.quantile(train.astype(np.float64) * RAW_TO_KW, capacity_quantile))
        if capacity <= 0:
            continue
        artifacts = _dst_artifacts(start, start + timedelta(hours=len(raw)))
        chosen = {
            s: _origins(start, len(raw), active, context, horizon, s, artifacts) for s in SPLITS
        }
        if not len(chosen["train"]):
            continue
        for split, origins in chosen.items():
            windows[split] += [(len(customers), int(t)) for t in origins]
        customers.append(
            dict(item_id=row["item_id"], start=start.isoformat(), capacity_kw=capacity)
        )
        values.append(raw)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "values.npy", np.stack(values))
    for split, entries in windows.items():
        np.save(output / f"{split}_windows.npy", np.asarray(entries, np.int64))
    manifest = dict(
        context_length=context,
        prediction_length=horizon,
        raw_to_kw=RAW_TO_KW,
        capacity_quantile=capacity_quantile,
        splits=SPLITS,
        customers=customers,
        window_counts={k: len(v) for k, v in windows.items()},
        source_sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in shards},
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ============================================================================ datasets
class GeneratorWindows(Dataset):
    def __init__(self, root: str | Path, split: str, max_windows_per_customer: int | None = None):
        root = Path(root)
        manifest = json.loads((root / "manifest.json").read_text())
        self.customers = manifest["customers"]
        self.context, self.horizon = (
            int(manifest["context_length"]),
            int(manifest["prediction_length"]),
        )
        self.values = np.load(root / "values.npy", mmap_mode="r")
        windows = np.load(root / f"{split}_windows.npy")
        if max_windows_per_customer is not None:
            chosen = []
            for owner in range(len(self.customers)):
                rows = np.flatnonzero(windows[:, 0] == owner)
                chosen += rows[evenly_spaced(len(rows), max_windows_per_customer)].tolist()
            windows = windows[np.asarray(chosen, int)]
        self.windows = windows
        self.by_customer = [np.flatnonzero(windows[:, 0] == i) for i in range(len(self.customers))]
        self.artifacts = [
            _dst_artifacts(datetime.fromisoformat(c["start"]), datetime(2015, 1, 1))
            for c in self.customers
        ]

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        owner, t = (int(v) for v in self.windows[i])
        context = self.values[owner, t - self.context : t].astype(np.float32)
        masked = self.artifacts[owner] - t + self.context
        context[masked[(masked >= 0) & (masked < self.context)]] = np.nan
        return dict(
            context=context,
            future=self.values[owner, t : t + self.horizon].astype(np.float32),
            capacity=self.customers[owner]["capacity_kw"],
            unit=self.customers[owner]["item_id"],
            window=f"{self.customers[owner]['item_id']}/{t}",
        )


class CustomerBalancedSampler(Sampler):
    """Uniform customer, then a uniform training window; deterministic per (seed, epoch)."""

    def __init__(self, dataset: GeneratorWindows, seed: int):
        self.dataset, self.seed, self.epoch = dataset, int(seed), 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch]))
        owners = rng.integers(len(self.dataset.by_customer), size=len(self))
        indices = np.empty(len(owners), np.int64)
        for owner, candidates in enumerate(self.dataset.by_customer):
            where = np.flatnonzero(owners == owner)
            indices[where] = rng.choice(candidates, size=len(where))
        return iter(indices.tolist())


def collate(samples) -> Batch:
    return Batch(
        contexts=torch.as_tensor(np.stack([s["context"] for s in samples])),
        units=[s["unit"] for s in samples],
        windows=[s["window"] for s in samples],
        data=dict(
            future=torch.as_tensor(np.stack([s["future"] for s in samples])),
            capacity=torch.tensor([s["capacity"] for s in samples], dtype=torch.float64),
        ),
    )


class GeneratorTask(Task):
    name, unit, series_per_prompt, advantage = "generator", "customer", 1, "outcome"

    def __init__(self, cfg):
        data, d = cfg.data, cfg.decision
        self.root, self.batch_size = data.root, int(data.train_batch_size)
        self.eval_batch_size = int(data.get("eval_batch_size", 32))
        self.validation_windows = data.get("validation_windows_per_customer")
        self.horizon = int(data.horizon)
        self.layer = Commitment(
            grid_price=float(d.grid_price),
            generation_price=float(d.generation_price),
            running_cost=float(d.running_cost),
            startup_cost=float(d.startup_cost),
            minimum_run_hours=int(d.minimum_run_hours),
            buy_price_ratio=float(d.buy_price_ratio),
            sell_price_ratio=float(d.sell_price_ratio),
        )

    def train_loader(self, seed: int):
        dataset = GeneratorWindows(self.root, "train")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=CustomerBalancedSampler(dataset, seed),
            drop_last=True,
            collate_fn=collate,
        )

    def eval_loader(self, split: str, *, subset: bool = False):
        split = {"validation": "val"}.get(split, split)
        limit = self.validation_windows if subset else None
        return DataLoader(
            GeneratorWindows(self.root, split, limit),
            batch_size=self.eval_batch_size,
            shuffle=False,
            collate_fn=collate,
        )

    def score(self, batch: Batch, paths: torch.Tensor) -> Score:
        forecast = paths.detach().double().cpu().numpy() * RAW_TO_KW  # (B, P, H) kW
        actual = batch.data["future"].double().numpy()[:, None] * RAW_TO_KW
        capacity = batch.data["capacity"].numpy()[:, None]
        on, advance = self.layer.plan(forecast, capacity)
        result = self.layer.realize(on, advance, np.broadcast_to(actual, forecast.shape), capacity)

        def as_tensor(x):
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=paths.device)

        return Score(
            cost=as_tensor(result["cost"]),
            diagnostics={
                k: as_tensor(result[k])
                for k in ("balancing_kwh", "resale_kwh", "demand_kwh", "startups_per_day")
            },
        )

    @staticmethod
    def summarize(frame: pd.DataFrame) -> dict[str, float]:
        per = frame.groupby("unit")[["balancing_kwh", "resale_kwh", "demand_kwh"]].sum()
        valid = per.demand_kwh > 0
        return {
            "balancing_pct": float(100 * (per.balancing_kwh / per.demand_kwh)[valid].mean()),
            "resale_pct": float(100 * (per.resale_kwh / per.demand_kwh)[valid].mean()),
            "starts_per_day": float(frame.groupby("unit")["startups_per_day"].mean().mean()),
        }
