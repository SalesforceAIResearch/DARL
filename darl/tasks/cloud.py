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

"""Cloud allocation (Bitbrains VMs, 5-minute CPU and memory usage, 4-hour horizon).

Decision layer (instance catalog): every hour each VM rents one instance from a
fixed public catalog,

* GCP e2 shared-core: e2-micro (0.25 vCPU, 1 GiB, $0.0084/h), e2-small (0.5, 2,
  $0.0168/h), e2-medium (1, 4, $0.0335/h);
* AWS c5 / m5 / r5 shapes (2, 4, 8 GiB per vCPU at $0.0425, $0.048, $0.063 per
  vCPU-hour) with 2, 4, 8, 16, 32, 48, 64 or 96 vCPUs,

where one vCPU delivers the VM's nominal MHz per core. Renting instance ``i`` for
an hour of 5-minute steps costs

    price_i + beta * ref * dt * sum_t [e(rho_cpu,t) + e(rho_mem,t)],
    e(rho) = max(0, (1 - rho*) / (1 - min(rho, 0.99)) - 1),

the excess of the M/M/1 response-time factor over its value at the target
utilization rho* = 0.8 (beta = 1, dt = 1/12 h). ``ref`` is the price of the
cheapest instance covering the VM's provisioned cores and memory; the window
cost is divided by ``ref`` x hours. The planner picks, per hour, the instance
with the lowest cost on the forecast path; the choice is charged on the
realized, jointly observed steps.

Data (written by ``scripts/prepare_cloud.py``): ``{train,val,test}.parquet``
(one row per VM and split segment, with ``dataset``, ``series_id``, ``freq``,
``frequency_seconds``, ``series_start``, ``offset``/``end_offset`` in absolute
steps, and per-step arrays
``cpu_usage_mhz``, ``memory_usage_kb``, ``cpu_cores_provisioned``,
``cpu_capacity_provisioned_mhz``, ``memory_capacity_provisioned_kb``) and
``evaluation_windows.parquet`` (GIFT-Eval forecast origins: ``dataset``,
``series_id``, ``freq``, ``split``, ``term``, ``window_index``,
``prediction_length``, ``context_end_offset``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .base import Batch, Score, Task, evenly_spaced

TARGETS = ("cpu_usage_mhz", "memory_usage_kb")
CAPACITY = (
    "cpu_cores_provisioned",
    "cpu_capacity_provisioned_mhz",
    "memory_capacity_provisioned_kb",
)
KB_PER_GIB = 1024.0**2
SHARED_CORE = ((0.25, 1.0, 0.0084), (0.5, 2.0, 0.0168), (1.0, 4.0, 0.0335))
FAMILIES = ((2.0, 0.0425), (4.0, 0.048), (8.0, 0.063))  # GiB per vCPU, $ per vCPU-hour
SIZES = (2, 4, 8, 16, 32, 48, 64, 96)


# ============================================================================ decision layer
@dataclass(frozen=True)
class Catalog:
    latency_weight: float = 1.0  # beta
    target_utilization: float = 0.8  # rho*
    utilization_cap: float = 0.99
    reallocation_seconds: int = 3600

    def instances(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(vCPU, memory KB, $ per hour) for every instance."""
        rows = list(SHARED_CORE) + [
            (s, s * per, s * price) for per, price in FAMILIES for s in SIZES
        ]
        vcpu, gib, price = (np.asarray(x, np.float64) for x in zip(*rows, strict=True))
        return vcpu, gib * KB_PER_GIB, price

    def reference_price(self, cores: np.ndarray, memory_kb: np.ndarray) -> np.ndarray:
        vcpu, memory, price = self.instances()
        covers = (vcpu[None] >= cores[:, None] - 1e-9) & (memory[None] >= memory_kb[:, None])
        ref = np.where(covers, price[None], np.inf).min(1)
        return np.where(np.isfinite(ref), ref, price.max())

    def segments(self, horizon: int, frequency_seconds: int) -> list[tuple[int, int]]:
        steps = self.reallocation_seconds // frequency_seconds
        return [(s, min(s + steps, horizon)) for s in range(0, horizon, steps)]

    def _excess(self, rho: torch.Tensor) -> torch.Tensor:
        r = rho.clamp(0.0, self.utilization_cap)
        return ((1.0 - self.target_utilization) / (1.0 - r) - 1.0).clamp_min(0.0)

    @torch.no_grad()
    def __call__(self, paths, actual, observed, origin, frequency_seconds: int) -> Score:
        """paths ``(VM, 2, P, H)``; actual/observed ``(VM, 2, H)``; origin ``(VM, 3)`` = (cores, MHz, KB)."""
        device, f64 = paths.device, torch.float64
        vcpu, memory_kb, price = (
            torch.as_tensor(x, device=device, dtype=f64) for x in self.instances()
        )
        origin = origin.to(device, f64)
        ref = torch.as_tensor(
            self.reference_price(origin[:, 0].cpu().numpy(), origin[:, 2].cpu().numpy()),
            device=device,
            dtype=f64,
        )  # (VM,)
        cpu_cap = vcpu[None] * (origin[:, 1] / origin[:, 0])[:, None]  # (VM, I) MHz
        dt = frequency_seconds / 3600.0
        fc = paths.to(f64).clamp_min(0.0)
        raw = actual.to(device, f64)
        act = torch.nan_to_num(raw).clamp_min(0.0)
        joint = observed.to(device, torch.bool).all(1)  # (VM, H)
        vm, _, groups, horizon = fc.shape
        total = torch.zeros((vm, groups), device=device, dtype=f64)
        rent = torch.zeros_like(total)
        hours = 0.0
        chosen_cpu = torch.zeros((vm, groups, horizon), device=device, dtype=f64)
        chosen_mem = torch.zeros_like(chosen_cpu)
        for start, end in self.segments(horizon, frequency_seconds):
            length = (end - start) * dt
            hours += length
            planned = price * length + self.latency_weight * ref[:, None, None] * dt * (
                self._excess(fc[:, 0, :, start:end, None] / cpu_cap[:, None, None, :])
                + self._excess(fc[:, 1, :, start:end, None] / memory_kb)
            ).sum(-2)  # (VM, P, I)
            pick = planned.argmin(-1)  # (VM, P)
            realized = price * length + self.latency_weight * ref[:, None] * dt * (
                (
                    self._excess(act[:, 0, start:end, None] / cpu_cap[:, None, :])
                    + self._excess(act[:, 1, start:end, None] / memory_kb)
                )
                * joint[:, start:end, None]
            ).sum(-2)  # (VM, I)
            total += torch.gather(realized, 1, pick)
            rent += price[pick] * length
            chosen_cpu[..., start:end] = torch.gather(cpu_cap, 1, pick)[..., None]
            chosen_mem[..., start:end] = memory_kb[pick][..., None]
        norm = ref[:, None] * hours
        valid = (joint & torch.isfinite(raw).all(1))[:, None]  # (VM, 1, H)
        cpu_used, mem_used = act[:, 0, None], act[:, 1, None]
        overload = ((cpu_used > chosen_cpu) | (mem_used > chosen_mem)) & valid
        headroom = (
            (cpu_used > self.target_utilization * chosen_cpu)
            | (mem_used > self.target_utilization * chosen_mem)
        ) & valid
        cost = (total / norm).float()
        return Score(
            cost=cost,
            diagnostics=dict(
                rent=(rent / norm).float(),
                overload_steps=overload.sum(-1).float(),
                headroom_steps=headroom.sum(-1).float(),
                valid_steps=valid.sum(-1).float().expand_as(cost).contiguous(),
            ),
        )


# ============================================================================ data
class SeriesStore:
    """Per-VM usage and provisioned capacity in absolute offsets across the split files."""

    def __init__(
        self,
        root: str | Path,
        splits=("train", "val", "test"),
        frequency: str = "5T",
        datasets=("bitbrains_fast_storage", "bitbrains_rnd"),
    ):
        self.root = Path(root)
        self.segments: dict[str, list[dict]] = defaultdict(list)
        columns = [
            "dataset",
            "series_id",
            "frequency_seconds",
            "series_start",
            "offset",
            "end_offset",
            *TARGETS,
            *CAPACITY,
        ]
        for split in splits:
            table = pq.read_table(
                self.root / f"{split}.parquet", columns=columns, filters=[("freq", "=", frequency)]
            )
            for row in table.to_pylist():
                if row["dataset"] not in datasets:
                    continue
                values = {
                    c: np.asarray(row[c], np.float64 if c in CAPACITY else np.float32)
                    for c in (*TARGETS, *CAPACITY)
                }
                self.segments[row["series_id"]].append(
                    dict(
                        split=split,
                        dataset=row["dataset"],
                        frequency=int(row["frequency_seconds"]),
                        start=row["series_start"],
                        offset=int(row["offset"]),
                        end=int(row["end_offset"]),
                        values=values,
                    )
                )
        for segments in self.segments.values():
            segments.sort(key=lambda s: s["offset"])

    def slice(self, series_id: str, column: str, start: int, end: int) -> np.ndarray:
        pieces, cursor = [], start
        for s in self.segments[series_id]:
            left, right = max(start, s["offset"]), min(end, s["end"])
            if left >= right:
                continue
            if left != cursor:
                raise ValueError(f"Gap in {series_id} at {cursor}")
            pieces.append(s["values"][column][left - s["offset"] : right - s["offset"]])
            cursor = right
        if cursor != end:
            raise ValueError(f"Incomplete slice of {series_id} [{start}, {end})")
        return np.concatenate(pieces) if len(pieces) > 1 else pieces[0].copy()


@dataclass(frozen=True)
class WindowSpec:
    dataset: str
    series_id: str
    origin: int  # first forecast step (absolute offset)
    frequency: int
    capacity: tuple[float, float, float]
    window: str


class CloudWindows(Dataset):
    def __init__(
        self, store: SeriesStore, specs: list[WindowSpec], context_length: int, horizon: int
    ):
        self.store, self.specs, self.context_length, self.horizon = (
            store,
            specs,
            context_length,
            horizon,
        )

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, i):
        s = self.specs[i]

        def get(a, b):
            return np.stack([self.store.slice(s.series_id, c, a, b) for c in TARGETS]).astype(
                np.float32
            )

        future = get(s.origin, s.origin + self.horizon)
        return dict(
            context=get(s.origin - self.context_length, s.origin),
            future=future,
            observed=np.isfinite(future),
            origin=np.asarray(s.capacity, np.float64),
            frequency=s.frequency,
            unit=f"{s.dataset}/{s.series_id}",
            window=s.window,
        )


def collate(samples) -> Batch:
    contexts = torch.as_tensor(np.stack([s["context"] for s in samples]))  # (VM, 2, T)
    frequencies = {s["frequency"] for s in samples}
    if len(frequencies) != 1:
        raise ValueError("A batch must share one sampling frequency")
    return Batch(
        contexts=contexts.reshape(-1, contexts.shape[-1]),  # CPU, memory adjacent
        units=[s["unit"] for s in samples],
        windows=[s["window"] for s in samples],
        data=dict(
            future=torch.as_tensor(np.stack([s["future"] for s in samples])),
            observed=torch.as_tensor(np.stack([s["observed"] for s in samples])),
            origin=torch.as_tensor(np.stack([s["origin"] for s in samples])),
            frequency=frequencies.pop(),
        ),
    )


class EpochShuffle(Sampler):
    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch = n, int(seed), 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return self.n

    def __iter__(self):
        return iter(np.random.default_rng([self.seed, self.epoch]).permutation(self.n).tolist())


class CloudTask(Task):
    name, unit, series_per_prompt, advantage = "cloud", "vm", 2, "outcome"

    def __init__(self, cfg):
        data, decision = cfg.data, cfg.decision
        self.root, self.frequency, self.datasets = (
            data.root,
            str(data.get("frequency", "5T")),
            tuple(data.datasets),
        )
        self.context_length, self.horizon = int(data.context_length), int(data.horizon)
        self.stride, self.batch_size = int(data.training_stride), int(data.train_batch_size)
        self.eval_batch_size = int(data.get("eval_batch_size", 32))
        self.coverage = float(data.get("minimum_coverage", 0.9))
        self.subset = dict(data.get("validation_subset", {}))
        self.catalog = Catalog(
            latency_weight=float(decision.latency_weight),
            target_utilization=float(decision.target_utilization),
            utilization_cap=float(decision.get("utilization_cap", 0.99)),
            reallocation_seconds=int(decision.reallocation_seconds),
        )
        self._stores: dict = {}

    def _store(self, splits):
        if splits not in self._stores:
            self._stores[splits] = SeriesStore(self.root, splits, self.frequency, self.datasets)
        return self._stores[splits]

    def _usable(self, future: np.ndarray, frequency: int, capacity) -> bool:
        joint = np.isfinite(future).all(0)
        if joint.mean() < self.coverage:
            return False
        if any(
            joint[a:b].mean() < self.coverage
            for a, b in self.catalog.segments(self.horizon, frequency)
        ):
            return False
        return all(np.isfinite(c) and c > 0 for c in capacity)

    def train_loader(self, seed: int):
        store, specs = self._store(("train",)), []
        for series_id, segments in sorted(store.segments.items()):
            s = segments[0]
            for index, origin in enumerate(
                range(s["offset"] + self.context_length, s["end"] - self.horizon + 1, self.stride)
            ):
                local = origin - s["offset"]
                context = np.stack(
                    [s["values"][c][local - self.context_length : local] for c in TARGETS]
                )
                future = np.stack([s["values"][c][local : local + self.horizon] for c in TARGETS])
                capacity = tuple(float(s["values"][c][local - 1]) for c in CAPACITY)
                if np.isfinite(context).sum(1).min() < 1 or not self._usable(
                    future, s["frequency"], capacity
                ):
                    continue
                specs.append(
                    WindowSpec(
                        s["dataset"],
                        series_id,
                        origin,
                        s["frequency"],
                        capacity,
                        f"{series_id}/train/{index}",
                    )
                )
        dataset = CloudWindows(store, specs, self.context_length, self.horizon)
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            sampler=EpochShuffle(len(dataset), seed),
            drop_last=True,
            collate_fn=collate,
        )

    def eval_loader(self, split: str, *, subset: bool = False):
        split = {"validation": "val"}.get(split, split)
        store = self._store(("train", "val", "test"))
        table = pq.read_table(
            Path(self.root) / "evaluation_windows.parquet",
            filters=[("freq", "=", self.frequency), ("split", "=", split), ("term", "=", "short")],
        )
        candidates = defaultdict(list)
        for row in table.to_pylist():
            if row["series_id"] not in store.segments or row["dataset"] not in self.datasets:
                continue
            origin, frequency = (
                int(row["context_end_offset"]),
                store.segments[row["series_id"]][0]["frequency"],
            )
            if int(row["prediction_length"]) != self.horizon or origin < self.context_length:
                continue
            capacity = tuple(
                float(store.slice(row["series_id"], c, origin - 1, origin)[0]) for c in CAPACITY
            )
            future = np.stack(
                [store.slice(row["series_id"], c, origin, origin + self.horizon) for c in TARGETS]
            )
            if not self._usable(future, frequency, capacity):
                continue
            candidates[(row["dataset"], row["series_id"])].append(
                WindowSpec(
                    row["dataset"],
                    row["series_id"],
                    origin,
                    frequency,
                    capacity,
                    f"{row['series_id']}/{split}/{int(row['window_index'])}/{origin}",
                )
            )
        specs = []
        for dataset in sorted({d for d, _ in candidates}):
            vms = sorted(s for d, s in candidates if d == dataset)
            if subset:
                vms = [
                    vms[i] for i in evenly_spaced(len(vms), self.subset.get("max_vms_per_dataset"))
                ]
            for vm in vms:
                windows = sorted(candidates[(dataset, vm)], key=lambda w: w.origin)
                if subset:
                    windows = [
                        windows[i]
                        for i in evenly_spaced(len(windows), self.subset.get("max_windows_per_vm"))
                    ]
                specs += windows
        return DataLoader(
            CloudWindows(store, specs, self.context_length, self.horizon),
            batch_size=self.eval_batch_size,
            shuffle=False,
            collate_fn=collate,
        )

    def score(self, batch: Batch, paths: torch.Tensor) -> Score:
        d = batch.data
        paired = paths.reshape(len(batch), 2, *paths.shape[1:])
        return self.catalog(paired, d["future"], d["observed"], d["origin"], int(d["frequency"]))

    @staticmethod
    def summarize(frame: pd.DataFrame) -> dict[str, float]:
        valid = frame["valid_steps"].sum()
        return {
            "overload_pct": 100 * frame["overload_steps"].sum() / valid,
            "headroom_pct": 100 * frame["headroom_steps"].sum() / valid,
        }
