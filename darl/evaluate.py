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

"""Deterministic evaluation: realized decision cost of every quantile and shifted path.

For each model and split, the forecaster's quantile paths ``q_tau`` and the
shifted paths ``q50 + k (q90 - q50)`` are passed to the task's decision layer
and charged on the realized future. The report gives, per model,

* the cost of the deployed decision path (q50; DARL's trained decision path),
* ``+ shift``: the single path with the lowest validation cost, applied to test,
* the operational diagnostics of both, and
* the change of each against a reference model's q50, with a paired bootstrap.

Costs are averaged over windows within a unit (queue, VM or customer), then
over units.

    python -m darl.evaluate --config configs/cloud/chronos2.yaml \\
        --model base=amazon/chronos-2 --model darl=runs/cloud_chronos2/checkpoint-900 \\
        --output results/cloud_chronos2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .backbones import build_policy
from .config import load_config
from .tasks import build_task, unit_macro

SHIFTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)


def path_names(levels) -> list[str]:
    return [f"q{round(float(q) * 100):02d}" for q in levels] + [f"k{k:g}" for k in SHIFTS]


def build_paths(quantiles: torch.Tensor, levels) -> torch.Tensor:
    """``(series, quantile, horizon)`` -> ``(series, path, horizon)`` in ``path_names`` order."""
    levels = [round(float(q), 4) for q in levels]
    q50, q90 = quantiles[:, levels.index(0.5)], quantiles[:, levels.index(0.9)]
    shifted = torch.stack([q50 + k * (q90 - q50) for k in SHIFTS], dim=1)
    return torch.cat([quantiles, shifted], dim=1)


@torch.no_grad()
def score_split(
    task, policy, split: str, *, subset: bool = False, paths: str = "all"
) -> pd.DataFrame:
    """One row per window and path: realized cost and the task's diagnostics."""
    names = path_names(policy.quantile_levels) if paths == "all" else ["q50"]
    rows = []
    for batch in task.eval_loader(split, subset=subset):
        quantiles = torch.as_tensor(policy.forecast(batch.contexts, task.horizon))
        candidates = build_paths(quantiles, policy.quantile_levels)
        if paths != "all":
            candidates = candidates[:, [path_names(policy.quantile_levels).index("q50")]]
        score = task.score(batch, candidates.to(policy.device))
        columns = {"cost": score.cost, **score.diagnostics}
        columns = {k: v.detach().float().cpu().numpy() for k, v in columns.items()}
        for p, name in enumerate(names):
            frame = pd.DataFrame({k: v[:, p] for k, v in columns.items()})
            frame.insert(0, "path", name)
            frame.insert(0, "window", batch.windows)
            frame.insert(0, "unit", batch.units)
            rows.append(frame)
    frame = pd.concat(rows, ignore_index=True)
    frame.insert(0, "split", split)
    return frame


def validation_cost(task, policy) -> float:
    """Training-time model selection: q50 cost on the fixed validation subset."""
    return unit_macro(score_split(task, policy, "validation", subset=True, paths="q50"), "cost")


def paired_change(
    frame: pd.DataFrame,
    model: str,
    reference: str,
    *,
    within_unit: bool,
    samples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """100 (J_model / J_reference - 1) on test q50 with a paired 95 % bootstrap interval.

    Units are resampled, or, when there are only a few units (call-center
    queues), windows are resampled within each unit.
    """
    test = frame[(frame.split == "test") & (frame.path == "q50")]
    a = test[test.model == model].set_index("window")["cost"]
    b = test[test.model == reference].set_index("window")["cost"]
    units = test[test.model == reference].set_index("window")["unit"]
    joined = pd.DataFrame({"a": a, "b": b, "unit": units}).dropna()
    groups = [g[["a", "b"]].to_numpy() for _, g in joined.groupby("unit")]
    point = 100 * (
        np.mean([g[:, 0].mean() for g in groups]) / np.mean([g[:, 1].mean() for g in groups]) - 1
    )
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        if within_unit:
            picked = [g[rng.integers(len(g), size=len(g))] for g in groups]
        else:
            picked = [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        means = np.array([g.mean(0) for g in picked])
        draws.append(100 * (means[:, 0].mean() / means[:, 1].mean() - 1))
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(point), float(low), float(high)


def summarize(frame: pd.DataFrame, task, reference: str | None) -> dict:
    summary = {}
    for model, part in frame.groupby("model", sort=False):
        val, test = part[part.split == "validation"], part[part.split == "test"]
        validation = val.groupby("path").apply(lambda g: unit_macro(g, "cost"))
        shift = str(validation.idxmin())
        entry = {
            "test_cost": unit_macro(test[test.path == "q50"], "cost"),
            "validation_cost": float(validation["q50"]),
            "shift_path": shift,
            "shift_test_cost": unit_macro(test[test.path == shift], "cost"),
            "diagnostics": task.summarize(test[test.path == "q50"]),
            "shift_diagnostics": task.summarize(test[test.path == shift]),
        }
        if reference is not None and model != reference:
            change = paired_change(frame, model, reference, within_unit=task.unit == "queue")
            entry["change_vs_reference_pct"] = dict(point=change[0], ci95=[change[1], change[2]])
            ref = summary[reference]["test_cost"]
            entry["shift_change_vs_reference_pct"] = 100 * (entry["shift_test_cost"] / ref - 1)
        summary[model] = entry
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="label=checkpoint (directory, weight file or Hugging Face id); the first is the reference",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--override", nargs="*", default=[])
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.override)
    task = build_task(cfg)
    args.output.mkdir(parents=True, exist_ok=True)
    frames = []
    for item in args.model:
        label, checkpoint = item.split("=", 1)
        policy = build_policy(cfg, checkpoint, bounds=task.forecast_bounds())
        for split in ("validation", "test"):
            frame = score_split(task, policy, split).assign(model=label)
            frames.append(frame)
            print(
                f"{label}/{split}: {frame.window.nunique()} windows, q50 cost "
                f"{unit_macro(frame[frame.path == 'q50'], 'cost'):.5f}",
                flush=True,
            )
        del policy
        torch.cuda.empty_cache()
    frame = pd.concat(frames, ignore_index=True)
    frame.to_parquet(args.output / "per_window.parquet", index=False)
    reference = args.model[0].split("=", 1)[0]
    summary = summarize(frame, task, reference)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for model, entry in summary.items():
        change = entry.get("change_vs_reference_pct", {}).get("point")
        print(
            f"{model:10s} test {entry['test_cost']:.5f}"
            + ("" if change is None else f" ({change:+.1f}% vs {reference})")
            + f" | + shift ({entry['shift_path']}) {entry['shift_test_cost']:.5f}"
        )


if __name__ == "__main__":
    main()
