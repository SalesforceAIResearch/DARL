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

"""Reproduce the call-center penalty-weight (lambda) trade-off: labor vs service cost of Base, SFT and DARL (QGE)
retrained at each lambda, for Moirai 2.0 (optionally Chronos-2).

    python repro/callcenter_lambda.py [--checkpoints ../checkpoints] [--pretrained-dir ../models] \
        [--data data/callcenter] [--output results/repro_callcenter_lambda]

Run from the repository root (the directory holding darl/). Every model is scored on the test split with
its q50 (deployed) decision path (configs/callcenter/<backbone>.yaml). The realized cost at the reported
weights splits into

    labor   = understaffing + overstaffing terms,
    service = breach penalty + squared shortfall terms,

both divided by the queue's cost scale, so that the objective at lambda is labor + lambda * service. Labor is
the cost with the breach and shortfall weights set to zero; service is the full cost minus labor. Both are
averaged over windows within each queue, then over the six queues. The script prints one row per model and
writes ``<output>/pareto_callcenter.csv`` (columns backbone, series, order, label, labor, service; series
``base_noshift``, ``sft_noshift`` and ``qge``, one ``qge`` row per lambda) and the per-window costs in
``<output>/per_window.parquet``.

Checkpoint layout (``--checkpoints``): ``callcenter-lambda/<backbone>/{sft,lam<lambda>}/`` with
``config.json`` and ``model.safetensors`` or ``model.pt``. The pretrained models are read from
``--pretrained-dir`` (``moirai-2.0-R-small/``, ``chronos-2/``) when present, else downloaded from Hugging Face.
Data: ``scripts/prepare_callcenter.py`` output (README, "Data").

``--backbones`` (default ``moirai2``) selects the backbones. Only Moirai 2.0 checkpoints are released;
add ``chronos2`` to score Chronos-2 checkpoints you trained with ``configs/<task>/chronos2.yaml``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _common import BACKBONES, add_backbone_argument, require_checkpoints  # noqa: E402

LAMBDAS = ("0.0625", "0.125", "0.25", "0.5", "1", "2", "4", "8")


def labor_service(task, policy):
    """Per test window: queue, window id, labor and service cost of the q50 path."""
    import pandas as pd
    import torch

    full = task.cost.weights
    labor_only = replace(full, breach_penalty=0.0, shortfall=0.0)
    q50 = policy.quantile_levels.index(0.5)
    rows = []
    with torch.no_grad():
        for batch in task.eval_loader("test"):
            quantiles = torch.as_tensor(policy.forecast(batch.contexts, task.horizon))
            path = quantiles[:, [q50]].to(policy.device)
            task.cost.weights = full
            total = task.score(batch, path).cost[:, 0]
            task.cost.weights = labor_only
            labor = task.score(batch, path).cost[:, 0]
            task.cost.weights = full
            rows.append(
                pd.DataFrame(
                    {
                        "unit": batch.units,
                        "window": batch.windows,
                        "labor": labor.cpu().numpy(),
                        "service": (total - labor).cpu().numpy(),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoints", type=Path, default=ROOT.parent / "checkpoints")
    parser.add_argument("--pretrained-dir", type=Path, default=ROOT.parent / "models")
    parser.add_argument("--data", type=Path, default=ROOT / "data/callcenter")
    parser.add_argument("--output", type=Path, default=ROOT / "results/repro_callcenter_lambda")
    add_backbone_argument(parser)
    args = parser.parse_args()

    import pandas as pd
    import torch

    from darl.backbones import build_policy
    from darl.config import load_config
    from darl.tasks import build_task

    frames, rows, lines = [], [], []
    for backbone in args.backbones:
        name, local, hub = BACKBONES[backbone]
        pretrained = args.pretrained_dir / local
        base = str(pretrained) if pretrained.is_dir() else hub
        cfg = load_config(
            str(ROOT / f"configs/callcenter/{backbone}.yaml"),
            [f"data.root={args.data}", f"model.pretrained={base}"],
        )
        task = build_task(cfg)
        directory = args.checkpoints / "callcenter-lambda" / backbone
        models = [
            ("base_noshift", 0, "q50", base),
            ("sft_noshift", 0, "q50", str(directory / "sft")),
        ]
        models += [("qge", i, lam, str(directory / f"lam{lam}")) for i, lam in enumerate(LAMBDAS)]
        require_checkpoints([m[3] for m in models[1:]])
        lines += [f"== {name}", f"{'':18s}{'labor':>9s}{'service':>9s}"]
        for series, order, label, checkpoint in models:
            policy = build_policy(cfg, checkpoint, bounds=task.forecast_bounds())
            frame = labor_service(task, policy)
            del policy
            torch.cuda.empty_cache()
            per_queue = frame.groupby("unit")[["labor", "service"]].mean().mean()
            rows.append(
                dict(
                    backbone=backbone,
                    series=series,
                    order=order,
                    label=label,
                    labor=float(per_queue.labor),
                    service=float(per_queue.service),
                )
            )
            frames.append(frame.assign(backbone=backbone, series=series, label=label))
            shown = {"base_noshift": "Base", "sft_noshift": "SFT"}.get(
                series, f"QGE lambda={label}"
            )
            lines.append(f"{shown:18s}{per_queue.labor:9.4f}{per_queue.service:9.4f}")
            print(
                f"{backbone} {shown}: labor {per_queue.labor:.4f}, service {per_queue.service:.4f}",
                flush=True,
            )
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "pareto_callcenter.csv", index=False)
    pd.concat(frames, ignore_index=True).to_parquet(args.output / "per_window.parquet", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
