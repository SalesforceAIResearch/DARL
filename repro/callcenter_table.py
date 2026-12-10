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

"""Reproduce the call-center results table (Base, SFT, DARL (PL), DARL (QGE); Moirai 2.0, optionally Chronos-2).

    python repro/callcenter_table.py [--checkpoints ../checkpoints] [--pretrained-dir ../models] \
        [--data data/callcenter] [--output results/repro_callcenter]

Run from the repository root (the directory holding darl/). For each backbone, the script scores the
pretrained model and the three released checkpoints on the test split with the q50 (deployed) decision path
(configs/callcenter/<backbone>.yaml, ``darl.evaluate.score_split``), writes
``<output>/<backbone>/per_window.parquet`` and ``summary.json``, and prints the table rows: test cost
(absolute for Base, change vs Base otherwise), missed-service-level share, and under- and overstaffed
agent-hours per day, all macro-averaged over the six queues.

Checkpoint layout (``--checkpoints``): ``callcenter/<backbone>/{sft,pl,qge}/`` with ``config.json`` and
``model.safetensors`` or ``model.pt``. The pretrained models are read from ``--pretrained-dir``
(``moirai-2.0-R-small/``, ``chronos-2/``) when present, else downloaded from Hugging Face.
Data: ``scripts/prepare_callcenter.py`` output (README, "Data").

``--backbones`` (default ``moirai2``) selects the backbones. Only Moirai 2.0 checkpoints are released;
add ``chronos2`` to score Chronos-2 checkpoints you trained with ``configs/<task>/chronos2.yaml``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from _common import BACKBONES, add_backbone_argument, require_checkpoints  # noqa: E402

ROWS = (("base", "Base"), ("sft", "SFT"), ("pl", "DARL (PL)"), ("qge", "DARL (QGE)"))


def evaluate(backbone: str, args) -> dict:
    """Test q50 cost and diagnostics of Base, SFT, PL and QGE (skipped when the summary exists)."""
    out = args.output / backbone
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())
    import pandas as pd
    import torch

    from darl.backbones import build_policy
    from darl.config import load_config
    from darl.evaluate import score_split
    from darl.tasks import build_task, unit_macro

    _, local, hub = BACKBONES[backbone]
    pretrained = args.pretrained_dir / local
    base = str(pretrained) if pretrained.is_dir() else hub
    cfg = load_config(
        str(ROOT / f"configs/callcenter/{backbone}.yaml"),
        [f"data.root={args.data}", f"model.pretrained={base}"],
    )
    task = build_task(cfg)
    checkpoints = {
        "base": base,
        **{m: str(args.checkpoints / "callcenter" / backbone / m) for m, _ in ROWS[1:]},
    }
    require_checkpoints(list(checkpoints.values())[1:])
    frames, summary = [], {}
    for model, checkpoint in checkpoints.items():
        policy = build_policy(cfg, checkpoint, bounds=task.forecast_bounds())
        frame = score_split(task, policy, "test", paths="q50").assign(model=model)
        del policy
        torch.cuda.empty_cache()
        frames.append(frame)
        summary[model] = {
            "checkpoint": checkpoint,
            "test_cost": unit_macro(frame, "cost"),
            "diagnostics": task.summarize(frame),
        }
        if model != "base":
            summary[model]["change_vs_base_pct"] = 100 * (
                summary[model]["test_cost"] / summary["base"]["test_cost"] - 1
            )
        print(
            f"{backbone}/{model}: {frame.window.nunique()} test windows, q50 cost {summary[model]['test_cost']:.5f}",
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(out / "per_window.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoints", type=Path, default=ROOT.parent / "checkpoints")
    parser.add_argument("--pretrained-dir", type=Path, default=ROOT.parent / "models")
    parser.add_argument("--data", type=Path, default=ROOT / "data/callcenter")
    parser.add_argument("--output", type=Path, default=ROOT / "results/repro_callcenter")
    add_backbone_argument(parser)
    args = parser.parse_args()

    lines = []
    for backbone in args.backbones:
        name = BACKBONES[backbone][0]
        summary = evaluate(backbone, args)
        lines += [
            f"== {name}",
            f"{'':12s}{'Cost':>14s}{'Missed':>9s}{'Under (h)':>11s}{'Over (h)':>10s}",
        ]
        for model, label in ROWS:
            entry = summary[model]
            d = entry["diagnostics"]
            cost = (
                f"{entry['test_cost']:.2f} (abs.)"
                if model == "base"
                else f"{entry['change_vs_base_pct']:+.1f}%"
            )
            lines.append(
                f"{label:12s}{cost:>14s}{d['missed_pct']:>8.1f}%{d['under_hours']:>11.0f}{d['over_hours']:>10.0f}"
            )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
