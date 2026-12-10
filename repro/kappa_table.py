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

"""Reproduce the exploration-width (kappa) ablation: change in test cost vs the pretrained model for DARL (QGE)
trained with kappa in {0.25, 0.5, 1, 2, 4}, on the three tasks (Moirai 2.0, optionally Chronos-2).

    python repro/kappa_table.py [--checkpoints ../checkpoints] [--pretrained-dir ../models] \
        [--data-root data] [--output results/repro_kappa]

Run from the repository root (the directory holding darl/). For each task and backbone, the script scores the
pretrained model and the five kappa checkpoints on the test split with the q50 (deployed) decision path
(configs/<task>/<backbone>.yaml, ``darl.evaluate.score_split``; Moirai 2.0 feeds its q50 back as context
beyond one 64-step block), writes ``<output>/<task>/<backbone>/summary.json``, and prints
``100 (J / J_base - 1)`` per kappa (costs averaged within each queue, VM or customer, then over them).

Checkpoints (``--checkpoints``): ``kappa/<task>/<backbone>/kappa{0.25,0.5,2,4}/``; kappa = 1 is the main-table
QGE checkpoint ``<task>/<backbone>/qge/``. Each holds ``config.json`` and ``model.safetensors`` or
``model.pt``. The pretrained models are read from ``--pretrained-dir`` (``moirai-2.0-R-small/``,
``chronos-2/``) when present, else downloaded from Hugging Face. Data: ``<data-root>/<task>`` as prepared by
``scripts/prepare_<task>.py`` (README, "Data").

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

TASKS = (("callcenter", "Staffing"), ("cloud", "Cloud"), ("generator", "Generator"))
KAPPAS = ("0.25", "0.5", "1", "2", "4")


def checkpoint(args, task: str, backbone: str, kappa: str) -> Path:
    if kappa == "1":
        return args.checkpoints / task / backbone / "qge"
    return args.checkpoints / "kappa" / task / backbone / f"kappa{kappa}"


def evaluate(task_name: str, backbone: str, args) -> dict:
    """Test q50 cost of Base and every kappa checkpoint (skipped when the summary exists)."""
    out = args.output / task_name / backbone
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())
    import torch

    from darl.backbones import build_policy
    from darl.config import load_config
    from darl.evaluate import score_split
    from darl.tasks import build_task, unit_macro

    _, local, hub = BACKBONES[backbone]
    pretrained = args.pretrained_dir / local
    base = str(pretrained) if pretrained.is_dir() else hub
    cfg = load_config(
        str(ROOT / f"configs/{task_name}/{backbone}.yaml"),
        [f"data.root={args.data_root / task_name}", f"model.pretrained={base}"],
    )
    task = build_task(cfg)
    models = {
        "base": base,
        **{f"kappa{k}": str(checkpoint(args, task_name, backbone, k)) for k in KAPPAS},
    }
    require_checkpoints(list(models.values())[1:])
    summary = {}
    for model, path in models.items():
        policy = build_policy(cfg, path, bounds=task.forecast_bounds())
        frame = score_split(task, policy, "test", paths="q50")
        del policy
        torch.cuda.empty_cache()
        summary[model] = {"checkpoint": path, "test_cost": unit_macro(frame, "cost")}
        if model != "base":
            summary[model]["change_vs_base_pct"] = 100 * (
                summary[model]["test_cost"] / summary["base"]["test_cost"] - 1
            )
        print(
            f"{task_name}/{backbone}/{model}: test q50 cost {summary[model]['test_cost']:.5f}",
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoints", type=Path, default=ROOT.parent / "checkpoints")
    parser.add_argument("--pretrained-dir", type=Path, default=ROOT.parent / "models")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/repro_kappa")
    add_backbone_argument(parser)
    args = parser.parse_args()

    lines = [f"{'kappa':24s}" + "".join(f"{k:>9s}" for k in KAPPAS)]
    for task_name, title in TASKS:
        lines.append(title)
        for backbone in args.backbones:
            name = BACKBONES[backbone][0]
            summary = evaluate(task_name, backbone, args)
            lines.append(
                f"  {name:22s}"
                + "".join(f"{summary[f'kappa{k}']['change_vs_base_pct']:>+8.1f}%" for k in KAPPAS)
            )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
