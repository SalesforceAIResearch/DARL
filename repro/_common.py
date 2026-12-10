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

"""Shared options of the reproduction scripts.

Only Moirai 2.0 checkpoints are released, so every script scores ``moirai2`` by default.
``--backbones moirai2 chronos2`` also scores Chronos-2 checkpoints that you trained
yourself with ``configs/<task>/chronos2.yaml`` and placed in the same layout.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# backbone -> (display name, folder under --pretrained-dir, Hugging Face repo id)
BACKBONES = {
    "moirai2": ("Moirai 2.0", "moirai-2.0-R-small", "Salesforce/moirai-2.0-R-small"),
    "chronos2": ("Chronos-2", "chronos-2", "amazon/chronos-2"),
}
RELEASED_BACKBONES = ("moirai2",)


def add_backbone_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--backbones",
        nargs="+",
        choices=list(BACKBONES),
        default=list(RELEASED_BACKBONES),
        help="backbones to score (default: moirai2, the released checkpoints)",
    )


def require_checkpoints(paths) -> None:
    """Exit with a clear message when a checkpoint directory is missing."""
    missing = [str(p) for p in paths if not Path(p).is_dir()]
    if not missing:
        return
    lines = ["Missing checkpoint directories:", *(f"  {p}" for p in missing)]
    if any("chronos2" in p for p in missing):
        lines += [
            "Chronos-2 checkpoints are not released. Train them with, e.g.,",
            "  python -m darl.train --config configs/<task>/chronos2.yaml --output runs/<name>",
            "and copy the selected checkpoint into the layout above, or drop chronos2 from --backbones.",
        ]
    else:
        lines.append("Download the released checkpoints as described in the README.")
    raise SystemExit("\n".join(lines))
