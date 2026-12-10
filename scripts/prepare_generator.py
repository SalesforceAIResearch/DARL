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

"""Build the generator-commitment dataset from GIFT-Eval ``electricity/H``.

    python scripts/prepare_generator.py --source /path/to/gift-eval/electricity/H --output data/generator

``--source`` is the directory with the Arrow shard(s) of the GIFT-Eval hourly
electricity dataset (Hugging Face ``Salesforce/GiftEval``).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darl.tasks.generator import prepare  # noqa: E402

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
manifest = prepare(args.source, args.output)
print(
    json.dumps(
        {"customers": len(manifest["customers"]), "windows": manifest["window_counts"]}, indent=2
    )
)
