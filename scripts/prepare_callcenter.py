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

"""Build the pooled six-queue call-center dataset from the wide 15-minute exports.

    python scripts/prepare_callcenter.py --source /path/to/exports --output data/callcenter

``--source`` is a directory holding ``usbank_6cat_calls_15min_wide.csv`` (calls
per interval) and ``usbank_6cat_aht_15min_wide.csv`` (AHT in seconds), which you
build from your own copy of the records. Both have an ``interval`` column on a
regular 15-minute grid starting at midnight and one column per queue; leave
missing values empty. The full specification is in the README, under "Data".
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darl.tasks.callcenter import prepare  # noqa: E402

parser = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--context-length", type=int, default=4000)
parser.add_argument("--horizon", type=int, default=96)
args = parser.parse_args()
metadata = prepare(
    args.source, args.output, context_length=args.context_length, horizon=args.horizon
)
print(json.dumps({k: metadata[k] for k in ("queues", "window_counts", "cost_scale")}, indent=2))
