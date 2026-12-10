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

"""Build the cloud-allocation dataset (Bitbrains VMs, 5-minute) from GIFT-Eval and the GWA-T-12 traces.

    python scripts/prepare_cloud.py --gift-eval /path/to/gift-eval --traces /path/to/traces --output data/cloud

``--gift-eval`` is a local copy of GIFT-Eval (Hugging Face ``Salesforce/GiftEval``)
containing ``bitbrains_fast_storage/5T`` and ``bitbrains_rnd/5T``. ``--traces``
holds the GWA-T-12 archives ``gwa_t_12_fastStorage.zip`` and ``gwa_t_12_rnd.zip``;
missing archives are downloaded there and checked against their SHA-256.

* Usage (CPU MHz, memory KB) and the forecast origins come from GIFT-Eval. The
  provisioned capacity (cores, MHz, memory KB) is read from the original traces
  on the same 5-minute grid; the CPU and memory usage recomputed from the traces
  must match GIFT-Eval, which checks the alignment.
* Splits, per VM in 5-minute steps from its first timestamp: test is GIFT-Eval's
  test period (the union over its short, medium and long terms), validation the
  720 steps (one long-term horizon) before it, and train everything earlier.
* Validation and test origins are GIFT-Eval's short-term (48-step) windows;
  validation windows tile the validation segment.

Writes ``{train,val,test}.parquet``, ``evaluation_windows.parquet`` and
``manifest.json``; the columns are described in ``darl/tasks/cloud.py``.
"""

import argparse
import hashlib
import json
import math
import zipfile
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FREQ, STEP_SECONDS, SHORT = "5T", 300, 48  # GIFT-Eval prediction length for minutely data
TERMS = {"short": 1, "medium": 10, "long": 15}  # GIFT-Eval horizon multipliers
TEST_SPLIT, MAX_WINDOWS = 0.1, 20  # GIFT-Eval test-window rule
ARCHIVES = {
    "bitbrains_fast_storage": dict(
        filename="gwa_t_12_fastStorage.zip",
        directory="fastStorage/2013-8",
        prefix="fastStorage_",
        url="https://atlarge-research.com/gwa-traces/gwa_t_12_fastStorage.zip",
        sha256="11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671",
    ),
    "bitbrains_rnd": dict(
        filename="gwa_t_12_rnd.zip",
        directory="rnd/2013-7",
        prefix="rnd_",
        url="https://atlarge-research.com/gwa-traces/gwa_t_12_rnd.zip",
        sha256="d3d9ddebb689c0b5463f2e4cfd8956e84bdcdf138b4476320855393e2b229a06",
    ),
}
CAPACITY = {
    "cpu_cores_provisioned": "CPU cores",
    "cpu_capacity_provisioned_mhz": "CPU capacity provisioned [MHZ]",
    "memory_capacity_provisioned_kb": "Memory capacity provisioned [KB]",
}
USAGE = {"cpu_usage_mhz": "CPU usage [MHZ]", "memory_usage_kb": "Memory usage [KB]"}

SERIES_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("series_id", pa.string()),
        ("freq", pa.string()),
        ("frequency_seconds", pa.int32()),
        ("series_start", pa.timestamp("s")),
        ("offset", pa.int64()),
        ("end_offset", pa.int64()),
    ]
    + [(name, pa.list_(pa.float32())) for name in USAGE]
    + [(name, pa.list_(pa.float64())) for name in CAPACITY]
)
WINDOW_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("series_id", pa.string()),
        ("freq", pa.string()),
        ("split", pa.string()),
        ("term", pa.string()),
        ("window_index", pa.int64()),
        ("prediction_length", pa.int64()),
        ("context_end_offset", pa.int64()),
    ]
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def archive(directory: Path, spec: dict) -> Path:
    """The verified GWA-T-12 archive, downloaded if missing."""
    path = directory / spec["filename"]
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".partial")
        print(f"Downloading {spec['url']}", flush=True)
        for _ in range(20):  # the server may close long transfers early; resume where it stopped
            done = partial.stat().st_size if partial.exists() else 0
            request = Request(spec["url"], headers={"Range": f"bytes={done}-"} if done else {})
            try:
                with urlopen(request, timeout=60) as response:
                    if done and response.status != 206:
                        done = 0  # no resume support: start over
                    total = done + int(response.headers.get("Content-Length", 0))
                    with partial.open("ab" if done else "wb") as sink:
                        while block := response.read(1 << 20):
                            sink.write(block)
            except (OSError, IncompleteRead) as error:
                print(
                    f"  interrupted at {partial.stat().st_size} bytes ({error}); resuming",
                    flush=True,
                )
                continue
            if partial.stat().st_size >= total:
                break
            print(
                f"  interrupted at {partial.stat().st_size} of {total} bytes; resuming", flush=True
            )
        if sha256(partial) != spec["sha256"]:
            raise ValueError(
                f"Downloaded {partial} does not match the published archive; delete it and retry"
            )
        partial.rename(path)
    elif sha256(path) != spec["sha256"]:
        raise ValueError(f"{path} does not match the published archive (sha256 {spec['sha256']})")
    return path


def read_gift_eval(directory: Path) -> list[dict]:
    rows = []
    for shard in sorted(directory.glob("*.arrow")):
        with pa.memory_map(str(shard), "r") as stream:
            rows.extend(pa.ipc.open_stream(stream).read_all().to_pylist())
    if not rows:
        raise FileNotFoundError(f"No GIFT-Eval shards in {directory}")
    return sorted(rows, key=lambda r: r["item_id"])


def test_windows(term: str, min_length: int) -> int:
    """GIFT-Eval's number of test windows for a term (``min_length``: shortest series of the dataset)."""
    return min(max(1, math.ceil(TEST_SPLIT * min_length / (TERMS[term] * SHORT))), MAX_WINDOWS)


def split_bounds(length: int, min_length: int) -> dict[str, tuple[int, int]]:
    test = min(length - TERMS[t] * SHORT * test_windows(t, min_length) for t in TERMS)
    val = test - TERMS["long"] * SHORT
    return {"train": (0, val), "val": (val, test), "test": (test, length)}


def from_traces(traces: zipfile.ZipFile, spec: dict, item_id: str, start, length: int):
    """Capacity and usage of one VM on the 5-minute grid of its GIFT-Eval series."""
    with traces.open(f"{spec['directory']}/{item_id.removeprefix(spec['prefix'])}.csv") as stream:
        frame = pd.read_csv(stream, sep=";", skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    # The header says [ms], but the values are Unix seconds. Like GIFT-Eval, floor
    # to 5-minute bins and keep the first record of each bin.
    index = pd.DatetimeIndex(pd.to_datetime(frame["Timestamp [ms]"], unit="s")).floor("5min")
    frame = frame[[*CAPACITY.values(), *USAGE.values()]].astype("float64").set_index(index)
    frame = frame[~frame.index.duplicated(keep="first")].sort_index(kind="stable")
    grid = pd.date_range(start, periods=length, freq="5min")
    capacity = frame[list(CAPACITY.values())].resample("5min").mean().reindex(grid).to_numpy().T
    usage = (
        frame[list(USAGE.values())]
        .astype("float32")
        .resample("5min")
        .mean()
        .reindex(grid)
        .to_numpy()
        .T
    )
    return capacity, usage


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--gift-eval", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"{args.output} must be new or empty")

    series = {split: [] for split in ("train", "val", "test")}
    windows, manifest = [], {"frequency": FREQ, "datasets": {}}
    for dataset, spec in ARCHIVES.items():
        rows = read_gift_eval(args.gift_eval / dataset / FREQ)
        min_length = min(len(r["target"][0]) for r in rows)
        with zipfile.ZipFile(archive(args.traces, spec)) as traces:
            for row in rows:
                item_id, start = row["item_id"], row["start"]
                usage = np.stack(
                    [
                        np.asarray(row["target"][0], np.float32),  # CPU MHz
                        np.asarray(row["past_feat_dynamic_real"][0], np.float32),
                    ]
                )  # memory KB
                length = usage.shape[1]
                capacity, recomputed = from_traces(traces, spec, item_id, start, length)
                if not np.allclose(usage, recomputed, rtol=2e-6, atol=1e-5, equal_nan=True):
                    raise ValueError(f"{dataset}/{item_id}: trace usage does not match GIFT-Eval")
                bounds = split_bounds(length, min_length)
                series_id = f"{dataset}/{FREQ}/{item_id}"
                for split in series:
                    left, right = bounds[split]
                    series[split].append(
                        dict(
                            dataset=dataset,
                            series_id=series_id,
                            freq=FREQ,
                            frequency_seconds=STEP_SECONDS,
                            series_start=start,
                            offset=left,
                            end_offset=right,
                            **{name: usage[i, left:right] for i, name in enumerate(USAGE)},
                            **{name: capacity[i, left:right] for i, name in enumerate(CAPACITY)},
                        )
                    )
                counts = {
                    "val": (bounds["val"][1] - bounds["val"][0]) // SHORT,
                    "test": test_windows("short", min_length),
                }
                for split, count in counts.items():
                    first = bounds[split][1] - count * SHORT
                    windows += [
                        dict(
                            dataset=dataset,
                            series_id=series_id,
                            freq=FREQ,
                            split=split,
                            term="short",
                            window_index=i,
                            prediction_length=SHORT,
                            context_end_offset=first + i * SHORT,
                        )
                        for i in range(count)
                    ]
        manifest["datasets"][dataset] = dict(
            vms=len(rows),
            split_steps={s: bounds[s][1] - bounds[s][0] for s in series},
            archive=spec["filename"],
            archive_sha256=spec["sha256"],
        )
        print(
            f"{dataset}: {len(rows)} VMs, steps per split {manifest['datasets'][dataset]['split_steps']}",
            flush=True,
        )

    args.output.mkdir(parents=True, exist_ok=True)
    for split, rows in series.items():
        pq.write_table(
            pa.Table.from_pylist(rows, schema=SERIES_SCHEMA),
            args.output / f"{split}.parquet",
            compression="zstd",
        )
    pq.write_table(
        pa.Table.from_pylist(windows, schema=WINDOW_SCHEMA),
        args.output / "evaluation_windows.parquet",
        compression="zstd",
    )
    manifest["evaluation_windows"] = {
        s: sum(w["split"] == s for w in windows) for s in ("val", "test")
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["evaluation_windows"]))


if __name__ == "__main__":
    main()
