<div align="center">

# DARL: Decision-Aligned Reinforcement Learning<br>for Time-Series Foundation Models

**Post-train forecasters to reduce the cost of downstream decisions.**

[Paper](https://arxiv.org/abs/2612.03928)

</div>

DARL adapts time-series foundation models (such as **Moirai 2.0** and **Chronos-2**) using the realized cost of an existing
decision system as the reinforcement learning signal. It supports various decision scenarios, including call-center
staffing, cloud resource allocation, and generator commitment.

![Three CPU-usage forecasts with the same MASE select different hourly capacity rentals and incur different rent and congestion costs.](assets/teaser.png)

**Equal forecast accuracy can yield different decision costs.** Forecasts with
the same error can lead to different capacity commitments and congestion
penalties. DARL trains the forecaster on the cost of those decisions.

- **Learn from actual decision costs.** Score candidate forecasts through the existing decision system, without solver gradients or a learned cost surrogate.
- **Explore with pretrained uncertainty.** Quantile-guided exploration (QGE) uses frozen pretrained quantile gaps to set exploration scales while adapting the forecast center.
- **Keep the deployment workflow.** The adapted model supplies its median forecast to the same decision system, with no additional inference steps.

## Results

Across three tasks and two backbones, DARL reduces decision cost by **25.8% on
average**, compared with **7.0% for supervised fine-tuning (SFT)**.

| Task | Backbone | SFT | DARL (QGE) |
|---|---|---:|---:|
| Call-center staffing | Moirai 2.0 | −7.4% | **−26.2%** |
| Call-center staffing | Chronos-2 | −6.6% | **−26.6%** |
| Cloud allocation | Moirai 2.0 | −8.8% | **−44.7%** |
| Cloud allocation | Chronos-2 | −18.6% | **−50.7%** |
| Generator commitment | Moirai 2.0 | −0.4% | **−3.1%** |
| Generator commitment | Chronos-2 | −0.4% | **−3.2%** |
| **Average** | | **−7.0%** | **−25.8%** |

Results reported in the [paper](https://arxiv.org/abs/2612.03928). Entries are
percentage changes in test decision cost relative to the **same backbone's
pretrained model**, using median forecasts; lower is better. The average equally
weights the six relative changes. Costs are averaged over windows within each
queue, VM, or customer, then over those units.

## Installation

Use Python 3.10 or 3.11. The training and evaluation commands use CUDA when
available and fall back to CPU otherwise; a CUDA GPU is recommended for training.

```bash
git clone https://github.com/SalesforceAIResearch/DARL.git
cd DARL
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Dependencies are constrained in [pyproject.toml](pyproject.toml), including
`torch>=2.3,<2.5`, `transformers<5`, and `chronos-forecasting>=2.2,<3`.
Keep these constraints when installing the backbones.

**Availability:** this repository provides DARL training code, task configurations,
and evaluation scripts. DARL checkpoints are not provided. The pretrained backbone
weights are downloaded from Hugging Face when first used.

## Quick Start

Train and evaluate **Moirai 2.0 on generator commitment**. Run all commands from
the repository root in the environment above. This walkthrough uses the full
training configuration, with 3,000 updates and validation every 150 updates.

### 1. Prepare the data

Download only the hourly electricity subset of
[GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval), then build the
task dataset. The download uses the installed `huggingface_hub` Python package.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Salesforce/GiftEval",
    repo_type="dataset",
    allow_patterns="electricity/H/*",
    local_dir="data/raw/gift-eval",
)
PY

python scripts/prepare_generator.py \
    --source data/raw/gift-eval/electricity/H \
    --output data/generator
```

### 2. Train with DARL

```bash
python -m darl.train \
    --config configs/generator/moirai2.yaml \
    --output runs/generator_moirai2
```

Training selects the checkpoint with the lowest median-forecast decision cost
on a fixed validation subset. The run directory contains:

| Output | Contents |
|---|---|
| `config.yaml` | Resolved run configuration |
| `validation_history.jsonl` | Validation decision cost at each evaluation |
| `best_checkpoint.json` | Selected checkpoint path, step, and validation cost |
| `checkpoint-<step>/` | Selected model configuration and weights |

### 3. Compare against the pretrained model

Read the selected path from `best_checkpoint.json`, then evaluate both models:

```bash
DARL_CHECKPOINT=$(python -c 'import json; from pathlib import Path; print(json.loads(Path("runs/generator_moirai2/best_checkpoint.json").read_text())["checkpoint"])')

python -m darl.evaluate \
    --config configs/generator/moirai2.yaml \
    --model base=Salesforce/moirai-2.0-R-small \
    --model "darl=$DARL_CHECKPOINT" \
    --output results/generator_moirai2
```

Open `results/generator_moirai2/summary.json` to compare `test_cost` and
`change_vs_reference_pct` for DARL against Base. A negative percentage means
lower decision cost. Per-window costs and operational diagnostics are saved in
`per_window.parquet`.

<details>
<summary><strong>What does evaluation measure?</strong></summary>

Evaluation scores the median (`q50`), every predicted quantile, and shifted paths
`q50 + k (q90 - q50)` for the shift values defined in
[darl/evaluate.py](darl/evaluate.py).

The main result, `test_cost`, uses the deployed median forecast. The separate
`shift_test_cost` uses the path selected by lowest validation cost from all
evaluated candidates. Summaries include operational diagnostics and a paired
95% bootstrap interval for each adapted model's median-cost change against the
first `--model`, which serves as the reference.

</details>

## Tasks & Backbones

Every task has configurations for both backbones. Choose
`configs/<task>/{moirai2,chronos2}.yaml` for training and evaluation.

| Task | Forecast-to-decision system | Data | Configurations |
|---|---|---|---|
| Call-center staffing | Erlang-C staffing for six pooled queues | Call arrivals and average handle times | [Moirai 2.0](configs/callcenter/moirai2.yaml) · [Chronos-2](configs/callcenter/chronos2.yaml) |
| Cloud allocation | Hourly CPU/memory instance rentals | GIFT-Eval Bitbrains usage and GWA-T-12 capacity traces | [Moirai 2.0](configs/cloud/moirai2.yaml) · [Chronos-2](configs/cloud/chronos2.yaml) |
| Generator commitment | Generator scheduling and advance electricity procurement | GIFT-Eval hourly electricity demand | [Moirai 2.0](configs/generator/moirai2.yaml) · [Chronos-2](configs/generator/chronos2.yaml) |

The pretrained backbone IDs are
[`Salesforce/moirai-2.0-R-small`](https://huggingface.co/Salesforce/moirai-2.0-R-small)
and [`amazon/chronos-2`](https://huggingface.co/amazon/chronos-2).
Set `model.pretrained` in the YAML or through `--override` to use local weights.

<details>
<summary><strong>Call-center data preparation</strong></summary>

Place `usbank_6cat_calls_15min_wide.csv` (call arrivals) and
`usbank_6cat_aht_15min_wide.csv` (average handle time in seconds) in one directory:

```bash
python scripts/prepare_callcenter.py --source /path/to/callcenter --output data/callcenter
```

Both files need an `interval` column in `YYYY-MM-DD HH:MM:SS` format on a gap-free
15-minute grid starting at midnight, followed by the same queue columns in the
same order: `Retail`, `Business`, `Premier`, `Telesales`, `Consumer_Loans`, and
`Online_Banking`. Leave missing values empty. Preparation masks missing calls
and fills invalid handle times. The grid must cover the dates in `SPLITS` in
[darl/tasks/callcenter.py](darl/tasks/callcenter.py), from 2001-03-26 to 2003-10-26.

</details>

<details>
<summary><strong>Cloud data preparation</strong></summary>

Obtain `bitbrains_fast_storage/5T` and `bitbrains_rnd/5T` from
[GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval), preserving their
directory structure. Then run:

```bash
python scripts/prepare_cloud.py \
    --gift-eval /path/to/gift-eval \
    --traces data/raw/bitbrains \
    --output data/cloud
```

The script downloads missing GWA-T-12 trace archives into `--traces`, checks
their SHA-256 hashes, and aligns provisioned capacity with GIFT-Eval usage.
Test uses GIFT-Eval's test period; validation uses the preceding 720 five-minute
steps (60 hours), and training uses the earlier observations. Validation and
test forecast origins use 48-step short-term windows.

</details>

<details>
<summary><strong>Generator data format and splits</strong></summary>

The Quick Start uses the Arrow shards in GIFT-Eval's `electricity/H` directory.
Each record has an `item_id`, a `start` timestamp, and an hourly `target`.
Training uses 2011–2013, validation uses the first half of 2014, and test uses
the second half of 2014. See [darl/tasks/generator.py](darl/tasks/generator.py)
for the commitment rule, cost model, and preparation logic.

</details>

## Method Overview

For each historical window, DARL samples candidate forecast paths, passes them
through the fixed decision system, and scores the resulting commitments against
the realized future. A group-relative policy-gradient update favors paths with
lower costs. Each rollout group is used for one gradient update, without a KL term.

With **quantile-guided exploration (QGE)**, the trainable median sets the center
of a two-piece normal sampling kernel. A frozen pretrained copy supplies the
lower and upper exploration scales from its q10/q50/q90 gaps. The forecast can
adapt to decision costs while retaining input-dependent exploration scales.

At deployment, only the adapted forecaster and the existing decision system are
needed; the frozen reference and sampling kernel are used during training.

<details>
<summary><strong>Sampler and advantage options</strong></summary>

The sampler and advantage normalization can be selected independently:

| Configuration | Value | Behavior |
|---|---|---|
| `darl.sampler` | `qge` (default) | Trainable median center with frozen pretrained exploration widths; options under `darl.kernel` |
| `darl.sampler` | `pl` | Sample from the model's quantile-induced piecewise-linear distribution with exponential tails; train all quantiles, with no frozen reference; options under `darl.pl` |
| `darl.advantage_normalization` | `none` (default) | Leave-one-out advantages |
| `darl.advantage_normalization` | `std` | Normalize group-relative rewards by their population standard deviation |

For example, run PL with standard-deviation normalization:

```bash
python -m darl.train \
    --config configs/generator/moirai2.yaml \
    --output runs/generator_moirai2_pl_std \
    --override darl.sampler=pl darl.advantage_normalization=std
```

Use `--override key.sub=value` for other settings, such as `data.root` or
`model.pretrained`. See [darl/kernel.py](darl/kernel.py),
[darl/objective.py](darl/objective.py), and the task YAMLs for implementation
and configuration details.

</details>

## Reproducing the Paper

The Quick Start trains and compares a DARL model with its pretrained backbone.
The scripts in `repro/` evaluate the larger collections of trained models needed
for the paper's tables and ablations, using deployed median forecasts.

**Prerequisites:** prepare the task data and supply the required checkpoints.
Full comparison tables require SFT, DARL (PL), and DARL (QGE) models. This
repository provides DARL training; it does not include an SFT training entry
point or pretrained DARL/SFT checkpoints. The lambda and kappa experiments also
require separately trained variants with the paper's experiment settings.

| Script | Experiment | Required adapted models |
|---|---|---|
| [callcenter_table.py](repro/callcenter_table.py) | Staffing cost and service diagnostics | SFT, PL, QGE |
| [cloud_table.py](repro/cloud_table.py) | Cloud cost, overload, and headroom | SFT, PL, QGE |
| [generator_table.py](repro/generator_table.py) | Generator cost, balancing, resale, and starts | SFT, PL, QGE |
| [callcenter_lambda.py](repro/callcenter_lambda.py) | Labor–service trade-off | SFT and QGE variants for the lambda experiment |
| [kappa_table.py](repro/kappa_table.py) | Exploration-width ablation | QGE at kappa = 0.25, 0.5, 1, 2, 4 |

<details>
<summary><strong>Checkpoint layout and evaluation commands</strong></summary>

Arrange model configurations and weights under a common directory:

```text
checkpoints/
  callcenter/<backbone>/{sft,pl,qge}/
  cloud/<backbone>/{sft,pl,qge}/
  generator/<backbone>/{sft,pl,qge}/
  callcenter-lambda/<backbone>/{sft,lam<lambda>}/
  kappa/<task>/<backbone>/kappa{0.25,0.5,2,4}/
```

`<backbone>` is `moirai2` or `chronos2`. Each model directory contains
`config.json` and its weights. Kappa = 1 reuses `<task>/<backbone>/qge/`.
The lambda script expects `lam0.0625`, `lam0.125`, `lam0.25`, `lam0.5`, `lam1`,
`lam2`, `lam4`, and `lam8` directories, plus the SFT reference.

```bash
python repro/callcenter_table.py --checkpoints checkpoints
python repro/cloud_table.py --checkpoints checkpoints
python repro/generator_table.py --checkpoints checkpoints
python repro/callcenter_lambda.py --checkpoints checkpoints
python repro/kappa_table.py --checkpoints checkpoints
```

These commands evaluate Moirai 2.0 by default. Add
`--backbones moirai2 chronos2` to evaluate both backbones. Use `--pretrained-dir`
for local `moirai-2.0-R-small/` and `chronos-2/` backbone directories; otherwise,
the backbones are downloaded from Hugging Face. Use `--data` (task tables and
lambda) or `--data-root` (kappa) to change the prepared data location.

Task table scripts write `summary.json` and `per_window.parquet`; kappa writes
summaries only. Existing summaries are reused, so choose a fresh `--output`
directory when evaluating different weights. The lambda script writes
`pareto_callcenter.csv` and `per_window.parquet`. All scripts accept `--output`.

</details>

## Repository Structure

```text
darl/
  backbones/       Moirai 2.0 and Chronos-2 policy adapters
  tasks/           Decision systems, cost models, and task datasets
  kernel.py        QGE and quantile-induced sampling distributions
  objective.py     Group-relative advantages and policy-gradient loss
  train.py         Training and validation-based checkpoint selection
  evaluate.py      Decision-cost evaluation and operational diagnostics
configs/           Task and backbone configurations
scripts/           Data preparation
repro/             Paper table and ablation evaluation
tests/             Unit tests
```

For development, install `python -m pip install -e '.[dev]'` and run
`python -m pytest`. Unit tests require neither task datasets nor a GPU.

## License & Responsible Use

The code is released under the [Apache License 2.0](LICENSE.txt).
Third-party code, weights, and datasets retain their own licenses.
Moirai 2.0 pretrained weights are licensed under
[CC BY-NC 4.0](https://huggingface.co/Salesforce/moirai-2.0-R-small);
Chronos-2 pretrained weights use
[Apache 2.0](https://huggingface.co/amazon/chronos-2).
Datasets are not redistributed here and remain subject to their source terms.

This release is for research purposes. See [AI_ETHICS.md](AI_ETHICS.md) before
using the code or trained models in a downstream application, and
[CONTRIBUTING.md](CONTRIBUTING.md) to contribute.

## Citation

If you use DARL in your research, please cite:

```bibtex
@article{bao2026decisionaligned,
  title={Decision-Aligned Reinforcement Learning for Time-Series Foundation Models},
  author={Bao, Yifan and Liew, Jun Hao and Ang, Yihao and Tung, Anthony K. H. and Liu, Xu and Aksu, Taha and Yan, Hanshu and Sahoo, Doyen and Savarese, Silvio and Li, Junnan},
  journal={arXiv preprint arXiv:2612.03928},
  year={2026},
  url={https://arxiv.org/abs/2612.03928}
}
```

<details>
<summary><strong>Moirai 2.0 backbone citation</strong></summary>

```bibtex
@article{liu2025moirai2,
  title={{Moirai 2.0}: When Less Is More for Time Series Forecasting},
  author={Liu, Chenghao and Aksu, Taha and Liu, Juncheng and Liu, Xu and Yan, Hanshu and Pham, Quang and Savarese, Silvio and Sahoo, Doyen and Xiong, Caiming and Li, Junnan},
  journal={arXiv preprint arXiv:2511.11698},
  year={2025}
}
```

</details>
