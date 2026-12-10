# DARL: Decision-Aligned Reinforcement Learning

Code for post-training quantile time-series foundation models (Moirai 2.0 and
Chronos-2) on the realized cost of a fixed downstream decision layer.

DARL samples forecast paths from a two-piece normal kernel centered on the
model's trainable q50 path, with widths frozen from the pretrained q10/q50/q90.
Each path is passed through the decision layer and charged on the realized
future. The forecaster is then updated with GRPO, one
gradient step per rollout and no KL term.

Useful links: 📄 [Paper](https://arxiv.org/abs/2612.03928), 🤗 [Checkpoints](TODO-HF-CHECKPOINTS-URL).

## Layout

```
darl/
  kernel.py          samplers: two-piece normal kernel (QGE; frozen widths, trainable center)
                     and the quantile-induced piecewise-linear distribution (PL)
  objective.py       group-relative advantages (leave-one-out or std-normalized;
                     outcome / return-to-go), REINFORCE loss
  train.py           DARL training loop with validation-based checkpoint selection
  evaluate.py        deterministic evaluation of quantile and shifted paths
  backbones/
    moirai2.py       Moirai 2.0 DARL policy (backbone: uni2ts Moirai2Module)
    chronos2.py      Chronos-2 DARL policy
  tasks/
    callcenter.py    Erlang-C staffing of six pooled call-center queues
    cloud.py         hourly instance-catalog allocation for Bitbrains VMs
    generator.py     generator commitment with advance procurement (GIFT-Eval Electricity)
configs/<task>/<backbone>.yaml   settings of the reported runs
scripts/             dataset preparation
repro/               scripts that reproduce the paper's tables and figures from the released checkpoints
tests/               unit tests (no data or GPU needed)
```

## Setup

Python 3.10 or later is required. Install from a checkout:

```bash
git clone https://github.com/SalesforceAIResearch/DARL.git
cd DARL
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

`uni2ts` (which provides the Moirai 2.0 backbone) requires `torch<2.5`, so
`transformers` (used by Chronos-2) is pinned below 5, which needs `torch>=2.6`.

Pretrained weights are downloaded from Hugging Face
(`Salesforce/moirai-2.0-R-small`, `amazon/chronos-2`); set `model.pretrained`
to a local directory to use a local copy.

## Data

Each task reads a prepared directory under `data/`.

### Call center: `data/callcenter`

Place two CSV files in one directory, then run:

```bash
python scripts/prepare_callcenter.py --source <dir> --output data/callcenter
```

| File | Values |
|---|---|
| `usbank_6cat_calls_15min_wide.csv` | calls arriving in each interval |
| `usbank_6cat_aht_15min_wide.csv` | average handle time, in seconds |

- **`interval`:** the interval start, as `YYYY-MM-DD HH:MM:SS`, on a gap-free
  15-minute grid that starts at midnight.
- **Queues:** one column per queue, with the same names and order in both files.
  The paper uses `Retail`, `Business`, `Premier`, `Telesales`, `Consumer_Loans`
  and `Online_Banking`.
- **Dates:** the grid must span `SPLITS` in `darl/tasks/callcenter.py`
  (2001-03-26 to 2003-10-26).
- **Missing values:** leave them empty. The script masks missing calls and fills
  invalid handle times.

```
interval,Retail,Business,Premier,Telesales,Consumer_Loans,Online_Banking
2001-03-26 00:00:00,26,3,3,0,0,0
```

### Generator: `data/generator`

Download GIFT-Eval (`Salesforce/GiftEval` on Hugging Face), then run:

```bash
python scripts/prepare_generator.py --source <gift-eval>/electricity/H --output data/generator
```

- **Source:** the directory with the `*.arrow` shards of `electricity/H`. Each
  record has an `item_id`, a `start` timestamp and an hourly `target`.
- **Dates:** `SPLITS` in `darl/tasks/generator.py` sets train to 2011 to 2013,
  validation to the first half of 2014 and test to the second half of 2014.

### Cloud: `data/cloud`

The data combines GIFT-Eval (usage) with the original GWA-T-12 Bitbrains traces
(provisioned capacity). With the same GIFT-Eval copy, run the following; it
downloads the traces itself:

```bash
python scripts/prepare_cloud.py --gift-eval <gift-eval> --traces <dir> --output data/cloud
```

- **Sources:** usage and forecast origins come from GIFT-Eval
  `bitbrains_fast_storage/5T` and `bitbrains_rnd/5T`. Provisioned capacity comes
  from the GWA-T-12 Bitbrains traces. The script downloads the two trace archives
  into `--traces` if they are missing and checks their SHA-256.
- **Splits:** test is GIFT-Eval's test period, validation the 720 steps (60 hours)
  before it, and train everything earlier. Validation and test forecast origins
  are GIFT-Eval's short-term (48-step) windows.

## Training

```bash
python -m darl.train --config configs/callcenter/moirai2.yaml --output runs/callcenter_moirai2
python -m darl.train --config configs/cloud/chronos2.yaml   --output runs/cloud_chronos2
```

Every `eval_interval` steps, the q50 decision cost on a fixed validation set is
recorded in `validation_history.jsonl`. The best checkpoint is kept as
`checkpoint-<step>/`, and `best_checkpoint.json` records it.

The sampler and the advantage are chosen independently under `darl:`, so any
combination can be trained with the same one-step REINFORCE update:

| Key | Values |
|---|---|
| `sampler` | `qge` (default): two-piece normal kernel around the q50 path, widths frozen from the pretrained model, options `darl.kernel`. `pl`: the distribution the model's own quantiles induce (piecewise-linear inverse CDF, exponential tails); every quantile is trained and no frozen copy is kept, options `darl.pl`. |
| `advantage_normalization` | `none` (default): leave-one-out, `K/(K-1) (r_k - mean r)`. `std`: `(r_k - mean r) / std r` (population standard deviation), as in GRPO. |

```bash
python -m darl.train --config configs/callcenter/moirai2.yaml --output runs/callcenter_moirai2_pl_std \
    --override darl.sampler=pl darl.advantage_normalization=std
```

## Evaluation

```bash
python -m darl.evaluate --config configs/cloud/chronos2.yaml --output results/cloud_chronos2 \
    --model base=amazon/chronos-2 --model darl=runs/cloud_chronos2/checkpoint-900
```

For every window, the evaluation charges each path the decision layer could
consume:
- the deployed q50 path, which is DARL's trained decision path;
- every quantile level;
- the shifted paths `q50 + k (q90 - q50)` for `k` from 0 to 3.

It writes two files:
- **`per_window.parquet`:** cost and operational diagnostics for every window and path.
- **`summary.json`:** for each model,
  - the test cost of q50;
  - `+ shift`, the single path with the lowest validation cost, evaluated on test;
  - the diagnostics of both;
  - the change against the first `--model`, with a paired 95% bootstrap interval.

Costs are averaged over windows within each queue, VM or customer, then over
those units.

## Reproducing the paper

The scripts in `repro/` score the released checkpoints and print the paper's
numbers. Each one evaluates the deployed q50 path on the test split;
Moirai 2.0 feeds its q50 back as context when the horizon exceeds one 64-step
block.

**1. Checkpoints.** Download the released Moirai 2.0 checkpoints from
[Hugging Face](TODO-HF-CHECKPOINTS-URL) into one folder:

```bash
hf download TODO-HF-REPO-ID --local-dir checkpoints
```

```
checkpoints/
  callcenter/<backbone>/{sft,pl,qge}/          call-center table
  cloud/<backbone>/{sft,pl,qge}/               cloud table
  generator/<backbone>/{sft,pl,qge}/           generator table
  callcenter-lambda/<backbone>/{sft,lam*}/     lambda trade-off
  kappa/<task>/<backbone>/kappa*/              kappa ablation
```

`<backbone>` is `moirai2`; each checkpoint folder holds `config.json` and the
weights.

Only the Moirai 2.0 checkpoints are released, so the scripts score `moirai2` by
default. To reproduce the Chronos-2 rows, train them yourself with
`configs/<task>/chronos2.yaml` (see [Training](#training)), copy the selected
checkpoints into the same layout under `chronos2/`, and pass
`--backbones moirai2 chronos2`.

**2. Data.** Prepare `data/callcenter`, `data/cloud` and `data/generator` as
described under [Data](#data).

**3. Run** from the repository root:

```bash
python repro/callcenter_table.py --checkpoints checkpoints
python repro/cloud_table.py      --checkpoints checkpoints
python repro/generator_table.py  --checkpoints checkpoints
python repro/callcenter_lambda.py --checkpoints checkpoints
python repro/kappa_table.py      --checkpoints checkpoints
```

| Script | Reproduces | Prints |
|---|---|---|
| `callcenter_table.py` | call-center results table | cost vs Base, missed service level, under- and overstaffed agent-hours per day |
| `cloud_table.py` | cloud results table | cost vs Base, overload and headroom shares |
| `generator_table.py` | generator results table | cost vs Base, balancing and resale shares of demand, starts per day |
| `callcenter_lambda.py` | penalty-weight trade-off figure | labor and service cost of Base, SFT and QGE retrained at each lambda |
| `kappa_table.py` | kappa ablation table | cost change vs Base for kappa in {0.25, 0.5, 1, 2, 4}, all tasks |

Every script also takes `--backbones` (default `moirai2`), `--pretrained-dir` (a folder with local copies of
`moirai-2.0-R-small/` and `chronos-2/`; without it the pretrained models are
downloaded from Hugging Face), `--data` or `--data-root`, and `--output`
(default `results/repro_<name>/`). The table scripts write `summary.json` per
task and backbone, plus per-window costs in `per_window.parquet` (`kappa_table.py`:
summaries only); a finished summary is reused on the next run, so delete it to
score again. `callcenter_lambda.py` writes `pareto_callcenter.csv`, the points of
the trade-off figure, and `per_window.parquet`.

## License

The code in this repository is released under the [Apache License 2.0](LICENSE.txt).

The released DARL checkpoints are fine-tuned from
[Moirai 2.0](https://huggingface.co/Salesforce/moirai-2.0-R-small) and, like it, are
released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for
non-commercial research use.

Third-party components keep their own licenses:

- `uni2ts` (Moirai 2.0 code) and `chronos-forecasting` (Chronos-2 code): Apache-2.0.
- Pretrained weights downloaded at run time: `Salesforce/moirai-2.0-R-small`
  (CC BY-NC 4.0) and `amazon/chronos-2` (Apache-2.0).
- Datasets are not redistributed here. GIFT-Eval, the GWA-T-12 Bitbrains traces and the
  call-center data are subject to their original terms; see their sources.

## Ethical considerations

This release is for research purposes only. See [AI_ETHICS.md](AI_ETHICS.md) before
using the code or checkpoints in a downstream application.

## Citation

If you find DARL useful, please cite our paper:

```bibtex
@article{bao2026decisionaligned,
  title={Decision-Aligned Reinforcement Learning for Time-Series Foundation Models},
  author={Bao, Yifan and Liew, Jun Hao and Ang, Yihao and Tung, Anthony K. H. and Liu, Xu and Aksu, Taha and Yan, Hanshu and Sahoo, Doyen and Savarese, Silvio and Li, Junnan},
  journal={arXiv preprint arXiv:2612.03928},
  year={2026},
  url={https://arxiv.org/abs/2612.03928}
}
```

The released checkpoints are built on Moirai 2.0; please also cite:

```bibtex
@article{liu2025moirai2,
  title={{Moirai 2.0}: When Less Is More for Time Series Forecasting},
  author={Liu, Chenghao and Aksu, Taha and Liu, Juncheng and Liu, Xu and Yan, Hanshu and Pham, Quang and Savarese, Silvio and Sahoo, Doyen and Xiong, Caiming and Li, Junnan},
  journal={arXiv preprint arXiv:2511.11698},
  year={2025}
}
```
