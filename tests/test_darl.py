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

"""Unit tests of the DARL samplers, objective and decision layers.

python -m pytest tests
"""

import math

import numpy as np
import torch

from darl.kernel import PiecewiseLinearDistribution, TwoPieceNormalKernel, make_sampler
from darl.objective import advantages, leave_one_out
from darl.tasks.callcenter import StaffingRule
from darl.tasks.cloud import Catalog
from darl.tasks.generator import Commitment

LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _quantiles(center, below, above):
    """A quantile vector with the given q50 and q50-q10 / q90-q50 spreads."""
    q = torch.linspace(-1, 1, 9)
    return torch.where(q < 0, center + q * below, center + q * above)


def test_kernel_mass_split_and_normalization():
    kernel = TwoPieceNormalKernel(LEVELS, min_absolute_width=1e-6, min_relative_width=0.0)
    frozen = _quantiles(10.0, 1.0, 3.0).expand(200_000, 9)
    params = kernel.parameters(frozen.clone(), frozen)
    values, log_prob = kernel.sample(params, torch.Generator().manual_seed(0))
    expected = params.lower[0] / (params.lower[0] + params.upper[0])
    assert abs((values < 10.0).float().mean() - expected) < 0.005
    assert torch.allclose(log_prob, kernel.log_prob(params, values), atol=1e-5)
    grid = torch.linspace(-20, 60, 400_001, dtype=torch.float64)
    one = kernel.parameters(frozen[:1].expand(len(grid), 9), frozen[:1].expand(len(grid), 9))
    density = kernel.log_prob(one, grid).double().exp()
    assert abs(float(density.sum() * (grid[1] - grid[0])) - 1) < 1e-4


def test_kernel_moves_only_the_center():
    kernel = TwoPieceNormalKernel(LEVELS)
    quantiles = _quantiles(5.0, 1.0, 2.0).requires_grad_(True)
    kernel.log_prob(
        kernel.parameters(quantiles, _quantiles(5.0, 1.0, 2.0)), torch.tensor(6.0)
    ).backward()
    nonzero = torch.nonzero(quantiles.grad).flatten()
    assert nonzero.tolist() == [LEVELS.index(0.5)]


def test_leave_one_out_advantage():
    rewards = torch.tensor([[1.0, 2.0, 6.0], [3.0, 3.0, 3.0]])
    adv = leave_one_out(rewards)
    expected = torch.tensor([[1 - 4.0, 2 - 3.5, 6 - 1.5], [0.0, 0.0, 0.0]])
    assert torch.allclose(adv, expected)
    step = torch.tensor([[[1.0, 2.0], [0.0, 4.0]]])
    rtg = advantages(step.sum(-1), step, "return_to_go")
    assert torch.allclose(rtg, leave_one_out(-step.flip(-1).cumsum(-1).flip(-1)))


def test_std_normalized_advantage():
    rewards = torch.tensor([[1.0, 2.0, 6.0], [3.0, 3.0, 3.0]])
    adv = leave_one_out(rewards, normalization="std")
    centered = rewards[0] - rewards[0].mean()
    assert torch.allclose(adv[0], centered / rewards[0].std(correction=0))
    assert torch.equal(adv[1], torch.zeros(3))
    # scaling the costs does not change std-normalized advantages, unlike leave-one-out ones
    assert torch.allclose(advantages(-10 * rewards, None, "outcome", normalization="std"), adv)
    step = torch.tensor([[[1.0, 2.0], [0.0, 4.0], [3.0, 1.0]]])
    rtg = advantages(step.sum(-1), step, "return_to_go", normalization="std")
    returns = -step.flip(-1).cumsum(-1).flip(-1)
    expected = (returns - returns.mean(1, keepdim=True)) / returns.std(
        1, correction=0, keepdim=True
    )
    assert torch.allclose(rtg, expected)  # standardized per time step
    import pytest

    with pytest.raises(ValueError):
        leave_one_out(rewards, normalization="mad")


def test_pl_distribution_matches_its_quantiles():
    pl = PiecewiseLinearDistribution(LEVELS, min_absolute_width=1e-6, min_relative_width=0.0)
    quantiles = _quantiles(10.0, 1.0, 3.0)
    params = pl.parameters(quantiles.expand(400_000, 9))
    values, log_prob = pl.sample(params, torch.Generator().manual_seed(0))
    assert torch.allclose(log_prob, pl.log_prob(params, values), atol=1e-4)
    empirical = torch.quantile(values[:200_000], torch.tensor(LEVELS))
    assert torch.allclose(empirical, quantiles, atol=0.03)
    low, high, n = -40.0, 80.0, 1_200_001
    grid = torch.linspace(low, high, n)
    density = pl.log_prob(pl.parameters(quantiles.expand(n, 9)), grid).double().exp()
    assert abs(float(density.sum()) * (high - low) / (n - 1) - 1) < 1e-3


def test_pl_gradient_reaches_every_quantile_near_the_sample():
    pl = PiecewiseLinearDistribution(LEVELS)
    quantiles = _quantiles(5.0, 1.0, 2.0).requires_grad_(True)
    value = torch.tensor(5.0 + 0.5 * 2.0 / 4)  # between q55-ish neighbours: inside (q50, q60)
    pl.log_prob(pl.parameters(quantiles), value).backward()
    assert torch.nonzero(quantiles.grad).flatten().tolist() == [
        LEVELS.index(0.5),
        LEVELS.index(0.6),
    ]
    tail = _quantiles(5.0, 1.0, 2.0).requires_grad_(True)
    pl.log_prob(
        pl.parameters(tail), torch.tensor(20.0)
    ).backward()  # upper tail: the two outermost quantiles
    assert torch.nonzero(tail.grad).flatten().tolist() == [7, 8]


def test_make_sampler():
    assert (
        isinstance(make_sampler(LEVELS), TwoPieceNormalKernel)
        and TwoPieceNormalKernel.uses_reference
    )
    pl = make_sampler(LEVELS, "pl", {"min_absolute_width": 0.01})
    assert isinstance(pl, PiecewiseLinearDistribution) and not pl.uses_reference
    import pytest

    with pytest.raises(ValueError):
        make_sampler(LEVELS, "gaussian")


def test_erlang_staffing_meets_target():
    rule = StaffingRule()
    previous = 0
    for calls in (1, 5, 20, 80, 300):
        agents = rule.agents(calls, 4.0)
        assert agents >= previous
        assert rule.service_level(calls, 4.0, agents) >= rule.target_service_level
        previous = agents


def test_generator_perfect_information_is_optimal():
    rng = np.random.default_rng(0)
    layer = Commitment()
    actual = rng.gamma(2.0, 1.0, size=(50, 48))
    capacity = np.full(50, 2.0)
    perfect = layer.realize(*layer.plan(actual, capacity), actual, capacity)["cost"]
    for scale in (0.8, 1.0 + 1e-3, 1.3):
        other = layer.realize(*layer.plan(actual * scale, capacity), actual, capacity)["cost"]
        assert (perfect <= other + 1e-9).all()


def test_catalog_perfect_information_is_optimal():
    torch.manual_seed(0)
    catalog = Catalog()
    vms, horizon = 6, 48
    origin = torch.tensor([[4.0, 4 * 2600.0, 16 * 1024.0**2]] * vms, dtype=torch.float64)
    actual = torch.rand(vms, 2, horizon) * torch.tensor([3 * 2600.0, 8 * 1024.0**2]).view(1, 2, 1)
    observed = torch.ones_like(actual, dtype=torch.bool)
    paths = torch.stack([actual, actual * 0.5, actual * 1.5], dim=2)
    cost = catalog(paths, actual, observed, origin, 300).cost
    assert (cost[:, 0:1] <= cost[:, 1:] + 1e-6).all()
    assert math.isclose(
        float(catalog.reference_price(np.array([1.0]), np.array([4 * 1024.0**2]))[0]), 0.0335
    )


def _tiny_moirai2_policy(tmp_path, sampler="qge"):
    """A randomly initialized two-layer uni2ts Moirai2Module saved and reloaded through the DARL loader."""
    import pytest

    pytest.importorskip("uni2ts")
    from uni2ts.model.moirai2 import Moirai2Module

    from darl.backbones.moirai2 import Moirai2Policy, load_moirai2, save_moirai2

    torch.manual_seed(0)
    module = Moirai2Module(
        d_model=64,
        d_ff=128,  # one attention head (d_model // 64)
        num_layers=2,
        patch_size=16,
        max_seq_len=64,
        attn_dropout_p=0.0,
        dropout_p=0.0,
        num_predict_token=4,
        quantile_levels=LEVELS,
    )
    save_moirai2(module, tmp_path)
    reloaded = load_moirai2(tmp_path, "cpu")
    for (name, a), b in zip(
        module.state_dict().items(), reloaded.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b), name
    kernel = {"temperature": 1.0} if sampler == "qge" else None
    return Moirai2Policy(
        reloaded, context_length=200, sampler=sampler, kernel=kernel, trainable=True
    )


import pytest  # noqa: E402


@pytest.mark.parametrize("sampler", ["qge", "pl"])
def test_moirai2_rollout_and_replay_agree(tmp_path, sampler):
    policy = _tiny_moirai2_policy(tmp_path, sampler)
    assert (policy.reference is None) == (sampler == "pl")
    contexts = torch.randn(3, 300).cumsum(-1) + 50
    contexts[0, :40] = float("nan")
    horizon = 100  # two autoregressive blocks, the second one partial
    prepared = policy.prepare(contexts, horizon)

    drawn = []
    sample = policy.kernel.sample

    def recording_sample(params, generator=None):
        values, log_prob = sample(params, generator)
        drawn.append(log_prob)
        return values, log_prob

    policy.kernel.sample = recording_sample
    paths = policy.rollout(prepared, group=4, generator=torch.Generator().manual_seed(0))
    assert paths.shape == (3, 4, horizon) and torch.isfinite(paths).all()
    sampled = torch.cat(drawn, dim=1).flatten(1)[:, :horizon].reshape(3, 4, horizon)
    replayed = policy.log_prob(prepared, paths)
    if sampler == "qge":
        assert torch.allclose(replayed, sampled, atol=1e-4)
    else:
        # The PL density jumps at every quantile: a sample that rounds onto an interval boundary can be
        # replayed in the neighbouring interval (rare; this untrained model has many floor-held intervals).
        assert ((replayed - sampled).abs() > 1e-3).float().mean() < 0.01


def test_moirai2_generated_values_do_not_change_scaling(tmp_path):
    policy = _tiny_moirai2_policy(tmp_path)
    prepared = policy.prepare(torch.randn(2, 300) + 10, 64)
    first = policy._predict(policy.model, prepared.tensors)[:, prepared.context_tokens - 1]
    shifted = dict(prepared.tensors)
    shifted["target"] = shifted["target"].clone()
    shifted["target"][:, prepared.context_tokens :] = 1e6
    again = policy._predict(policy.model, shifted)[:, prepared.context_tokens - 1]
    assert torch.allclose(first, again)
