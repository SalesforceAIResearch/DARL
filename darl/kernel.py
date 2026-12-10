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

"""Sampling distributions built from the forecaster's quantiles.

Two samplers share one interface (``parameters``, ``sample``, ``log_prob``,
``center``), selected by ``darl.sampler``:

* ``qge`` (default): ``TwoPieceNormalKernel``, below.
* ``pl``: ``PiecewiseLinearDistribution``, the predictive distribution the
  forecaster's own quantiles induce (piecewise-linear inverse CDF with
  exponential tails). Every quantile is trainable, so the update can reshape
  the spread as well as move it; no frozen reference is used.

QGE kernel
----------
The decision path is the forecaster's trainable center quantile ``q_tau_D``
(``tau_D = 0.5``). Exploration draws each coordinate from a two-piece normal
centered on that path,

    p(y) = sqrt(2 / pi) / (a + b) * exp(-(y - c)^2 / (2 s(y)^2)),
    s(y) = a for y < c, b otherwise,

whose side scales come from the *frozen* pretrained quantiles evaluated on the
same inputs,

    a = kappa * (q0_50 - q0_10) / (z(0.5) - z(0.1)),
    b = kappa * (q0_90 - q0_50) / (z(0.9) - z(0.5)).

The density is continuous in ``c`` at ``y = c``, so the score function of the
center is an unbiased gradient of the expected decision cost for any measurable
cost; the widths do not depend on the trainable weights. The center is read
from the raw head and never re-sorted, so training moves exactly the path that
is deployed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import torch

_LOG_HALF_NORMAL = 0.5 * math.log(2.0 / math.pi)


@dataclass(frozen=True)
class KernelParameters:
    center: torch.Tensor  # c, carries the gradient
    lower: torch.Tensor  # a, detached
    upper: torch.Tensor  # b, detached


def _index(levels: Sequence[float], level: float) -> int:
    for i, value in enumerate(levels):
        if abs(value - level) <= 1e-9:
            return i
    raise ValueError(f"Quantile level {level} is not among the model's levels {tuple(levels)}")


class TwoPieceNormalKernel:
    """Two-piece normal around the decision path, widths frozen from the pretrained model (the ``qge`` sampler)."""

    uses_reference = True  # widths come from the frozen pretrained copy

    def __init__(
        self,
        quantile_levels: Sequence[float],
        *,
        temperature: float = 1.0,
        center_level: float = 0.5,
        lower_level: float = 0.1,
        upper_level: float = 0.9,
        min_relative_width: float = 1e-3,
        min_absolute_width: float = 1e-2,
    ) -> None:
        levels = tuple(float(q) for q in quantile_levels)
        if not (math.isfinite(temperature) and temperature > 0):
            raise ValueError("temperature (kappa) must be positive")
        if not lower_level < center_level < upper_level:
            raise ValueError("Require lower_level < center_level < upper_level")
        self.quantile_levels = levels
        self.temperature = float(temperature)
        self.min_relative_width = float(min_relative_width)
        self.min_absolute_width = float(min_absolute_width)
        self.center_index = _index(levels, center_level)
        self.lower_index = _index(levels, lower_level)
        self.upper_index = _index(levels, upper_level)
        z = NormalDist().inv_cdf
        self.lower_divisor = z(center_level) - z(lower_level)
        self.upper_divisor = z(upper_level) - z(center_level)

    def parameters(
        self, quantiles: torch.Tensor, frozen_quantiles: torch.Tensor
    ) -> KernelParameters:
        """Kernel parameters for every coordinate; both inputs are ``(..., num_quantiles)``."""
        if quantiles.shape != frozen_quantiles.shape or quantiles.shape[-1] != len(
            self.quantile_levels
        ):
            raise ValueError(
                f"Quantile shapes {tuple(quantiles.shape)} / {tuple(frozen_quantiles.shape)} do not match"
            )
        center = quantiles.float()[..., self.center_index]
        frozen = frozen_quantiles.detach().float()
        frozen_center = frozen[..., self.center_index]
        lower = (frozen_center - frozen[..., self.lower_index]) / self.lower_divisor
        upper = (frozen[..., self.upper_index] - frozen_center) / self.upper_divisor
        # Width floor: relative to the frozen center, never below two float32
        # ULPs at that magnitude (some targets are in the hundreds of millions).
        magnitude = frozen_center.abs().clamp_min(1.0)
        resolution = 2.0 * (
            torch.nextafter(magnitude, torch.full_like(magnitude, math.inf)) - magnitude
        )
        floor = torch.maximum(
            self.min_absolute_width + self.min_relative_width * frozen_center.abs(), resolution
        )
        return KernelParameters(
            center=center,
            lower=self.temperature * torch.maximum(lower, floor),
            upper=self.temperature * torch.maximum(upper, floor),
        )

    @staticmethod
    def log_prob(params: KernelParameters, values: torch.Tensor) -> torch.Tensor:
        deviation = values.float() - params.center
        sigma = torch.where(deviation < 0, params.lower, params.upper)
        return (
            _LOG_HALF_NORMAL
            - torch.log(params.lower + params.upper)
            - 0.5 * (deviation / sigma).square()
        )

    @staticmethod
    @torch.no_grad()
    def sample(
        params: KernelParameters, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw one value per coordinate; returns ``(values, log_prob)``."""
        shape, device = params.center.shape, params.center.device
        magnitude = torch.randn(
            shape, device=device, dtype=torch.float32, generator=generator
        ).abs()
        side = torch.rand(shape, device=device, dtype=torch.float32, generator=generator)
        below = side * (params.lower + params.upper) < params.lower
        values = torch.where(
            below,
            params.center - params.lower * magnitude,
            params.center + params.upper * magnitude,
        )
        log_prob = (
            _LOG_HALF_NORMAL - torch.log(params.lower + params.upper) - 0.5 * magnitude.square()
        )
        return values, log_prob

    def center(self, quantiles: torch.Tensor) -> torch.Tensor:
        """The deployed decision path: the raw center-quantile head."""
        return quantiles.float()[..., self.center_index]


@dataclass(frozen=True)
class QuantileParameters:
    values: torch.Tensor  # (..., num_quantiles), sorted and width-floored; carries the gradient


class PiecewiseLinearDistribution:
    """Distribution induced by the forecaster's quantiles (the ``pl`` sampler).

    Interior quantiles are joined linearly in probability space, so the density
    is constant between adjacent quantiles; below the lowest and above the
    highest quantile, exponential tails continue the slope of the outermost
    interval. Quantiles are sorted and every interval is held at least
    ``min_absolute_width + min_relative_width * (q_max - q_min)`` wide (and two
    float32 ULPs at the quantiles' magnitude), so the density stays finite.
    """

    uses_reference = False  # no frozen copy: every quantile is the policy's own

    def __init__(
        self,
        quantile_levels: Sequence[float],
        *,
        min_relative_width: float = 1e-3,
        min_absolute_width: float = 1e-2,
        center_level: float = 0.5,
    ) -> None:
        levels = tuple(float(q) for q in quantile_levels)
        if (
            len(levels) < 2
            or any(not 0 < q < 1 for q in levels)
            or any(a >= b for a, b in zip(levels, levels[1:], strict=False))
        ):
            raise ValueError("Quantile levels must be at least two, strictly increasing, in (0, 1)")
        if min_relative_width < 0 or min_absolute_width <= 0:
            raise ValueError("min_relative_width must be >= 0 and min_absolute_width > 0")
        self.quantile_levels = levels
        self.min_relative_width = float(min_relative_width)
        self.min_absolute_width = float(min_absolute_width)
        self.center_index = _index(levels, center_level)

    def _levels(self, reference: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.quantile_levels, device=reference.device, dtype=torch.float32)

    def parameters(
        self, quantiles: torch.Tensor, frozen_quantiles: torch.Tensor | None = None
    ) -> QuantileParameters:
        """Sorted, width-floored quantiles ``(..., num_quantiles)``; ``frozen_quantiles`` is ignored."""
        if quantiles.shape[-1] != len(self.quantile_levels):
            raise ValueError(
                f"Quantiles have width {quantiles.shape[-1]}, expected {len(self.quantile_levels)}"
            )
        ordered = quantiles.float().sort(dim=-1).values
        total = (ordered[..., -1:] - ordered[..., :1]).clamp_min(self.min_absolute_width)
        configured = self.min_absolute_width + self.min_relative_width * total
        magnitude = ordered.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
        resolution = 2.0 * (
            torch.nextafter(magnitude, torch.full_like(magnitude, math.inf)) - magnitude
        )
        widths = torch.maximum(
            ordered[..., 1:] - ordered[..., :-1], torch.maximum(configured, resolution)
        )
        return QuantileParameters(
            torch.cat([ordered[..., :1], ordered[..., :1] + widths.cumsum(dim=-1)], dim=-1)
        )

    @staticmethod
    def _gather(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        return values.gather(-1, index.unsqueeze(-1)).squeeze(-1)

    def _tails(self, q: torch.Tensor, levels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scales of the exponential tails, matching the slope of the outermost intervals."""
        left = levels[0] * (q[..., 1] - q[..., 0]) / (levels[1] - levels[0])
        right = (1.0 - levels[-1]) * (q[..., -1] - q[..., -2]) / (levels[-1] - levels[-2])
        return left, right

    def log_prob(self, params: QuantileParameters, values: torch.Tensor) -> torch.Tensor:
        q, values = params.values, values.float()
        if values.shape != q.shape[:-1]:
            raise ValueError(
                f"values have shape {tuple(values.shape)}, expected {tuple(q.shape[:-1])}"
            )
        levels = self._levels(q)
        left, right = self._tails(q, levels)
        interval = (
            torch.searchsorted(
                q.contiguous(), values.unsqueeze(-1).contiguous(), right=True
            ).squeeze(-1)
            - 1
        ).clamp(0, len(self.quantile_levels) - 2)
        central = torch.log(levels[interval + 1] - levels[interval]) - torch.log(
            self._gather(q, interval + 1) - self._gather(q, interval)
        )
        lower = torch.log(levels[0]) + (values - q[..., 0]) / left - torch.log(left)
        upper = torch.log1p(-levels[-1]) - (values - q[..., -1]) / right - torch.log(right)
        return torch.where(
            values < q[..., 0], lower, torch.where(values > q[..., -1], upper, central)
        )

    @torch.no_grad()
    def sample(
        self, params: QuantileParameters, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inverse-CDF draw of one value per coordinate; returns ``(values, log_prob)``."""
        q = params.values
        levels = self._levels(q)
        eps = torch.finfo(torch.float32).eps
        u = torch.rand(
            q.shape[:-1], device=q.device, dtype=torch.float32, generator=generator
        ).clamp(eps, 1 - eps)
        left, right = self._tails(q, levels)
        interval = (torch.searchsorted(levels, u.contiguous(), right=True) - 1).clamp(
            0, len(self.quantile_levels) - 2
        )
        q_left, q_right = self._gather(q, interval), self._gather(q, interval + 1)
        tau_left, tau_right = levels[interval], levels[interval + 1]
        central = q_left + (u - tau_left) / (tau_right - tau_left) * (q_right - q_left)
        lower = q[..., 0] + left * torch.log(u / levels[0])
        upper = q[..., -1] - right * torch.log((1 - u) / (1 - levels[-1]))
        below, above = u < levels[0], u > levels[-1]
        values = torch.where(below, lower, torch.where(above, upper, central))
        log_prob = torch.where(
            below,
            torch.log(u) - torch.log(left),
            torch.where(
                above,
                torch.log1p(-u) - torch.log(right),
                torch.log(tau_right - tau_left) - torch.log(q_right - q_left),
            ),
        )
        return values, log_prob

    def center(self, quantiles: torch.Tensor) -> torch.Tensor:
        """The deployed decision path: the raw center-quantile head."""
        return quantiles.float()[..., self.center_index]


SAMPLERS = {"qge": TwoPieceNormalKernel, "pl": PiecewiseLinearDistribution}


def make_sampler(
    quantile_levels: Sequence[float], sampler: str = "qge", options: dict | None = None
):
    """The sampling distribution named by ``darl.sampler`` with its options (``darl.kernel`` or ``darl.pl``)."""
    if sampler not in SAMPLERS:
        raise ValueError(f"darl.sampler must be one of {tuple(SAMPLERS)}, got {sampler!r}")
    return SAMPLERS[sampler](quantile_levels, **(options or {}))
