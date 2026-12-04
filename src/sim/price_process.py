"""Seeded mean-reverting jump-diffusion latent fair-value process."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class FairValueProcess:
    """Private latent fair-value process evolving on a deterministic discrete grid.

    The simulator pre-generates (and can deterministically extend) the path up to
    `episode_duration_ms + max_informed_horizon_ms` so that `InformedTrader` can query
    `future_fair_value(t_ms + horizon_ms)` without exposing future state to
    `MarketMaker` agents or `MarketDataEvent` snapshots.
    """

    def __init__(
        self,
        initial_price_ticks: int,
        tick_size: float,
        step_ms: int,
        sigma_per_sqrt_s: float,
        mean_reversion_kappa: float,
        jump_prob_per_s: float,
        jump_std_ticks: float,
        total_horizon_ms: int,
        rng: np.random.Generator,
    ) -> None:
        if tick_size <= 0.0:
            raise ValueError(f"tick_size must be positive, got {tick_size}")
        if step_ms <= 0:
            raise ValueError(f"step_ms must be positive, got {step_ms}")
        if initial_price_ticks <= 0:
            raise ValueError(f"initial_price_ticks must be positive, got {initial_price_ticks}")

        self.initial_price_ticks = int(initial_price_ticks)
        self.tick_size = float(tick_size)
        self.mean_price = self.initial_price_ticks * self.tick_size
        self.step_ms = int(step_ms)
        self.sigma_per_sqrt_s = float(sigma_per_sqrt_s)
        self.mean_reversion_kappa = float(mean_reversion_kappa)
        self.jump_prob_per_s = float(jump_prob_per_s)
        self.jump_std_ticks = float(jump_std_ticks)
        self._rng = rng

        dt_s = self.step_ms / 1000.0
        if self.mean_reversion_kappa > 0.0:
            self._exp_decay = math.exp(-self.mean_reversion_kappa * dt_s)
            var_factor = (1.0 - self._exp_decay * self._exp_decay) / (
                2.0 * self.mean_reversion_kappa
            )
            self._diff_std = self.sigma_per_sqrt_s * math.sqrt(max(0.0, var_factor))
        else:
            self._exp_decay = 1.0
            self._diff_std = self.sigma_per_sqrt_s * math.sqrt(dt_s)

        self._jump_lambda = max(0.0, self.jump_prob_per_s * dt_s)
        self._jump_std_usd = max(0.0, self.jump_std_ticks * self.tick_size)

        self._grid: list[float] = [self.mean_price]
        self._extend_to_ms(max(0, total_horizon_ms))

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        regime: str,
        rng: np.random.Generator,
        max_informed_horizon_ms: int | None = None,
    ) -> FairValueProcess:
        """Construct a `FairValueProcess` from unwrapped `assumptions.yaml` config."""
        mkt = config["market_structure"]
        sim_cfg = config["simulation_horizon"]
        regime_cfg = config["price_and_flow_regimes"][regime]

        ep_ms = int(sim_cfg["episode_duration_ms"])
        inf_horizon = int(regime_cfg.get("informed_horizon_ms", 0))
        extra_horizon = max(inf_horizon, max_informed_horizon_ms or 0)
        total_horizon_ms = ep_ms + extra_horizon + int(sim_cfg["fair_value_step_ms"])

        return cls(
            initial_price_ticks=int(mkt["initial_price_ticks"]),
            tick_size=float(mkt["tick_size"]),
            step_ms=int(sim_cfg["fair_value_step_ms"]),
            sigma_per_sqrt_s=float(regime_cfg["fair_value_sigma_per_sqrt_s"]),
            mean_reversion_kappa=float(regime_cfg["mean_reversion_kappa"]),
            jump_prob_per_s=float(regime_cfg["jump_prob_per_s"]),
            jump_std_ticks=float(regime_cfg["jump_std_ticks"]),
            total_horizon_ms=total_horizon_ms,
            rng=rng,
        )

    def _step_once(self) -> None:
        """Advance the OU jump-diffusion grid by one `step_ms` interval."""
        prev = self._grid[-1]
        next_val = self.mean_price + (prev - self.mean_price) * self._exp_decay
        if self._diff_std > 0.0:
            next_val += float(self._rng.normal(0.0, self._diff_std))
        if self._jump_lambda > 0.0 and self._jump_std_usd > 0.0:
            n_jumps = int(self._rng.poisson(self._jump_lambda))
            if n_jumps > 0:
                next_val += float(self._rng.normal(0.0, self._jump_std_usd * math.sqrt(n_jumps)))
        self._grid.append(max(self.tick_size, next_val))

    def _extend_to_ms(self, target_ms: int) -> None:
        """Ensure the pre-generated grid covers at least `target_ms`."""
        needed_idx = (target_ms // self.step_ms) + 1
        while len(self._grid) <= needed_idx:
            self._step_once()

    def fair_value_at(self, t_ms: int) -> float:
        """Return linearly interpolated latent fair value in USD at `t_ms`."""
        if t_ms < 0:
            raise ValueError(f"Timestamp t_ms must be non-negative, got {t_ms}")
        self._extend_to_ms(t_ms)
        idx = t_ms // self.step_ms
        rem = t_ms - idx * self.step_ms
        if rem == 0:
            return self._grid[idx]
        alpha = rem / self.step_ms
        return (1.0 - alpha) * self._grid[idx] + alpha * self._grid[idx + 1]

    def future_fair_value(self, target_t_ms: int) -> float:
        """Simulator-private accessor for `InformedTrader` horizon queries."""
        return self.fair_value_at(target_t_ms)

    def fair_ticks_at(self, t_ms: int) -> int:
        """Return nearest positive integer tick for latent fair value at `t_ms`."""
        return max(1, int(round(self.fair_value_at(t_ms) / self.tick_size)))
