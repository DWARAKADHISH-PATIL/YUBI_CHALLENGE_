"""Avellaneda-Stoikov (2008) optimal market-making strategy.

Model Summary & Assumptions (Avellaneda & Stoikov, 2008):
1. Exponential CARA utility over terminal wealth `W_T` with risk aversion `gamma`:
   `U(W_T) = -exp(-gamma * W_T)`.
2. Arithmetic Brownian mid-price `dS_t = sigma * dB_t` with constant volatility
   `sigma` (no jumps, no regime shifts, and martingale conditioned on fills).
3. Symmetric Poisson market-order arrival intensity `lambda(delta) = A * exp(-kappa * delta)`
   with constant decay parameter `kappa` and zero adverse selection.
4. Continuous trading up to horizon `tau = horizon_sec`:
   - Reservation price: `r = s - q * gamma * (sigma ** 2) * tau`
   - Optimal total spread:
     `delta = gamma * (sigma ** 2) * tau + (2.0 / gamma) * math.log(1.0 + gamma / kappa)`

Where These Assumptions Break in Adversarial Microstructure:
- Informed sniping violates the martingale mid-price conditioned on a fill: when
  short-horizon informed traders sweep stale quotes, fills occur disproportionately
  just before adverse fair-value moves (negative markouts).
- Jump-diffusion regimes violate constant `sigma`: discrete fair-value jumps and
  regime switches cause causal EWMA `sigma` to lag sudden volatility spikes.
- Constant `kappa` ignores time-varying order-flow toxicity and queue depletion.
"""

from __future__ import annotations

import math
from typing import Any

from src.agents._common import BaseQuotingAgent, _default_config, normalize_size
from src.sim.models import MarketDataEvent


class AvellanedaStoikovAgent(BaseQuotingAgent):
    """Avellaneda & Stoikov (2008) reservation-price and spread market maker.

    Uses a rolling causal EWMA of observable mid-price volatility `sigma` (in
    USD/sqrt(s)) sampled at `fair_value_step_ms` intervals, computing optimal
    quotes around the inventory-adjusted reservation price `r` with tick-scaled
    fill intensity decay `kappa_usd = kappa / tick_size`.
    """

    _STRATEGY_KEY = "avellaneda_stoikov"

    def __init__(
        self,
        agent_id: str,
        config: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        self._vol_last_mid_price: float | None = None
        self._vol_last_ts_ms: int | None = None
        self._sigma_var: float = 0.0
        self._vol_initialized: bool = False
        super().__init__(agent_id, config, overrides=overrides)

    def reset(self, seed: int, config: dict[str, Any]) -> None:
        """Reset episode state including causal EWMA volatility estimator."""
        super().reset(seed, config)
        self._vol_last_mid_price = None
        self._vol_last_ts_ms = None
        self._sigma_var = 0.0
        self._vol_initialized = False

    def _load_params(self, config: dict[str, Any]) -> None:
        super()._load_params(config)
        params = self._strategy_params(config)
        sim_horizon = config.get("simulation_horizon") or _default_config()["simulation_horizon"]
        self._gamma = float(params["gamma"])
        self._kappa = float(params["kappa"])
        self._horizon_sec = float(params["horizon_sec"])
        self._vol_ewma_alpha = float(params["vol_ewma_alpha"])
        self._min_half_spread_ticks = int(params["min_half_spread_ticks"])
        self._max_half_spread_ticks = int(params["max_half_spread_ticks"])
        self._vol_sample_ms = max(
            1, int(sim_horizon.get("timer_interval_ms", sim_horizon["fair_value_step_ms"]))
        )
        self._quote_size = normalize_size(
            int(params["quote_size"]),
            self._lot_size,
            self._min_order_size,
            self._max_order_size,
        )

    def _update_volatility(self, mid_ticks: float, timestamp_ms: int) -> None:
        """Update rolling causal EWMA mid-price variance in (USD^2 / s)."""
        mid_price = mid_ticks * self._tick_size
        if self._vol_last_mid_price is None or self._vol_last_ts_ms is None:
            self._vol_last_mid_price = mid_price
            self._vol_last_ts_ms = timestamp_ms
            return

        dt_ms = timestamp_ms - self._vol_last_ts_ms
        if dt_ms < self._vol_sample_ms:
            return

        dt_sec = dt_ms / 1000.0
        dm = mid_price - self._vol_last_mid_price
        inst_var = (dm * dm) / dt_sec
        if not self._vol_initialized:
            self._sigma_var = inst_var
            self._vol_initialized = True
        else:
            alpha = self._vol_ewma_alpha
            self._sigma_var = alpha * inst_var + (1.0 - alpha) * self._sigma_var

        self._vol_last_mid_price = mid_price
        self._vol_last_ts_ms = timestamp_ms

    def _update_market_state(self, event: MarketDataEvent) -> float | None:
        mid_ticks = super()._update_market_state(event)
        if mid_ticks is not None:
            self._update_volatility(mid_ticks, event.timestamp_ms)
        return mid_ticks

    def _compute_as_reservation_and_spread(
        self,
        mid_ticks: float,
    ) -> tuple[float, float, float]:
        """Compute A-S reservation price `r` and optimal spread `delta` in USD."""
        s_usd = mid_ticks * self._tick_size
        sigma = math.sqrt(max(0.0, self._sigma_var))
        tau = self._horizon_sec
        gamma = self._gamma
        kappa_usd = self._kappa / self._tick_size
        risk_term = gamma * (sigma**2) * tau
        r_usd = s_usd - self.inventory * risk_term
        delta_usd = risk_term + (2.0 / gamma) * math.log(1.0 + gamma / kappa_usd)
        return r_usd, delta_usd, sigma

    def _inventory_clipped_sizes(self, base_size: int) -> tuple[int, int]:
        """Clip target bid/ask sizes so neither side breaches max_inventory."""
        bid_size = normalize_size(
            min(base_size, self._max_inventory - self.inventory),
            self._lot_size,
            self._min_order_size,
            self._max_order_size,
        )
        ask_size = normalize_size(
            min(base_size, self._max_inventory + self.inventory),
            self._lot_size,
            self._min_order_size,
            self._max_order_size,
        )
        return bid_size, ask_size

    def _compute_target_quotes(
        self,
        event: MarketDataEvent,
        mid_ticks: float,
    ) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        if self._quote_size <= 0:
            return None, None

        r_usd, delta_usd, _ = self._compute_as_reservation_and_spread(mid_ticks)
        mid_round = round(mid_ticks)
        half_spread_ticks = max(
            self._min_half_spread_ticks,
            min(self._max_half_spread_ticks, round((0.5 * delta_usd) / self._tick_size)),
        )
        # Bound skew to at most half the spread so the unwinding side retains positive spread
        max_r_shift = max(1, half_spread_ticks // 2)
        r_ticks = max(
            mid_round - max_r_shift,
            min(mid_round + max_r_shift, round(r_usd / self._tick_size)),
        )

        bid_ticks = max(1, min(mid_round - self._min_half_spread_ticks, r_ticks - half_spread_ticks))
        ask_ticks = max(mid_round + self._min_half_spread_ticks, r_ticks + half_spread_ticks)
        if event.best_ask_ticks is not None and event.best_ask_ticks > 1:
            bid_ticks = min(bid_ticks, event.best_ask_ticks - 1)
        if event.best_bid_ticks is not None:
            ask_ticks = max(ask_ticks, event.best_bid_ticks + 1)
        ask_ticks = max(bid_ticks + 1, ask_ticks)

        bid_size, ask_size = self._inventory_clipped_sizes(self._quote_size)
        bid_target = (bid_ticks, bid_size) if bid_size > 0 else None
        ask_target = (ask_ticks, ask_size) if ask_size > 0 else None
        return bid_target, ask_target
