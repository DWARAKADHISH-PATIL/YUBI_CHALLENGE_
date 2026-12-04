"""Toxicity-aware Avellaneda-Stoikov market maker using causal VPIN + OFI."""

from __future__ import annotations

from collections import deque
from typing import Any

from src.agents.avellaneda_stoikov import AvellanedaStoikovAgent
from src.sim.models import MarketDataEvent


class ToxicityAwareAgent(AvellanedaStoikovAgent):
    """Extends Avellaneda-Stoikov with strictly causal VPIN + OFI toxicity defense.

    Maintains:
    - Volume-synchronized probability of informed trading (VPIN) over rolling
      buckets of `vpin_bucket_volume` shares across `vpin_window_buckets` using
      observed trade side (or tick rule when trade side is absent).
    - EWMA order-flow imbalance (OFI) from top-of-book depth changes.

    Combines VPIN and |OFI| into a bounded signal `Phi_t in [0.0, 1.0]` stored on
    `self.last_toxicity_signal`. When `Phi_t > toxicity_threshold`, the agent
    widens its spread smoothly up to `toxicity_spread_multiplier`, scales down
    quote size toward `toxicity_size_scale_min`, and skews its reservation price
    and side half-spreads away from the detected toxic flow direction.
    """

    _STRATEGY_KEY = "toxicity_aware"

    def __init__(
        self,
        agent_id: str,
        config: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
        self._completed_buckets: deque[tuple[int, int]] = deque()
        self._cur_buy_vol: int = 0
        self._cur_sell_vol: int = 0
        self._cur_bucket_vol: int = 0
        self._prev_trade_price_ticks: int | None = None
        self._last_trade_sign: int = 1
        self._prev_best_bid: tuple[int, int] | None = None
        self._prev_best_ask: tuple[int, int] | None = None
        self._ofi_ewma: float = 0.0
        self._vpin: float = 0.0
        self._vpin_signed: float = 0.0
        self._phi_smoothed: float = 0.0
        super().__init__(agent_id, config, overrides=overrides)
        self._completed_buckets = deque(maxlen=self._vpin_window_buckets)

    def reset(self, seed: int, config: dict[str, Any]) -> None:
        """Reset A-S estimators along with causal VPIN buckets and OFI state."""
        super().reset(seed, config)
        self._completed_buckets = deque(maxlen=self._vpin_window_buckets)
        self._cur_buy_vol = 0
        self._cur_sell_vol = 0
        self._cur_bucket_vol = 0
        self._prev_trade_price_ticks = None
        self._last_trade_sign = 1
        self._prev_best_bid = None
        self._prev_best_ask = None
        self._ofi_ewma = 0.0
        self._vpin = 0.0
        self._vpin_signed = 0.0
        self._phi_smoothed = 0.0

    def _load_params(self, config: dict[str, Any]) -> None:
        super()._load_params(config)
        params = self._strategy_params(config)
        self._vpin_bucket_volume = max(1, int(params["vpin_bucket_volume"]))
        self._vpin_window_buckets = max(1, int(params["vpin_window_buckets"]))
        self._ofi_ewma_alpha = float(params["ofi_ewma_alpha"])
        self._ofi_gain = float(params.get("ofi_gain", 3.0))
        self._vpin_weight = float(params.get("vpin_weight", 0.50))
        self._phi_attack_alpha = float(params.get("phi_attack_alpha", 0.35))
        self._phi_decay_alpha = float(params.get("phi_decay_alpha", 0.04))
        self._asym_spread_weight = float(params.get("asym_spread_weight", 0.60))
        self._asym_size_weight = float(params.get("asym_size_weight", 0.50))
        self._toxicity_threshold = float(params["toxicity_threshold"])
        self._toxicity_spread_multiplier = float(params["toxicity_spread_multiplier"])
        self._toxicity_size_scale_min = float(params["toxicity_size_scale_min"])

    def set_toxicity_threshold(self, threshold: float) -> None:
        """Update `toxicity_threshold` (e.g. after calibration on train_seeds)."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"toxicity_threshold must be in [0.0, 1.0], got {threshold}")
        val = float(threshold)
        self._toxicity_threshold = val
        self._overrides["toxicity_threshold"] = val

    def _infer_trade_sign(self, event: MarketDataEvent, mid_ticks: float | None) -> int:
        """Classify observed trade direction using side or causal tick rule."""
        if event.last_trade_side == "BUY":
            self._last_trade_sign = 1
        elif event.last_trade_side == "SELL":
            self._last_trade_sign = -1
        elif event.last_trade_price_ticks is not None:
            px = event.last_trade_price_ticks
            if self._prev_trade_price_ticks is not None:
                if px > self._prev_trade_price_ticks:
                    self._last_trade_sign = 1
                elif px < self._prev_trade_price_ticks:
                    self._last_trade_sign = -1
            elif mid_ticks is not None:
                self._last_trade_sign = 1 if px >= mid_ticks else -1
        if event.last_trade_price_ticks is not None:
            self._prev_trade_price_ticks = event.last_trade_price_ticks
        return self._last_trade_sign

    def _update_vpin(self, event: MarketDataEvent, mid_ticks: float | None) -> None:
        """Ingest an observed TRADE into fixed-volume VPIN buckets."""
        if event.event_type != "TRADE" or not event.last_trade_size:
            return
        sign = self._infer_trade_sign(event, mid_ticks)
        rem = int(event.last_trade_size)
        bucket_vol = self._vpin_bucket_volume

        while rem > 0:
            space = bucket_vol - self._cur_bucket_vol
            take = min(rem, space)
            if sign > 0:
                self._cur_buy_vol += take
            else:
                self._cur_sell_vol += take
            self._cur_bucket_vol += take
            rem -= take

            if self._cur_bucket_vol >= bucket_vol:
                self._completed_buckets.append((self._cur_buy_vol, self._cur_sell_vol))
                self._cur_buy_vol = 0
                self._cur_sell_vol = 0
                self._cur_bucket_vol = 0

        if self._completed_buckets:
            total_vol = len(self._completed_buckets) * bucket_vol
            abs_imbalance = sum(abs(b - s) for b, s in self._completed_buckets)
            signed_imbalance = sum(b - s for b, s in self._completed_buckets)
            self._vpin = max(0.0, min(1.0, abs_imbalance / total_vol))
            self._vpin_signed = max(-1.0, min(1.0, signed_imbalance / total_vol))
        elif self._cur_bucket_vol > 0:
            self._vpin = max(
                0.0, min(1.0, abs(self._cur_buy_vol - self._cur_sell_vol) / bucket_vol)
            )
            self._vpin_signed = max(
                -1.0, min(1.0, (self._cur_buy_vol - self._cur_sell_vol) / bucket_vol)
            )

    def _update_ofi(self, event: MarketDataEvent) -> None:
        """Update normalized EWMA order-flow imbalance from top-of-book changes."""
        cur_bid = (event.bids[0].price_ticks, event.bids[0].total_size) if event.bids else None
        cur_ask = (event.asks[0].price_ticks, event.asks[0].total_size) if event.asks else None

        if self._prev_best_bid is None and self._prev_best_ask is None:
            self._prev_best_bid = cur_bid
            self._prev_best_ask = cur_ask
            return

        ofi_bid = 0
        if cur_bid is not None and self._prev_best_bid is not None:
            pb, qb = cur_bid
            pb_prev, qb_prev = self._prev_best_bid
            if pb > pb_prev:
                ofi_bid = qb
            elif pb == pb_prev:
                ofi_bid = qb - qb_prev
            else:
                ofi_bid = -qb_prev
        elif cur_bid is not None:
            ofi_bid = cur_bid[1]
        elif self._prev_best_bid is not None:
            ofi_bid = -self._prev_best_bid[1]

        ofi_ask = 0
        if cur_ask is not None and self._prev_best_ask is not None:
            pa, qa = cur_ask
            pa_prev, qa_prev = self._prev_best_ask
            if pa < pa_prev:
                ofi_ask = qa
            elif pa == pa_prev:
                ofi_ask = qa - qa_prev
            else:
                ofi_ask = -qa_prev
        elif cur_ask is not None:
            ofi_ask = cur_ask[1]
        elif self._prev_best_ask is not None:
            ofi_ask = -self._prev_best_ask[1]

        qb_now = cur_bid[1] if cur_bid is not None else 0
        qb_old = self._prev_best_bid[1] if self._prev_best_bid is not None else 0
        qa_now = cur_ask[1] if cur_ask is not None else 0
        qa_old = self._prev_best_ask[1] if self._prev_best_ask is not None else 0

        if ofi_bid != 0 or ofi_ask != 0:
            denom = max(1.0, 0.25 * (qb_now + qb_old + qa_now + qa_old))
            ofi_norm = max(-1.0, min(1.0, (ofi_bid - ofi_ask) / denom))
            alpha = self._ofi_ewma_alpha
            self._ofi_ewma = max(-1.0, min(1.0, alpha * ofi_norm + (1.0 - alpha) * self._ofi_ewma))

        self._prev_best_bid = cur_bid
        self._prev_best_ask = cur_ask

    def _update_market_state(self, event: MarketDataEvent) -> float | None:
        mid_ticks = super()._update_market_state(event)
        self._update_vpin(event, mid_ticks)
        self._update_ofi(event)
        scaled_ofi = min(1.0, self._ofi_gain * abs(self._ofi_ewma))
        w_v = self._vpin_weight
        raw_phi = max(0.0, min(1.0, w_v * self._vpin + (1.0 - w_v) * scaled_ofi))
        # Fast-attack, slow-decay causal envelope prevents premature spread collapse mid-burst
        rate = self._phi_attack_alpha if raw_phi >= self._phi_smoothed else self._phi_decay_alpha
        self._phi_smoothed = max(
            0.0, min(1.0, rate * raw_phi + (1.0 - rate) * self._phi_smoothed)
        )
        self.last_toxicity_signal = self._phi_smoothed
        return mid_ticks

    def _compute_target_quotes(
        self,
        event: MarketDataEvent,
        mid_ticks: float,
    ) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
        if self._quote_size <= 0:
            return None, None

        r_usd, delta_usd, _ = self._compute_as_reservation_and_spread(mid_ticks)
        phi = self.last_toxicity_signal if self.last_toxicity_signal is not None else 0.0

        if phi <= self._toxicity_threshold or self._toxicity_threshold >= 1.0:
            excess = 0.0
        else:
            excess = min(1.0, (phi - self._toxicity_threshold) / (1.0 - self._toxicity_threshold))

        spread_mult = 1.0 + excess * (self._toxicity_spread_multiplier - 1.0)
        size_scale = 1.0 - excess * (1.0 - self._toxicity_size_scale_min)
        target_base_size = max(1, round(self._quote_size * size_scale))

        base_half_usd = 0.5 * delta_usd
        tox_half_usd = base_half_usd * spread_mult

        # Defensive skew only: do not tighten toward incoming flow; widen the exposed
        # side further when directional flow (OFI + signed VPIN) aligns with toxicity.
        flow_dir = max(-1.0, min(1.0, 0.5 * self._ofi_ewma + 0.5 * self._vpin_signed))
        bid_half_usd = tox_half_usd * (1.0 + self._asym_spread_weight * max(0.0, -flow_dir) * excess)
        ask_half_usd = tox_half_usd * (1.0 + self._asym_spread_weight * max(0.0, flow_dir) * excess)

        bid_half_ticks = max(
            self._min_half_spread_ticks,
            min(self._max_half_spread_ticks, round(bid_half_usd / self._tick_size)),
        )
        ask_half_ticks = max(
            self._min_half_spread_ticks,
            min(self._max_half_spread_ticks, round(ask_half_usd / self._tick_size)),
        )
        if excess > 0.0:
            base_half_int = max(
                self._min_half_spread_ticks, round(base_half_usd / self._tick_size)
            )
            min_tox_half = min(self._max_half_spread_ticks, base_half_int + 1)
            bid_half_ticks = max(bid_half_ticks, min_tox_half)
            ask_half_ticks = max(ask_half_ticks, min_tox_half)

        mid_round = round(mid_ticks)
        base_half_int = max(
            self._min_half_spread_ticks,
            min(self._max_half_spread_ticks, round(base_half_usd / self._tick_size)),
        )
        # Keep reservation skew bounded by clamped base spread so toxicity widening protects BOTH sides
        max_r_shift = max(1, base_half_int // 2)
        r_ticks = max(
            mid_round - max_r_shift,
            min(mid_round + max_r_shift, round(r_usd / self._tick_size)),
        )

        # Never cross mid on the unwinding side; push the accumulating/toxic side wide
        bid_ticks = max(
            1, min(mid_round - self._min_half_spread_ticks, r_ticks - bid_half_ticks)
        )
        ask_ticks = max(
            mid_round + self._min_half_spread_ticks, r_ticks + ask_half_ticks
        )
        if event.best_ask_ticks is not None and event.best_ask_ticks > 1:
            bid_ticks = min(bid_ticks, event.best_ask_ticks - 1)
        if event.best_bid_ticks is not None:
            ask_ticks = max(ask_ticks, event.best_bid_ticks + 1)
        ask_ticks = max(bid_ticks + 1, ask_ticks)

        # Scale down exposed side size during directional toxicity spikes (keep >= 1 share quoted)
        bid_target_size = max(1, round(target_base_size * (1.0 - self._asym_size_weight * max(0.0, -flow_dir) * excess)))
        ask_target_size = max(1, round(target_base_size * (1.0 - self._asym_size_weight * max(0.0, flow_dir) * excess)))
        bid_size, _ = self._inventory_clipped_sizes(bid_target_size)
        _, ask_size = self._inventory_clipped_sizes(ask_target_size)
        bid_target = (bid_ticks, bid_size) if bid_size > 0 else None
        ask_target = (ask_ticks, ask_size) if ask_size > 0 else None
        return bid_target, ask_target
