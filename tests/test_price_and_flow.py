"""Unit tests for FairValueProcess, NoiseTrader, and InformedTrader."""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.config import load_config
from src.sim.models import CancelOrder, Order, PlaceOrder
from src.sim.order_book import LimitOrderBook
from src.sim.order_flow import InformedTrader, NoiseTrader
from src.sim.price_process import FairValueProcess


def test_fair_value_process_determinism() -> None:
    """Verify identical seeds and configs yield identical fair-value trajectories."""
    cfg = load_config()
    fv1 = FairValueProcess.from_config(cfg, "volatile", np.random.default_rng(123))
    fv2 = FairValueProcess.from_config(cfg, "volatile", np.random.default_rng(123))
    fv_other = FairValueProcess.from_config(cfg, "volatile", np.random.default_rng(124))

    step_ms = int(cfg["simulation_horizon"]["fair_value_step_ms"])
    sample_times = [0, step_ms // 2, step_ms, 500, 5025, 30000, 60000]
    path1 = [fv1.fair_value_at(t) for t in sample_times]
    path2 = [fv2.fair_value_at(t) for t in sample_times]
    path_other = [fv_other.fair_value_at(t) for t in sample_times]

    assert path1 == path2
    assert path1 != path_other
    assert fv1.future_fair_value(1234) == pytest.approx(fv1.fair_value_at(1234))


def test_fair_value_process_bounds_and_interpolation() -> None:
    """Verify positive floor, linear interpolation, zero-vol behavior, and negative-time error."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])
    step_ms = int(cfg["simulation_horizon"]["fair_value_step_ms"])

    with pytest.raises(ValueError):
        FairValueProcess.from_config(cfg, "calm", np.random.default_rng(1)).fair_value_at(-1)

    # Extreme diffusion + jumps must still remain >= tick_size everywhere.
    extreme = FairValueProcess(
        initial_price_ticks=10,
        tick_size=tick,
        step_ms=step_ms,
        sigma_per_sqrt_s=5.0,
        mean_reversion_kappa=0.0,
        jump_prob_per_s=20.0,
        jump_std_ticks=50.0,
        total_horizon_ms=5000,
        rng=np.random.default_rng(7),
    )
    for t in range(0, 5001, step_ms // 2):
        val = extreme.fair_value_at(t)
        assert val >= tick
        assert extreme.fair_ticks_at(t) >= 1

    # Linear interpolation midpoint check.
    v0 = extreme.fair_value_at(0)
    v1 = extreme.fair_value_at(step_ms)
    vmid = extreme.fair_value_at(step_ms // 2)
    assert vmid == pytest.approx(0.5 * (v0 + v1))

    # Zero-volatility and zero-jump stays exactly at initial price.
    flat = FairValueProcess(
        initial_price_ticks=int(cfg["market_structure"]["initial_price_ticks"]),
        tick_size=tick,
        step_ms=step_ms,
        sigma_per_sqrt_s=0.0,
        mean_reversion_kappa=0.05,
        jump_prob_per_s=0.0,
        jump_std_ticks=0.0,
        total_horizon_ms=1000,
        rng=np.random.default_rng(9),
    )
    assert flat.fair_value_at(1000) == pytest.approx(flat.mean_price)


def test_noise_trader_determinism_and_order_bounds() -> None:
    """Verify NoiseTrader determinism, size bounds, cancel behavior, and empty-book fallback."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])
    regime_cfg = cfg["price_and_flow_regimes"]["calm"]

    nt1 = NoiseTrader(regime_cfg, tick, np.random.default_rng(42))
    nt2 = NoiseTrader(regime_cfg, tick, np.random.default_rng(42))
    assert nt1.participant_id_for_side("BUY") != nt1.participant_id_for_side("SELL")

    delays1 = [nt1.next_arrival_delay_ms() for _ in range(10)]
    delays2 = [nt2.next_arrival_delay_ms() for _ in range(10)]
    assert delays1 == delays2
    assert all(d is not None and d >= 1 for d in delays1)

    book1 = LimitOrderBook(tick_size=tick)
    book2 = LimitOrderBook(tick_size=tick)
    size_min = int(regime_cfg["noise_size_min"])
    size_max = int(regime_cfg["noise_size_max"])

    for step_idx in range(25):
        t_ms = step_idx * 50
        act1 = nt1.step(t_ms, book1, fallback_fair_ticks=10000)
        act2 = nt2.step(t_ms, book2, fallback_fair_ticks=10000)
        assert act1 == act2
        assert len(act1) == 1
        action = act1[0]
        if isinstance(action, PlaceOrder):
            assert size_min <= action.size <= size_max
            assert action.price_ticks >= 1
            for b, oid in ((book1, f"n1_{step_idx}"), (book2, f"n1_{step_idx}")):
                b.submit_order(
                    Order(
                        order_id=oid,
                        agent_id=nt1.participant_id_for_side(action.side),
                        side=action.side,
                        price_ticks=action.price_ticks,
                        size=action.size,
                        order_type=action.order_type,
                        timestamp_ms=t_ms,
                        seq=step_idx,
                        tif=action.tif,
                    )
                )
        elif isinstance(action, CancelOrder):
            book1.cancel_order(action.order_id)
            book2.cancel_order(action.order_id)


def test_informed_trader_no_informed_zero_order_guarantee() -> None:
    """Verify no_informed regime guarantees None arrivals and zero orders even on huge edge."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])
    no_inf_cfg = cfg["price_and_flow_regimes"]["no_informed"]

    trader = InformedTrader(no_inf_cfg, tick, np.random.default_rng(11))
    assert trader.next_arrival_delay_ms() is None

    book = LimitOrderBook(tick_size=tick)
    book.submit_order(
        Order("b1", "mm", "BUY", 10000, 10, "LIMIT", timestamp_ms=0, seq=1, tif="GTC")
    )
    book.submit_order(
        Order("s1", "mm", "SELL", 10001, 10, "LIMIT", timestamp_ms=0, seq=2, tif="GTC")
    )
    # Fair value jumps far away; no_informed must still emit zero orders.
    fv = FairValueProcess(
        initial_price_ticks=12000,
        tick_size=tick,
        step_ms=50,
        sigma_per_sqrt_s=0.0,
        mean_reversion_kappa=0.0,
        jump_prob_per_s=0.0,
        jump_std_ticks=0.0,
        total_horizon_ms=5000,
        rng=np.random.default_rng(11),
    )
    assert trader.step(0, book, fv) == []


def test_informed_trader_snipes_when_edge_exceeds_threshold() -> None:
    """Verify InformedTrader emits directional IOC orders only when future edge >= threshold."""
    cfg = load_config()
    tick = float(cfg["market_structure"]["tick_size"])
    tox_cfg = cfg["price_and_flow_regimes"]["toxic_heavy"]

    trader = InformedTrader(tox_cfg, tick, np.random.default_rng(99))
    delay = trader.next_arrival_delay_ms()
    assert delay is not None and delay >= 1

    book = LimitOrderBook(tick_size=tick)
    book.submit_order(
        Order("b1", "mm", "BUY", 9998, 10, "LIMIT", timestamp_ms=0, seq=1, tif="GTC")
    )
    book.submit_order(
        Order("s1", "mm", "SELL", 10002, 10, "LIMIT", timestamp_ms=0, seq=2, tif="GTC")
    )

    # Zero edge relative to both sides -> no order.
    fv_flat = FairValueProcess(
        initial_price_ticks=10000,
        tick_size=tick,
        step_ms=50,
        sigma_per_sqrt_s=0.0,
        mean_reversion_kappa=0.0,
        jump_prob_per_s=0.0,
        jump_std_ticks=0.0,
        total_horizon_ms=10000,
        rng=np.random.default_rng(1),
    )
    assert trader.step(0, book, fv_flat) == []

    # High future fair value -> aggressive BUY IOC at/above best ask.
    fv_up = FairValueProcess(
        initial_price_ticks=10020,
        tick_size=tick,
        step_ms=50,
        sigma_per_sqrt_s=0.0,
        mean_reversion_kappa=0.0,
        jump_prob_per_s=0.0,
        jump_std_ticks=0.0,
        total_horizon_ms=10000,
        rng=np.random.default_rng(1),
    )
    actions = trader.step(0, book, fv_up)
    assert len(actions) == 1
    act = actions[0]
    assert isinstance(act, PlaceOrder)
    assert act.side == "BUY"
    assert act.order_type == "LIMIT" and act.tif == "IOC"
    assert act.price_ticks >= 10002
    assert int(tox_cfg["informed_size_min"]) <= act.size <= int(tox_cfg["informed_size_max"])
