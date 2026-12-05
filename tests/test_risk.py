"""Unit tests for every RiskManager rule and violation logging."""

from __future__ import annotations

import copy
import logging
from typing import Any

import pytest

from src.risk.risk_manager import RiskManager, reconcile_pnl
from src.sim.config import load_config
from src.sim.models import CancelAll, CancelOrder, Fill, Order, OrderAction, PlaceOrder


def _cfg_with_risk(**overrides: Any) -> dict[str, Any]:
    """Return a deep copy of assumptions config with risk_limits overrides."""
    cfg = copy.deepcopy(load_config())
    cfg["risk_limits"].update(overrides)
    return cfg


def test_kill_switch_loss_and_reset(caplog: pytest.LogCaptureFixture) -> None:
    """Verify kill switch triggers on loss breach, blocks orders, emits CancelAll once, and resets."""
    cfg = _cfg_with_risk(kill_switch_loss=-100.0)
    rm = RiskManager(cfg)

    with caplog.at_level(logging.WARNING):
        approved, violations = rm.filter_actions(
            agent_id="mm",
            actions=[PlaceOrder("BUY", 10000, 5)],
            current_inventory=0,
            mtm_pnl=-100.0,
            timestamp_ms=500,
            resting_orders={},
        )

    assert rm.is_killed("mm")
    assert approved == [CancelAll()]
    assert [v.action_taken for v in violations] == ["KILL_SWITCH", "REJECTED"]
    assert len(rm.violations("mm")) == 2
    assert any("KILL_SWITCH" in rec.message for rec in caplog.records)

    # Subsequent batch must not emit a duplicate CancelAll, only reject PlaceOrder.
    approved2, violations2 = rm.filter_actions(
        agent_id="mm",
        actions=[PlaceOrder("SELL", 10001, 5)],
        current_inventory=0,
        mtm_pnl=-120.0,
        timestamp_ms=600,
        resting_orders={},
    )
    assert approved2 == []
    assert len(violations2) == 1 and violations2[0].action_taken == "REJECTED"

    rm.reset()
    assert not rm.is_killed("mm")
    assert rm.violations() == []


def test_kill_switch_inventory_post_fill(caplog: pytest.LogCaptureFixture) -> None:
    """Verify post-fill inventory breach triggers kill switch and logs warning."""
    cfg = _cfg_with_risk(kill_switch_inventory=20)
    rm = RiskManager(cfg)

    assert rm.check_post_fill_and_mtm("mm", inventory=20, mtm_pnl=0.0, timestamp_ms=100) is None
    with caplog.at_level(logging.WARNING):
        violation = rm.check_post_fill_and_mtm("mm", inventory=-21, mtm_pnl=0.0, timestamp_ms=200)

    assert violation is not None
    assert violation.rule == "KILL_SWITCH"
    assert violation.action_taken == "KILL_SWITCH"
    assert rm.is_killed("mm")
    assert rm.check_post_fill_and_mtm("mm", inventory=-25, mtm_pnl=0.0, timestamp_ms=210) is None
    assert any("KILL_SWITCH" in rec.message for rec in caplog.records)


def test_rate_limit_sliding_window(caplog: pytest.LogCaptureFixture) -> None:
    """Verify sliding-window rate limit rejects excess messages and recovers after window elapses."""
    cfg = _cfg_with_risk(rate_limit_window_ms=100, max_messages_per_window=3)
    rm = RiskManager(cfg)

    actions: list[OrderAction] = [
        PlaceOrder("BUY", 9998, 1),
        PlaceOrder("BUY", 9997, 1),
        PlaceOrder("SELL", 10002, 1),
        PlaceOrder("SELL", 10003, 1),
    ]
    with caplog.at_level(logging.WARNING):
        approved, violations = rm.filter_actions("mm", actions, 0, 0.0, 1000, {})

    assert len(approved) == 3
    assert len(violations) == 1
    assert violations[0].rule == "RATE_LIMIT"
    assert violations[0].action_taken == "REJECTED"
    assert any("RATE_LIMIT" in rec.message for rec in caplog.records)

    # Still within [1000, 1100] -> rejected.
    approved_early, viol_early = rm.filter_actions(
        "mm", [PlaceOrder("BUY", 9996, 1)], 0, 0.0, 1100, {}
    )
    assert approved_early == []
    assert viol_early[0].rule == "RATE_LIMIT"

    # Past 1000 + 100 -> pruned, allowed again.
    approved_late, viol_late = rm.filter_actions(
        "mm", [PlaceOrder("BUY", 9996, 1)], 0, 0.0, 1101, {}
    )
    assert len(approved_late) == 1
    assert viol_late == []


def test_min_max_order_size_and_invalid_price() -> None:
    """Verify min_order_size rejection, invalid price rejection, and max_order_size clipping."""
    cfg = _cfg_with_risk(min_order_size=2, max_order_size=10)
    rm = RiskManager(cfg)

    actions: list[OrderAction] = [
        PlaceOrder("BUY", 0, 5),
        PlaceOrder("BUY", 9999, 1),
        PlaceOrder("BUY", 9999, 0),
        PlaceOrder("BUY", 9998, 15),
    ]
    approved, violations = rm.filter_actions("mm", actions, 0, 0.0, 50, {})

    assert len(approved) == 1
    assert isinstance(approved[0], PlaceOrder)
    assert approved[0].size == 10
    assert [(v.rule, v.action_taken) for v in violations] == [
        ("INVALID_PRICE", "REJECTED"),
        ("MIN_ORDER_SIZE", "REJECTED"),
        ("MIN_ORDER_SIZE", "REJECTED"),
        ("MAX_ORDER_SIZE", "CLIPPED"),
    ]


def test_inventory_headroom_clipping_and_same_batch_cancels() -> None:
    """Verify inventory headroom clipping and immediate credit from cancels in the same batch."""
    cfg = _cfg_with_risk(max_inventory=20, max_order_size=15, min_order_size=1)
    rm = RiskManager(cfg)

    resting = {
        "r_buy": Order("r_buy", "mm", "BUY", 9999, 8, "LIMIT", timestamp_ms=0, seq=1)
    }
    # Inventory=10, resting BUY=8 -> headroom=2. Order size 5 clips to 2; second BUY rejected.
    approved, violations = rm.filter_actions(
        "mm",
        [PlaceOrder("BUY", 9998, 5), PlaceOrder("BUY", 9997, 3)],
        current_inventory=10,
        mtm_pnl=0.0,
        timestamp_ms=100,
        resting_orders=resting,
    )
    assert len(approved) == 1
    assert isinstance(approved[0], PlaceOrder) and approved[0].size == 2
    assert [(v.rule, v.action_taken) for v in violations] == [
        ("MAX_INVENTORY", "CLIPPED"),
        ("MAX_INVENTORY", "REJECTED"),
    ]

    # CancelOrder in the same batch frees the 8-share resting buy capacity.
    approved_with_cancel, viol_with_cancel = rm.filter_actions(
        "mm",
        [CancelOrder("r_buy"), PlaceOrder("BUY", 9998, 10)],
        current_inventory=10,
        mtm_pnl=0.0,
        timestamp_ms=2500,
        resting_orders=resting,
    )
    assert approved_with_cancel == [CancelOrder("r_buy"), PlaceOrder("BUY", 9998, 10)]
    assert viol_with_cancel == []

    # CancelAll(side="SELL") frees resting sell capacity for a new sell in the same batch.
    resting_sell = {
        "r_sell": Order("r_sell", "mm", "SELL", 10002, 10, "LIMIT", timestamp_ms=0, seq=2)
    }
    approved_sell, viol_sell = rm.filter_actions(
        "mm",
        [CancelAll(side="SELL"), PlaceOrder("SELL", 10001, 10)],
        current_inventory=-10,
        mtm_pnl=0.0,
        timestamp_ms=4500,
        resting_orders=resting_sell,
    )
    assert approved_sell == [CancelAll(side="SELL"), PlaceOrder("SELL", 10001, 10)]
    assert viol_sell == []


def test_quote_crossing_self_trade_rejection_and_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify crossed quotes against resting or intra-batch orders are rejected and logged."""
    cfg = _cfg_with_risk(allow_self_trade=False)
    rm = RiskManager(cfg)

    resting = {
        "r_sell": Order("r_sell", "mm", "SELL", 10002, 5, "LIMIT", timestamp_ms=0, seq=1),
        "r_buy": Order("r_buy", "mm", "BUY", 9998, 5, "LIMIT", timestamp_ms=0, seq=2),
    }

    with caplog.at_level(logging.WARNING):
        approved, violations = rm.filter_actions(
            "mm",
            [PlaceOrder("BUY", 10002, 3), PlaceOrder("SELL", 9998, 3)],
            current_inventory=0,
            mtm_pnl=0.0,
            timestamp_ms=100,
            resting_orders=resting,
        )

    assert approved == []
    assert len(violations) == 2
    assert all(v.rule == "QUOTES_CROSS_SELF_TRADE" and v.action_taken == "REJECTED" for v in violations)
    assert len(rm.violations("mm")) == 2
    assert sum("QUOTES_CROSS_SELF_TRADE" in rec.message for rec in caplog.records) == 2

    # Intra-batch crossing: BUY 10000 then SELL 10000 -> SELL rejected.
    approved_batch, viol_batch = rm.filter_actions(
        "mm",
        [PlaceOrder("BUY", 10000, 3), PlaceOrder("SELL", 10000, 3)],
        current_inventory=0,
        mtm_pnl=0.0,
        timestamp_ms=2500,
        resting_orders={},
    )
    assert approved_batch == [PlaceOrder("BUY", 10000, 3)]
    assert len(viol_batch) == 1 and viol_batch[0].rule == "QUOTES_CROSS_SELF_TRADE"


def test_reconcile_pnl_helper() -> None:
    """Verify reconcile_pnl computes exact inventory, cash net of fees, and MTM PnL."""
    fills = [
        Fill("f1", "o1", "mm", "n1", "BUY", 10000, 100.00, 10, 10, True, fee=0.25),
        Fill("f2", "o2", "mm", "n2", "SELL", 10005, 100.05, 4, 20, True, fee=0.10),
    ]
    inv, cash, mtm = reconcile_pnl(fills, mark_price=100.10)
    assert inv == 6
    expected_cash = -(100.00 * 10 + 0.25) + (100.05 * 4 - 0.10)
    assert cash == pytest.approx(expected_cash)
    assert mtm == pytest.approx(expected_cash + 6 * 100.10)


def test_place_before_cancel_in_same_batch_accepted() -> None:
    """Verify cancels run before placements in filter_actions regardless of input list order."""
    cfg = _cfg_with_risk(allow_self_trade=False)
    rm = RiskManager(cfg)

    resting = {
        "r_sell": Order("r_sell", "mm", "SELL", 10002, 5, "LIMIT", timestamp_ms=0, seq=1),
    }
    buy_above = PlaceOrder("BUY", 10005, 4)
    cancel_sell = CancelOrder("r_sell")

    approved, violations = rm.filter_actions(
        "mm",
        [buy_above, cancel_sell],
        current_inventory=0,
        mtm_pnl=0.0,
        timestamp_ms=100,
        resting_orders=resting,
    )
    assert violations == []
    assert approved == [cancel_sell, buy_above]

