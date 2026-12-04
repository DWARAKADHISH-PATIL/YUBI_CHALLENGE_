"""Canonical data models and event types for the market-making simulator.

All prices in the matching engine are integer ticks (`price_ticks`) to prevent
floating-point drift in PnL and FIFO queue ordering. Agents must only receive
observable public data (`MarketDataEvent`, `FillEvent`, `TimerEvent`) with no
future timestamps or latent fair-value leakage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Side = Literal["BUY", "SELL"]
OrderType = Literal["LIMIT", "MARKET"]
TimeInForce = Literal["GTC", "IOC"]
MarketEventType = Literal["BOOK_UPDATE", "TRADE", "HALT", "RESUME"]


@dataclass(frozen=True, slots=True)
class BookLevel:
    """Aggregated price level snapshot in the limit order book."""

    price_ticks: int
    price: float
    total_size: int
    order_count: int


@dataclass(slots=True)
class Order:
    """Resting or incoming order tracked by the matching engine."""

    order_id: str
    agent_id: str
    side: Side
    price_ticks: int
    size: int
    order_type: OrderType
    timestamp_ms: int
    seq: int
    tif: TimeInForce = "GTC"
    remaining_size: int = -1

    def __post_init__(self) -> None:
        if self.remaining_size < 0:
            self.remaining_size = self.size


@dataclass(frozen=True, slots=True)
class PlaceOrder:
    """Agent intent to place a new order."""

    side: Side
    price_ticks: int
    size: int
    order_type: OrderType = "LIMIT"
    tif: TimeInForce = "GTC"
    client_tag: str = ""


@dataclass(frozen=True, slots=True)
class CancelOrder:
    """Agent intent to cancel a specific resting order."""

    order_id: str


@dataclass(frozen=True, slots=True)
class CancelAll:
    """Agent intent to cancel all of its resting orders (optionally one side)."""

    side: Side | None = None


OrderAction = PlaceOrder | CancelOrder | CancelAll


@dataclass(frozen=True, slots=True)
class Fill:
    """Execution record emitted when a maker order matches a taker order."""

    fill_id: str
    order_id: str
    agent_id: str
    counterparty_id: str
    side: Side
    price_ticks: int
    price: float
    size: int
    timestamp_ms: int
    is_maker: bool
    fee: float = 0.0


@dataclass(frozen=True, slots=True)
class MarketDataEvent:
    """Public market data snapshot at timestamp_ms (strictly causal)."""

    seq: int
    timestamp_ms: int
    event_type: MarketEventType
    tick_size: float
    bids: tuple[BookLevel, ...]
    asks: tuple[BookLevel, ...]
    last_trade_price_ticks: int | None
    last_trade_size: int | None
    last_trade_side: Side | None
    halted: bool = False

    @property
    def best_bid_ticks(self) -> int | None:
        return self.bids[0].price_ticks if self.bids else None

    @property
    def best_ask_ticks(self) -> int | None:
        return self.asks[0].price_ticks if self.asks else None

    @property
    def mid_ticks(self) -> float | None:
        if self.bids and self.asks:
            return 0.5 * (self.bids[0].price_ticks + self.asks[0].price_ticks)
        return None

    @property
    def mid_price(self) -> float | None:
        mt = self.mid_ticks
        return mt * self.tick_size if mt is not None else None


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Private fill notification sent to the affected agent."""

    seq: int
    timestamp_ms: int
    fill: Fill


@dataclass(frozen=True, slots=True)
class TimerEvent:
    """Periodic timer wakeup event at timestamp_ms."""

    seq: int
    timestamp_ms: int


@dataclass(frozen=True, slots=True)
class RiskViolation:
    """Logged record of a pre-trade or runtime risk check violation."""

    timestamp_ms: int
    agent_id: str
    rule: str
    action_taken: Literal["REJECTED", "CLIPPED", "KILL_SWITCH"]
    detail: str


@dataclass(slots=True)
class AgentTracePoint:
    """Time-series state record for diagnostics, replay, and UI inspection."""

    seq: int
    timestamp_ms: int
    mid_price: float | None
    fair_value: float
    inventory: int
    cash: float
    mtm_pnl: float
    bid_ticks: int | None
    ask_ticks: int | None
    toxicity_signal: float | None = None
    event_kind: str = "SNAPSHOT"


@dataclass(slots=True)
class ReplayFrame:
    """Single event frame for order book replay in the UI."""

    seq: int
    timestamp_ms: int
    event_type: str
    bids: list[dict[str, Any]]
    asks: list[dict[str, Any]]
    last_trade: dict[str, Any] | None
    agent_bid_ticks: int | None
    agent_ask_ticks: int | None
    agent_inventory: int
    agent_pnl: float


@dataclass(slots=True)
class SimulationResult:
    """Complete deterministic output of a single simulation episode."""

    seed: int
    regime: str
    sensitivity: str | None
    config_hash: str
    agent_ids: list[str]
    fills_by_agent: dict[str, list[Fill]]
    traces_by_agent: dict[str, list[AgentTracePoint]]
    violations_by_agent: dict[str, list[RiskViolation]]
    kill_switch_events: list[dict[str, Any]]
    mid_series: list[tuple[int, float]]
    fair_series: list[tuple[int, float]]
    replay_frames: list[ReplayFrame] = field(default_factory=list)
    total_events: int = 0
    decision_latencies_us: dict[str, list[float]] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
