"""Base MarketMaker interface for all strategies and tournament entries."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from src.sim.models import FillEvent, MarketDataEvent, OrderAction, TimerEvent


class MarketMaker(ABC):
    """Abstract base class for event-driven market-making agents.

    Implementations receive only strictly causal public market data, their own
    fill events, and periodic timer events. They must never read future data or
    global simulation state.
    """

    def __init__(self, agent_id: str, config: dict[str, Any] | None = None) -> None:
        self.agent_id = agent_id
        self.config: dict[str, Any] = config or {}
        self.inventory: int = 0
        self.cash: float = 0.0
        self.last_toxicity_signal: float | None = None

    @property
    def name(self) -> str:
        """Human-readable strategy identifier."""
        return self.__class__.__name__

    def reset(self, seed: int, config: dict[str, Any]) -> None:
        """Reset internal state before a new episode."""
        self.config = config
        self.inventory = 0
        self.cash = 0.0
        self.last_toxicity_signal = None

    @abstractmethod
    def on_market_data(self, event: MarketDataEvent) -> list[OrderAction]:
        """React to a public book update, trade, or halt/resume event."""

    def on_fill(self, event: FillEvent) -> list[OrderAction]:
        """Update internal inventory/cash on fill and optionally emit actions."""
        fill = event.fill
        if fill.side == "BUY":
            self.inventory += fill.size
            self.cash -= fill.price * fill.size + fill.fee
        else:
            self.inventory -= fill.size
            self.cash += fill.price * fill.size - fill.fee
        return []

    def on_timer(self, event: TimerEvent) -> list[OrderAction]:
        """React to a periodic timer tick."""
        return []
