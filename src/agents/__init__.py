"""Market-making strategies, base agent interface, and strategy registry."""

from __future__ import annotations

from src.agents.avellaneda_stoikov import AvellanedaStoikovAgent
from src.agents.base import MarketMaker
from src.agents.fixed_spread import FixedSpreadAgent
from src.agents.inventory_skew import InventorySkewAgent
from src.agents.naive_mid import NaiveMidAgent
from src.agents.registry import STRATEGY_REGISTRY, create_agent, list_strategies
from src.agents.toxicity_aware import ToxicityAwareAgent

__all__ = [
    "AvellanedaStoikovAgent",
    "FixedSpreadAgent",
    "InventorySkewAgent",
    "MarketMaker",
    "NaiveMidAgent",
    "STRATEGY_REGISTRY",
    "ToxicityAwareAgent",
    "create_agent",
    "list_strategies",
]
