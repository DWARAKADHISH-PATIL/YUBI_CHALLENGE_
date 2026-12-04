"""Strategy registry and factory helpers for market-making agents."""

from __future__ import annotations

import copy
from typing import Any

from src.agents._common import BaseQuotingAgent, resolve_config
from src.agents.avellaneda_stoikov import AvellanedaStoikovAgent
from src.agents.base import MarketMaker
from src.agents.fixed_spread import FixedSpreadAgent
from src.agents.inventory_skew import InventorySkewAgent
from src.agents.naive_mid import NaiveMidAgent
from src.agents.toxicity_aware import ToxicityAwareAgent

STRATEGY_REGISTRY: dict[str, type[MarketMaker]] = {
    "naive_mid": NaiveMidAgent,
    "fixed_spread": FixedSpreadAgent,
    "inventory_skew": InventorySkewAgent,
    "avellaneda_stoikov": AvellanedaStoikovAgent,
    "toxicity_aware": ToxicityAwareAgent,
}


def list_strategies() -> list[str]:
    """Return the registered strategy keys in canonical progression order."""
    return list(STRATEGY_REGISTRY.keys())


def create_agent(
    strategy_name: str,
    agent_id: str | None = None,
    config: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> MarketMaker:
    """Instantiate a registered MarketMaker strategy with optional param overrides."""
    if strategy_name not in STRATEGY_REGISTRY:
        raise ValueError(
            f"Unknown strategy '{strategy_name}'. Available: {list_strategies()}"
        )

    cls = STRATEGY_REGISTRY[strategy_name]
    aid = agent_id if agent_id is not None else strategy_name
    effective_config = resolve_config(config)

    if overrides:
        effective_config = copy.deepcopy(effective_config)
        strat_defaults = effective_config.setdefault("strategy_defaults", {})
        strat_section = strat_defaults.setdefault(strategy_name, {})
        strat_section.update(overrides)

    agent = cls(aid, effective_config)
    if overrides and isinstance(agent, BaseQuotingAgent):
        agent._overrides = dict(overrides)
        agent._load_params(effective_config)
    return agent
