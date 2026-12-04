"""Shared pytest bootstrap and fixtures."""

from __future__ import annotations

from typing import Any

import pytest

# Import simulation package before agents to ensure src.sim.engine initializes
# before src.agents.__init__ triggers src.agents.base -> src.sim.models.
from src.sim.config import load_config
from src.sim.engine import SimulationEngine


@pytest.fixture(scope="session")
def base_config() -> dict[str, Any]:
    """Return baseline unwrapped assumptions.yaml configuration."""
    return load_config()


@pytest.fixture
def sim_engine(base_config: dict[str, Any]) -> SimulationEngine:
    """Return a SimulationEngine initialized with baseline configuration."""
    return SimulationEngine(base_config)
