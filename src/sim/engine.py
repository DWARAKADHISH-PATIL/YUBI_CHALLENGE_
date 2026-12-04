"""Causal discrete-event market-making simulation engine."""

from __future__ import annotations

import heapq
import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from src.sim.config import config_hash
from src.sim.models import (
    AgentTracePoint,
    BookLevel,
    CancelAll,
    CancelOrder,
    Fill,
    FillEvent,
    MarketDataEvent,
    MarketEventType,
    Order,
    OrderAction,
    PlaceOrder,
    ReplayFrame,
    RiskViolation,
    Side,
    SimulationResult,
    TimerEvent,
)
from src.sim.order_book import LimitOrderBook
from src.sim.order_flow import InformedTrader, NoiseTrader
from src.sim.price_process import FairValueProcess

if TYPE_CHECKING:
    from src.agents.base import MarketMaker


class RiskManagerProtocol(Protocol):
    """Expected interface for pre-trade and runtime risk managers."""

    def reset(self) -> None: ...

    def filter_actions(
        self,
        agent_id: str,
        actions: list[OrderAction],
        current_inventory: int,
        mtm_pnl: float,
        timestamp_ms: int,
        resting_orders: dict[str, Order],
        best_bid_ticks: int | None = None,
        best_ask_ticks: int | None = None,
    ) -> tuple[list[OrderAction], list[RiskViolation]]: ...

    def check_post_fill_and_mtm(
        self,
        agent_id: str,
        inventory: int,
        mtm_pnl: float,
        timestamp_ms: int,
    ) -> RiskViolation | None: ...


class _EpisodeState:
    """Mutable per-episode simulation state isolated from engine configuration."""

    def __init__(
        self,
        agents: list[MarketMaker],
        book: LimitOrderBook,
        fair_process: FairValueProcess,
        noise_trader: NoiseTrader,
        informed_trader: InformedTrader,
        lat_rng: np.random.Generator,
        tick_size: float,
        initial_mid_price: float,
        depth_levels: int,
        episode_duration_ms: int,
        record_replay: bool,
    ) -> None:
        self.agents = agents
        self.agents_by_id = {a.agent_id: a for a in agents}
        self.book = book
        self.fair_process = fair_process
        self.noise_trader = noise_trader
        self.informed_trader = informed_trader
        self.lat_rng = lat_rng
        self.tick_size = tick_size
        self.depth_levels = depth_levels
        self.episode_duration_ms = episode_duration_ms
        self.record_replay = record_replay

        self.pq: list[tuple[int, int, str, Any]] = []
        self.seq: int = 0
        self.order_seq: int = 0
        self.total_events: int = 0
        self.halted: bool = False
        self.killed_agents: set[str] = set()

        self.fills_by_agent: dict[str, list[Fill]] = {a.agent_id: [] for a in agents}
        self.traces_by_agent: dict[str, list[AgentTracePoint]] = {a.agent_id: [] for a in agents}
        self.violations_by_agent: dict[str, list[RiskViolation]] = {a.agent_id: [] for a in agents}
        self.decision_latencies_us: dict[str, list[float]] = {a.agent_id: [] for a in agents}
        self.kill_switch_events: list[dict[str, Any]] = []
        self.mid_series: list[tuple[int, float]] = []
        self.fair_series: list[tuple[int, float]] = []
        self.replay_frames: list[ReplayFrame] = []

        self.last_top_levels: tuple[tuple[BookLevel, ...], tuple[BookLevel, ...]] = ((), ())
        # Public opening price; never read latent FairValueProcess for observable state.
        self.last_known_mid_price: float = float(initial_mid_price)

    def next_seq(self) -> int:
        self.seq += 1
        return self.seq

    def next_order_id(self, prefix: str) -> str:
        self.order_seq += 1
        return f"{prefix}_{self.order_seq:07d}"

    def push_event(self, timestamp_ms: int, kind: str, payload: Any = None) -> None:
        heapq.heappush(self.pq, (timestamp_ms, self.next_seq(), kind, payload))


class SimulationEngine:
    """Event-driven LOB simulator supporting single-agent and multi-agent episodes."""

    def __init__(
        self,
        config: dict[str, Any],
        risk_manager: RiskManagerProtocol | None = None,
    ) -> None:
        self.config = config
        if risk_manager is not None:
            self.risk_manager: RiskManagerProtocol = risk_manager
        else:
            from src.risk.risk_manager import RiskManager

            self.risk_manager = RiskManager(self.config)

        lat_cfg = config["latency_model"]
        self._order_lat_mean = float(lat_cfg["order_latency_mean_ms"])
        self._order_lat_std = float(lat_cfg["order_latency_std_ms"])
        self._cancel_lat_mean = float(lat_cfg["cancel_latency_mean_ms"])
        self._cancel_lat_std = float(lat_cfg["cancel_latency_std_ms"])
        self._min_latency_ms = int(lat_cfg["min_latency_ms"])
        self._max_latency_ms = int(lat_cfg["max_latency_ms"])
        fee_cfg = config.get("matching_and_fees", {})
        self._trade_event_granularity = str(
            fee_cfg.get("trade_event_granularity", "per_taker_fill")
        )

    def _sample_latency_ms(self, rng: np.random.Generator, is_cancel: bool) -> int:
        """Sample a causal lognormal gateway latency in integer milliseconds."""
        mean = self._cancel_lat_mean if is_cancel else self._order_lat_mean
        std = self._cancel_lat_std if is_cancel else self._order_lat_std

        if mean <= 0.0:
            return max(1, self._min_latency_ms)
        if std <= 0.0:
            clamped = max(float(self._min_latency_ms), min(float(self._max_latency_ms), mean))
            return max(1, int(round(clamped)))

        sigma_sq = math.log(1.0 + (std / mean) ** 2)
        sigma = math.sqrt(sigma_sq)
        mu = math.log(mean) - 0.5 * sigma_sq
        raw = float(rng.lognormal(mean=mu, sigma=sigma))
        clamped = max(float(self._min_latency_ms), min(float(self._max_latency_ms), raw))
        return max(1, int(round(clamped)))

    def run_episode(
        self,
        agents: list[MarketMaker],
        seed: int,
        regime: str,
        sensitivity: str | None = None,
        record_replay: bool = False,
    ) -> SimulationResult:
        """Run a deterministic single- or multi-agent simulation episode."""
        if not agents:
            raise ValueError("run_episode requires at least one MarketMaker agent")
        agent_ids = [a.agent_id for a in agents]
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError(f"Duplicate agent_id in tournament/episode: {agent_ids}")

        regimes = self.config["price_and_flow_regimes"]
        if regime not in regimes:
            raise KeyError(f"Unknown regime '{regime}'. Available: {sorted(regimes)}")
        regime_cfg = regimes[regime]

        mkt_cfg = self.config["market_structure"]
        fee_cfg = self.config["matching_and_fees"]
        risk_cfg = self.config["risk_limits"]
        sim_cfg = self.config["simulation_horizon"]

        tick_size = float(mkt_cfg["tick_size"])
        depth_levels = int(mkt_cfg["book_depth_levels"])
        init_price_ticks = int(mkt_cfg["initial_price_ticks"])
        episode_duration_ms = int(sim_cfg["episode_duration_ms"])
        timer_interval_ms = int(sim_cfg["timer_interval_ms"])

        if hasattr(self.risk_manager, "reset"):
            self.risk_manager.reset()
        for agent in agents:
            agent.reset(seed, self.config)

        ss_fv, ss_noise, ss_inf, ss_lat, ss_init = np.random.SeedSequence(seed).spawn(5)
        fair_process = FairValueProcess.from_config(
            self.config, regime, np.random.default_rng(ss_fv)
        )
        book = LimitOrderBook(
            tick_size=tick_size,
            maker_fee_bps=float(fee_cfg["maker_fee_bps"]),
            taker_fee_bps=float(fee_cfg["taker_fee_bps"]),
            allow_self_trade=bool(risk_cfg["allow_self_trade"]),
        )
        noise_trader = NoiseTrader(
            regime_cfg,
            tick_size,
            np.random.default_rng(ss_noise),
            mid_blend_weight=float(mkt_cfg["noise_mid_blend_weight"]),
            anchor_band_ticks=int(mkt_cfg["noise_mid_anchor_band_ticks"]),
        )
        informed_trader = InformedTrader(regime_cfg, tick_size, np.random.default_rng(ss_inf))

        state = _EpisodeState(
            agents=agents,
            book=book,
            fair_process=fair_process,
            noise_trader=noise_trader,
            informed_trader=informed_trader,
            lat_rng=np.random.default_rng(ss_lat),
            tick_size=tick_size,
            initial_mid_price=init_price_ticks * tick_size,
            depth_levels=depth_levels,
            episode_duration_ms=episode_duration_ms,
            record_replay=record_replay,
        )

        self._seed_initial_book(
            state=state,
            init_price_ticks=init_price_ticks,
            regime_cfg=regime_cfg,
            init_rng=np.random.default_rng(ss_init),
        )
        self._schedule_initial_events(state, timer_interval_ms)

        # Emit t=0 opening snapshot so agents can quote immediately at episode start.
        state.last_top_levels = book.top_levels(depth_levels)
        self._record_series_point(state, 0)
        self._broadcast_market_data(state, 0, "BOOK_UPDATE", fills=[])

        last_ts = 0
        while state.pq:
            ts_ms, _seq, kind, payload = heapq.heappop(state.pq)
            if ts_ms > episode_duration_ms:
                break
            if ts_ms < last_ts:
                raise RuntimeError(f"Non-monotonic event timestamp: {ts_ms} < {last_ts}")
            last_ts = ts_ms
            state.total_events += 1

            self._dispatch_event(state, ts_ms, kind, payload)

        self._record_series_point(state, episode_duration_ms)
        for agent in agents:
            self._record_agent_trace(state, agent, episode_duration_ms, event_kind="END")

        return self._build_result(state, seed=seed, regime=regime, sensitivity=sensitivity)

    def _seed_initial_book(
        self,
        state: _EpisodeState,
        init_price_ticks: int,
        regime_cfg: dict[str, Any],
        init_rng: np.random.Generator,
    ) -> None:
        """Populate initial resting noise liquidity across top levels at t=0."""
        size_min = max(1, int(regime_cfg["noise_size_min"]))
        size_max = max(size_min, int(regime_cfg["noise_size_max"]))

        for lvl in range(1, state.depth_levels + 1):
            bid_ticks = max(1, init_price_ticks - lvl)
            ask_ticks = init_price_ticks + lvl
            bid_size = int(init_rng.integers(size_min, size_max + 1))
            ask_size = int(init_rng.integers(size_min, size_max + 1))

            state.book.submit_order(
                Order(
                    order_id=state.next_order_id("init"),
                    agent_id=state.noise_trader.participant_id_for_side("BUY"),
                    side="BUY",
                    price_ticks=bid_ticks,
                    size=bid_size,
                    order_type="LIMIT",
                    timestamp_ms=0,
                    seq=state.next_seq(),
                    tif="GTC",
                )
            )
            state.book.submit_order(
                Order(
                    order_id=state.next_order_id("init"),
                    agent_id=state.noise_trader.participant_id_for_side("SELL"),
                    side="SELL",
                    price_ticks=ask_ticks,
                    size=ask_size,
                    order_type="LIMIT",
                    timestamp_ms=0,
                    seq=state.next_seq(),
                    tif="GTC",
                )
            )

    def _schedule_initial_events(self, state: _EpisodeState, timer_interval_ms: int) -> None:
        """Populate initial timer, noise, informed, and optional halt events."""
        if timer_interval_ms > 0:
            t_ms = timer_interval_ms
            while t_ms <= state.episode_duration_ms:
                state.push_event(t_ms, "TIMER")
                t_ms += timer_interval_ms

        noise_delay = state.noise_trader.next_arrival_delay_ms()
        if noise_delay is not None and noise_delay <= state.episode_duration_ms:
            state.push_event(noise_delay, "NOISE_ARRIVAL")

        inf_delay = state.informed_trader.next_arrival_delay_ms()
        if inf_delay is not None and inf_delay <= state.episode_duration_ms:
            state.push_event(inf_delay, "INFORMED_ARRIVAL")

        halt_windows = self.config.get("simulation_horizon", {}).get("halt_windows_ms")
        if halt_windows is None:
            halt_windows = self.config.get("halt_windows_ms", [])
        for window in halt_windows:
            if len(window) != 2:
                continue
            start_ms, end_ms = int(window[0]), int(window[1])
            if 0 <= start_ms <= state.episode_duration_ms:
                state.push_event(start_ms, "HALT")
            if start_ms < end_ms <= state.episode_duration_ms:
                state.push_event(end_ms, "RESUME")

    def _dispatch_event(
        self,
        state: _EpisodeState,
        ts_ms: int,
        kind: str,
        payload: Any,
    ) -> None:
        """Route a single priority-queue event to its causal handler."""
        if kind == "HALT":
            state.halted = True
            self._record_series_point(state, ts_ms)
            self._broadcast_market_data(state, ts_ms, "HALT", fills=[])
            return

        if kind == "RESUME":
            state.halted = False
            self._record_series_point(state, ts_ms)
            self._broadcast_market_data(state, ts_ms, "RESUME", fills=[])
            return

        if kind == "TIMER":
            self._handle_timer(state, ts_ms)
            return

        if kind == "NOISE_ARRIVAL":
            self._handle_noise_arrival(state, ts_ms)
            return

        if kind == "INFORMED_ARRIVAL":
            self._handle_informed_arrival(state, ts_ms)
            return

        if kind == "AGENT_ACTION":
            agent_id, action = payload
            self._handle_agent_action(state, ts_ms, agent_id, action)
            return

        raise ValueError(f"Unknown event kind: {kind}")

    def _handle_timer(self, state: _EpisodeState, ts_ms: int) -> None:
        """Emit periodic timer wakeup, record diagnostic traces, and enqueue agent actions."""
        self._record_series_point(state, ts_ms)
        for agent in state.agents:
            self._record_agent_trace(state, agent, ts_ms, event_kind="TIMER")
            if agent.agent_id in state.killed_agents:
                continue
            timer_ev = TimerEvent(seq=state.next_seq(), timestamp_ms=ts_ms)
            t0 = time.perf_counter_ns()
            actions = agent.on_timer(timer_ev)
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            state.decision_latencies_us[agent.agent_id].append(dt_us)
            self._submit_agent_actions(state, agent, actions, ts_ms)

    def _handle_noise_arrival(self, state: _EpisodeState, ts_ms: int) -> None:
        """Process one exogenous noise trader arrival and schedule the next."""
        if not state.halted:
            fallback_ticks = state.fair_process.fair_ticks_at(ts_ms)
            actions = state.noise_trader.step(ts_ms, state.book, fallback_ticks)
            self._execute_exogenous_actions(
                state,
                ts_ms,
                state.noise_trader.agent_id,
                actions,
                side_id_fn=state.noise_trader.participant_id_for_side,
            )

        next_delay = state.noise_trader.next_arrival_delay_ms()
        if next_delay is not None and ts_ms + next_delay <= state.episode_duration_ms:
            state.push_event(ts_ms + next_delay, "NOISE_ARRIVAL")

    def _handle_informed_arrival(self, state: _EpisodeState, ts_ms: int) -> None:
        """Process one exogenous informed trader arrival and schedule the next."""
        if not state.halted:
            actions = state.informed_trader.step(ts_ms, state.book, state.fair_process)
            self._execute_exogenous_actions(state, ts_ms, state.informed_trader.agent_id, actions)

        next_delay = state.informed_trader.next_arrival_delay_ms()
        if next_delay is not None and ts_ms + next_delay <= state.episode_duration_ms:
            state.push_event(ts_ms + next_delay, "INFORMED_ARRIVAL")

    def _execute_exogenous_actions(
        self,
        state: _EpisodeState,
        ts_ms: int,
        participant_id: str,
        actions: list[OrderAction],
        side_id_fn: Callable[[Side], str] | None = None,
    ) -> None:
        """Apply NoiseTrader or InformedTrader actions onto the LOB, emitting per action."""
        for action in actions:
            fills: list[Fill] = []
            mutated = False
            if isinstance(action, CancelOrder):
                if state.book.cancel_order(action.order_id) is not None:
                    mutated = True
            elif isinstance(action, CancelAll):
                if state.book.cancel_all(participant_id, side=action.side):
                    mutated = True
            elif isinstance(action, PlaceOrder):
                order_agent_id = side_id_fn(action.side) if side_id_fn is not None else participant_id
                order = Order(
                    order_id=state.next_order_id(participant_id[:3]),
                    agent_id=order_agent_id,
                    side=action.side,
                    price_ticks=action.price_ticks,
                    size=action.size,
                    order_type=action.order_type,
                    timestamp_ms=ts_ms,
                    seq=state.next_seq(),
                    tif=action.tif,
                )
                fills = state.book.submit_order(order)
                if fills:
                    mutated = True
                elif action.order_type == "LIMIT" and action.tif == "GTC":
                    mutated = True

            if fills:
                self._process_fills(state, ts_ms, fills)

            if mutated:
                self._maybe_emit_market_update(state, ts_ms, fills)

    def _handle_agent_action(
        self,
        state: _EpisodeState,
        ts_ms: int,
        agent_id: str,
        action: OrderAction,
    ) -> None:
        """Execute a delayed MarketMaker action upon arrival at the matching engine."""
        all_fills: list[Fill] = []
        mutated = False

        if isinstance(action, CancelOrder):
            resting = state.book.resting_orders_for(agent_id)
            if action.order_id in resting:
                if state.book.cancel_order(action.order_id) is not None:
                    mutated = True
        elif isinstance(action, CancelAll):
            if state.book.cancel_all(agent_id, side=action.side):
                mutated = True
        elif isinstance(action, PlaceOrder):
            if agent_id in state.killed_agents or state.halted:
                rule = "KILL_SWITCH_ARRIVAL" if agent_id in state.killed_agents else "MARKET_HALTED"
                reason = "agent killed" if rule == "KILL_SWITCH_ARRIVAL" else "market halted"
                detail = (
                    f"PlaceOrder({action.side}, {action.price_ticks}, {action.size}) "
                    f"rejected on arrival: {reason}"
                )
                if hasattr(self.risk_manager, "record_arrival_rejection"):
                    violation = self.risk_manager.record_arrival_rejection(
                        agent_id=agent_id,
                        rule=rule,
                        detail=detail,
                        timestamp_ms=ts_ms,
                    )
                else:
                    violation = RiskViolation(
                        timestamp_ms=ts_ms,
                        agent_id=agent_id,
                        rule=rule,
                        action_taken="REJECTED",
                        detail=detail,
                    )
                state.violations_by_agent[agent_id].append(violation)
                return
            order = Order(
                order_id=state.next_order_id(agent_id),
                agent_id=agent_id,
                side=action.side,
                price_ticks=action.price_ticks,
                size=action.size,
                order_type=action.order_type,
                timestamp_ms=ts_ms,
                seq=state.next_seq(),
                tif=action.tif,
            )
            fills = state.book.submit_order(order)
            if fills:
                all_fills.extend(fills)
                mutated = True
            elif action.order_type == "LIMIT" and action.tif == "GTC":
                mutated = True

        if all_fills:
            self._process_fills(state, ts_ms, all_fills)

        if mutated:
            self._maybe_emit_market_update(state, ts_ms, all_fills)

    def _process_fills(self, state: _EpisodeState, ts_ms: int, fills: list[Fill]) -> None:
        """Deliver fills to affected MarketMaker agents and check runtime risk limits."""
        mark_price = self._observable_mark_price(state, fallback_price=fills[-1].price)
        for fill in fills:
            agent = state.agents_by_id.get(fill.agent_id)
            if agent is None:
                continue

            state.fills_by_agent[agent.agent_id].append(fill)
            fill_ev = FillEvent(seq=state.next_seq(), timestamp_ms=ts_ms, fill=fill)

            t0 = time.perf_counter_ns()
            follow_up = agent.on_fill(fill_ev)
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            state.decision_latencies_us[agent.agent_id].append(dt_us)

            self._record_agent_trace(state, agent, ts_ms, event_kind="FILL")

            mtm_pnl = agent.cash + agent.inventory * mark_price
            kill_violation = self.risk_manager.check_post_fill_and_mtm(
                agent_id=agent.agent_id,
                inventory=agent.inventory,
                mtm_pnl=mtm_pnl,
                timestamp_ms=ts_ms,
            )
            if kill_violation is not None:
                state.violations_by_agent[agent.agent_id].append(kill_violation)
                if agent.agent_id not in state.killed_agents:
                    state.killed_agents.add(agent.agent_id)
                    state.book.cancel_all(agent.agent_id)
                    state.kill_switch_events.append(
                        {
                            "timestamp_ms": ts_ms,
                            "agent_id": agent.agent_id,
                            "inventory": agent.inventory,
                            "cash": agent.cash,
                            "mtm_pnl": mtm_pnl,
                            "violations": [kill_violation.detail],
                        }
                    )
            elif agent.agent_id not in state.killed_agents and follow_up:
                self._submit_agent_actions(state, agent, follow_up, ts_ms)

    def _submit_agent_actions(
        self,
        state: _EpisodeState,
        agent: MarketMaker,
        actions: list[OrderAction],
        ts_ms: int,
    ) -> None:
        """Filter MarketMaker actions via RiskManager and enqueue with causal latency."""
        if not actions:
            return

        resting = state.book.resting_orders_for(agent.agent_id)
        mark_price = self._observable_mark_price(state)
        mtm_pnl = agent.cash + agent.inventory * mark_price
        approved, violations = self.risk_manager.filter_actions(
            agent_id=agent.agent_id,
            actions=actions,
            current_inventory=agent.inventory,
            mtm_pnl=mtm_pnl,
            timestamp_ms=ts_ms,
            resting_orders=resting,
            best_bid_ticks=state.book.best_bid(),
            best_ask_ticks=state.book.best_ask(),
        )
        if violations:
            state.violations_by_agent[agent.agent_id].extend(violations)
            if any(v.action_taken == "KILL_SWITCH" for v in violations):
                if agent.agent_id not in state.killed_agents:
                    state.killed_agents.add(agent.agent_id)
                    state.book.cancel_all(agent.agent_id)
                    state.kill_switch_events.append(
                        {
                            "timestamp_ms": ts_ms,
                            "agent_id": agent.agent_id,
                            "inventory": agent.inventory,
                            "cash": agent.cash,
                            "mtm_pnl": mtm_pnl,
                            "violations": [v.detail for v in violations],
                        }
                    )

        if not approved:
            return

        # Preserve intra-batch causal order: cancels arrive no later than new placements
        # emitted in the same agent callback.
        max_cancel_arrival = ts_ms
        has_cancel = any(isinstance(a, (CancelOrder, CancelAll)) for a in approved)
        cancel_arrival = ts_ms + self._sample_latency_ms(state.lat_rng, is_cancel=True)
        if has_cancel:
            max_cancel_arrival = cancel_arrival

        order_arrival = ts_ms + self._sample_latency_ms(state.lat_rng, is_cancel=False)
        if has_cancel and order_arrival < max_cancel_arrival:
            order_arrival = max_cancel_arrival

        for action in approved:
            is_cancel = isinstance(action, (CancelOrder, CancelAll))
            arrival_ts = cancel_arrival if is_cancel else order_arrival
            if arrival_ts <= state.episode_duration_ms:
                state.push_event(arrival_ts, "AGENT_ACTION", (agent.agent_id, action))

    def _maybe_emit_market_update(
        self,
        state: _EpisodeState,
        ts_ms: int,
        fills: list[Fill],
    ) -> None:
        """Emit public MarketDataEvent(s) on fills or non-trade top-N depth changes."""
        current_levels = state.book.top_levels(state.depth_levels)
        levels_changed = current_levels != state.last_top_levels

        if not fills and not levels_changed:
            return

        state.last_top_levels = current_levels
        self._record_series_point(state, ts_ms)

        if fills:
            # Trade-off (`trade_event_granularity: per_taker_fill`): LimitOrderBook.submit_order
            # executes the full incoming order atomically before returning fills, so intermediate
            # intra-sweep depth snapshots are unavailable; each emitted TRADE event carries that
            # specific taker fill's price/size/side alongside the post-order top-of-book depth.
            taker_fills = [f for f in fills if not f.is_maker]
            if self._trade_event_granularity == "per_taker_fill" and taker_fills:
                for tf in taker_fills:
                    self._broadcast_market_data(state, ts_ms, "TRADE", fills, trade_fill=tf)
                return
            self._broadcast_market_data(
                state,
                ts_ms,
                "TRADE",
                fills,
                trade_fill=taker_fills[-1] if taker_fills else fills[-1],
            )
            return

        self._broadcast_market_data(state, ts_ms, "BOOK_UPDATE", [])

    def _broadcast_market_data(
        self,
        state: _EpisodeState,
        ts_ms: int,
        event_type: MarketEventType,
        fills: list[Fill],
        trade_fill: Fill | None = None,
    ) -> None:
        """Send strictly causal MarketDataEvent to every MarketMaker and optionally record replay."""
        bids, asks = state.last_top_levels
        if trade_fill is not None:
            last_trade_ticks: int | None = trade_fill.price_ticks
            last_trade_size: int | None = trade_fill.size
            last_trade_side: Side | None = trade_fill.side
        else:
            last_trade_ticks = fills[-1].price_ticks if fills else state.book.last_trade_price_ticks
            last_trade_size = fills[-1].size if fills else state.book.last_trade_size
            last_trade_side = state.book.last_trade_side

        ev = MarketDataEvent(
            seq=state.next_seq(),
            timestamp_ms=ts_ms,
            event_type=event_type,
            tick_size=state.tick_size,
            bids=bids,
            asks=asks,
            last_trade_price_ticks=last_trade_ticks,
            last_trade_size=last_trade_size,
            last_trade_side=last_trade_side,
            halted=state.halted,
        )

        if state.record_replay:
            self._append_replay_frame(state, ev, fills, trade_fill=trade_fill)

        for agent in state.agents:
            if agent.agent_id in state.killed_agents:
                continue
            t0 = time.perf_counter_ns()
            actions = agent.on_market_data(ev)
            dt_us = (time.perf_counter_ns() - t0) / 1000.0
            state.decision_latencies_us[agent.agent_id].append(dt_us)
            self._submit_agent_actions(state, agent, actions, ts_ms)

    def _observable_mark_price(
        self,
        state: _EpisodeState,
        fallback_price: float | None = None,
    ) -> float:
        """Compute current observable mark price without touching latent fair value."""
        mid_ticks = state.book.mid_ticks()
        if mid_ticks is not None:
            price = mid_ticks * state.tick_size
            state.last_known_mid_price = price
            return price
        if state.book.last_trade_price_ticks is not None:
            return state.book.last_trade_price_ticks * state.tick_size
        if fallback_price is not None:
            return fallback_price
        return state.last_known_mid_price

    def _analysis_fair_value(
        self,
        state: _EpisodeState,
        ts_ms: int,
        *,
        analysis: bool = True,
    ) -> float:
        """Read latent fair value solely for post-hoc diagnostics/series, never live trading."""
        if not analysis:
            raise ValueError("_analysis_fair_value requires analysis=True")
        return state.fair_process.fair_value_at(ts_ms)

    def _record_series_point(self, state: _EpisodeState, ts_ms: int) -> None:
        """Record mid and latent fair-value time series for post-hoc analytics."""
        mid_ticks = state.book.mid_ticks()
        if mid_ticks is not None:
            mid_price = mid_ticks * state.tick_size
            state.last_known_mid_price = mid_price
            state.mid_series.append((ts_ms, mid_price))
        fv = self._analysis_fair_value(state, ts_ms, analysis=True)
        state.fair_series.append((ts_ms, fv))

    def _record_agent_trace(
        self,
        state: _EpisodeState,
        agent: MarketMaker,
        ts_ms: int,
        event_kind: str,
    ) -> None:
        """Record agent inventory, PnL, and active quote diagnostics."""
        mid_ticks = state.book.mid_ticks()
        mid_price = mid_ticks * state.tick_size if mid_ticks is not None else None
        fv = self._analysis_fair_value(state, ts_ms, analysis=True)
        mark = mid_price if mid_price is not None else state.last_known_mid_price
        mtm_pnl = agent.cash + agent.inventory * mark

        resting = state.book.resting_orders_for(agent.agent_id)
        bid_ticks: int | None = None
        ask_ticks: int | None = None
        for ord_obj in resting.values():
            if ord_obj.side == "BUY":
                if bid_ticks is None or ord_obj.price_ticks > bid_ticks:
                    bid_ticks = ord_obj.price_ticks
            else:
                if ask_ticks is None or ord_obj.price_ticks < ask_ticks:
                    ask_ticks = ord_obj.price_ticks

        state.traces_by_agent[agent.agent_id].append(
            AgentTracePoint(
                seq=state.seq,
                timestamp_ms=ts_ms,
                mid_price=mid_price,
                fair_value=fv,
                inventory=agent.inventory,
                cash=agent.cash,
                mtm_pnl=mtm_pnl,
                bid_ticks=bid_ticks,
                ask_ticks=ask_ticks,
                toxicity_signal=agent.last_toxicity_signal,
                event_kind=event_kind,
            )
        )

    def _append_replay_frame(
        self,
        state: _EpisodeState,
        ev: MarketDataEvent,
        fills: list[Fill],
        trade_fill: Fill | None = None,
    ) -> None:
        """Capture an order-book and primary-agent snapshot frame for UI replay."""
        primary = state.agents[0]
        resting = state.book.resting_orders_for(primary.agent_id)
        agent_bid: int | None = None
        agent_ask: int | None = None
        for ord_obj in resting.values():
            if ord_obj.side == "BUY":
                if agent_bid is None or ord_obj.price_ticks > agent_bid:
                    agent_bid = ord_obj.price_ticks
            else:
                if agent_ask is None or ord_obj.price_ticks < agent_ask:
                    agent_ask = ord_obj.price_ticks

        mark = ev.mid_price if ev.mid_price is not None else state.last_known_mid_price
        agent_pnl = primary.cash + primary.inventory * mark

        last_trade: dict[str, Any] | None = None
        rep_fill = trade_fill if trade_fill is not None else (fills[-1] if fills else None)
        if rep_fill is not None:
            last_trade = {
                "price_ticks": rep_fill.price_ticks,
                "price": rep_fill.price,
                "size": rep_fill.size,
                "side": ev.last_trade_side,
            }

        state.replay_frames.append(
            ReplayFrame(
                seq=ev.seq,
                timestamp_ms=ev.timestamp_ms,
                event_type=ev.event_type,
                bids=[
                    {
                        "price_ticks": lvl.price_ticks,
                        "price": lvl.price,
                        "total_size": lvl.total_size,
                        "order_count": lvl.order_count,
                    }
                    for lvl in ev.bids
                ],
                asks=[
                    {
                        "price_ticks": lvl.price_ticks,
                        "price": lvl.price,
                        "total_size": lvl.total_size,
                        "order_count": lvl.order_count,
                    }
                    for lvl in ev.asks
                ],
                last_trade=last_trade,
                agent_bid_ticks=agent_bid,
                agent_ask_ticks=agent_ask,
                agent_inventory=primary.inventory,
                agent_pnl=agent_pnl,
            )
        )

    def _build_result(
        self,
        state: _EpisodeState,
        seed: int,
        regime: str,
        sensitivity: str | None,
    ) -> SimulationResult:
        """Assemble immutable-friendly SimulationResult summary for downstream metrics."""
        end_fv = self._analysis_fair_value(state, state.episode_duration_ms, analysis=True)
        end_mid = state.book.mid_ticks()
        final_mark = (
            end_mid * state.tick_size if end_mid is not None else state.last_known_mid_price
        )

        final_summary = {
            agent.agent_id: {
                "inventory": agent.inventory,
                "cash": agent.cash,
                "mtm_pnl": agent.cash + agent.inventory * final_mark,
                "killed": agent.agent_id in state.killed_agents,
                "num_fills": len(state.fills_by_agent[agent.agent_id]),
            }
            for agent in state.agents
        }

        return SimulationResult(
            seed=seed,
            regime=regime,
            sensitivity=sensitivity,
            config_hash=config_hash(self.config),
            agent_ids=[a.agent_id for a in state.agents],
            fills_by_agent=state.fills_by_agent,
            traces_by_agent=state.traces_by_agent,
            violations_by_agent=state.violations_by_agent,
            kill_switch_events=state.kill_switch_events,
            mid_series=state.mid_series,
            fair_series=state.fair_series,
            replay_frames=state.replay_frames,
            total_events=state.total_events,
            decision_latencies_us=state.decision_latencies_us,
            extra={
                "tick_size": state.tick_size,
                "episode_duration_ms": state.episode_duration_ms,
                "stp_events": state.book.stp_events,
                "book_fill_ledger": list(state.book.fill_ledger),
                "final_fair_value": end_fv,
                "final_mark_price": final_mark,
                "final_summary": final_summary,
            },
        )
