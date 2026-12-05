"""Property-based tests for exchange conservation (INV-03) and determinism (INV-04)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from hypothesis import event, given, settings
from hypothesis import strategies as st

from aegis.core.config import ScenarioConfig
from aegis.core.types import Fill, Order, OrderType, Side
from aegis.exchange.engine import Arena, LatencyModel
from aegis.exchange.journal import assert_conservation, replay_journal

AGENTS = ("mm", "noise_1", "noise_2", "informed")
ORDER_TYPES = (OrderType.LIMIT, OrderType.IOC, OrderType.POST_ONLY)

_ARENA_COUNTS: Counter[str] = Counter()


def _scenario() -> ScenarioConfig:
    return ScenarioConfig(
        name="prop_test",
        tick_size=0.01,
        lot_size=1,
        initial_price=100.0,
        episode_seconds=60,
        our_latency_us_median=200.0,
        our_latency_sigma=0.3,
        rival_latency_us_median_range=(150.0, 400.0),
        maker_rebate_per_share=0.001,
        taker_fee_per_share=0.002,
        starting_capital=100_000.0,
        base_volatility=0.015,
        jump_intensity=0.05,
        noise_arrival_rate=10.0,
        informed_share=0.1,
    )


@st.composite
def arena_schedule(draw: st.DrawFn) -> tuple[int, float, list[tuple[str, dict[str, object]]]]:
    """Generate deterministic multi-agent event schedule with random latencies & ties."""
    seed = draw(st.integers(min_value=0, max_value=50_000))
    sigma = draw(st.sampled_from([0.0, 0.4]))
    n_events = draw(st.integers(min_value=25, max_value=75))
    events: list[tuple[str, dict[str, object]]] = []
    known_ids: list[str] = []
    send_ns = 0
    oid_counter = 0

    for _ in range(n_events):
        if draw(st.booleans()):
            send_ns += draw(st.integers(min_value=0, max_value=500_000))
        kind = draw(st.sampled_from(["SUBMIT", "SUBMIT", "SUBMIT", "CANCEL", "REPLACE"]))
        if kind == "CANCEL" and known_ids:
            events.append(
                (
                    "CANCEL",
                    {
                        "agent_id": draw(st.sampled_from(AGENTS)),
                        "order_id": draw(st.sampled_from([*known_ids, "nonexistent"])),
                        "ts_ns": send_ns,
                    },
                )
            )
            continue
        if kind == "REPLACE" and known_ids:
            oid_counter += 1
            new_id = f"ev-{oid_counter}"
            known_ids.append(new_id)
            events.append(
                (
                    "REPLACE",
                    {
                        "old_id": draw(st.sampled_from(known_ids[:-1])),
                        "new_id": new_id,
                        "agent_id": draw(st.sampled_from(AGENTS)),
                        "side": draw(st.sampled_from([Side.BUY, Side.SELL])),
                        "ticks": draw(st.integers(min_value=9995, max_value=10005)),
                        "qty": draw(st.integers(min_value=1, max_value=10)),
                        "order_type": draw(st.sampled_from(ORDER_TYPES)),
                        "ts_ns": send_ns,
                    },
                )
            )
            continue

        oid_counter += 1
        oid = f"ev-{oid_counter}"
        known_ids.append(oid)
        events.append(
            (
                "SUBMIT",
                {
                    "order_id": oid,
                    "agent_id": draw(st.sampled_from(AGENTS)),
                    "side": draw(st.sampled_from([Side.BUY, Side.SELL])),
                    "ticks": draw(st.integers(min_value=9995, max_value=10005)),
                    "qty": draw(st.integers(min_value=1, max_value=12)),
                    "order_type": draw(st.sampled_from(ORDER_TYPES)),
                    "ts_ns": send_ns,
                },
            )
        )
    return seed, sigma, events


def _populate_arena(
    scenario: ScenarioConfig,
    seed: int,
    sigma: float,
    events: list[tuple[str, dict[str, object]]],
    journal_path: Path | None = None,
) -> tuple[Arena, list[Fill]]:
    arena = Arena(scenario, master_seed=seed, journal_path=journal_path)
    recorded_fills: list[Fill] = []
    for agent_id in AGENTS:
        arena.register_agent(
            agent_id,
            latency=LatencyModel(median_us=150.0, sigma=sigma),
            on_event=lambda ev: (
                recorded_fills.append(ev.payload) if isinstance(ev.payload, Fill) else None
            ),
        )

    for kind, data in events:
        if kind == "SUBMIT":
            arena.schedule_submit(
                Order(
                    client_order_id=str(data["order_id"]),
                    agent_id=str(data["agent_id"]),
                    side=data["side"],  # type: ignore[arg-type]
                    price=round(int(data["ticks"]) * 0.01, 2),  # type: ignore[call-overload]
                    qty=int(data["qty"]),  # type: ignore[call-overload]
                    order_type=data["order_type"],  # type: ignore[arg-type]
                    ts_sim_ns=int(data["ts_ns"]),  # type: ignore[call-overload]
                )
            )
        elif kind == "CANCEL":
            arena.schedule_cancel(
                str(data["agent_id"]),
                str(data["order_id"]),
                int(data["ts_ns"]),  # type: ignore[call-overload]
            )
        else:
            arena.schedule_replace(
                str(data["old_id"]),
                Order(
                    client_order_id=str(data["new_id"]),
                    agent_id=str(data["agent_id"]),
                    side=data["side"],  # type: ignore[arg-type]
                    price=round(int(data["ticks"]) * 0.01, 2),  # type: ignore[call-overload]
                    qty=int(data["qty"]),  # type: ignore[call-overload]
                    order_type=data["order_type"],  # type: ignore[arg-type]
                    ts_sim_ns=int(data["ts_ns"]),  # type: ignore[call-overload]
                ),
            )
    return arena, recorded_fills


def _classify_journal_events(arena: Arena, counts: Counter[str] | None = None) -> None:
    """Inspect Arena journal records and emit Hypothesis event labels."""
    labels: set[str] = set()
    prev_ts: int | None = None
    accepted_qty: dict[str, int] = {}
    filled_qty: Counter[str] = Counter()

    for rec in arena.journal.records:
        if rec.kind == "REGISTER_AGENT":
            continue
        if prev_ts is not None and rec.ts_sim_ns == prev_ts:
            labels.add("equal_timestamp_tie")
        prev_ts = rec.ts_sim_ns

        p = rec.payload
        if rec.kind == "SUBMIT":
            order_d = p["order"]
            oid = str(order_d["client_order_id"])
            if order_d["order_type"] == "IOC":
                labels.add("ioc")
            if not p["accepted"] and p.get("reject_reason") == "post_only_would_cross":
                labels.add("post_only_reject")
            if p["accepted"]:
                accepted_qty[oid] = int(order_d["qty"])
            if int(p.get("stp_cancelled", 0)) > 0:
                labels.add("self_trade_prevention")
            fills = p["fills"]
            if fills:
                if len({f["price"] for f in fills}) >= 2:
                    labels.add("multi_level_sweep")
                taker_qty = sum(int(f["qty"]) for f in fills if str(f["exec_id"]).endswith("-T"))
                if taker_qty < int(order_d["qty"]):
                    labels.add("partial_fill")
                for f in fills:
                    filled_qty[oid] += int(f["qty"]) if str(f["exec_id"]).endswith("-T") else 0
        elif rec.kind == "CANCEL":
            oid = str(p["order_id"])
            if not p["accepted"] and oid in accepted_qty and filled_qty[oid] >= accepted_qty[oid]:
                labels.add("cancel_already_filled")
        elif rec.kind == "REPLACE" and p["accepted"]:
            labels.add("cancel_replace")

    for lbl in sorted(labels):
        event(lbl)
        if counts is not None:
            counts[lbl] += 1


@pytest.mark.invariant("INV-03")
@settings(max_examples=500, deadline=None)
@given(sched=arena_schedule())
def test_arena_conservation_every_event(
    sched: tuple[int, float, list[tuple[str, dict[str, object]]]],
) -> None:
    """INV-03: sum(inventory)==0 and sum(cash)+fees==0 hold after every single event."""
    seed, sigma, events = sched
    arena, fills = _populate_arena(_scenario(), seed, sigma, events)
    while arena.step():
        assert_conservation(arena.accounts, arena.fees_collected)
    assert len({f.exec_id for f in fills}) == len(fills)
    # Zero self-trades: each trade pair (trd-N-T, trd-N-M) involves two distinct agents
    by_trade: dict[str, set[str]] = {}
    for f in fills:
        trd_key = f.exec_id.rsplit("-", 1)[0]
        by_trade.setdefault(trd_key, set()).add(f.agent_id)
    assert all(len(agents) == 2 for agents in by_trade.values())
    _classify_journal_events(arena, _ARENA_COUNTS)


@pytest.mark.invariant("INV-04")
@settings(max_examples=500, deadline=None)
@given(sched=arena_schedule())
def test_arena_determinism_and_journal_replay(
    sched: tuple[int, float, list[tuple[str, dict[str, object]]]],
) -> None:
    """INV-04: Identical seed+config gives identical journal hash and replay state hash."""
    seed, sigma, events = sched
    scenario = _scenario()
    arena_a, _ = _populate_arena(scenario, seed, sigma, events)
    arena_b, _ = _populate_arena(scenario, seed, sigma, events)

    res_a = arena_a.run()
    res_b = arena_b.run()

    assert arena_a.journal.journal_bytes() == arena_b.journal.journal_bytes()
    assert res_a.journal_hash == res_b.journal_hash
    assert res_a.state_hash == res_b.state_hash

    replay = replay_journal(
        arena_a.journal.journal_bytes(),
        tick_size=scenario.tick_size,
        lot_size=scenario.lot_size,
        maker_rebate_per_share=scenario.maker_rebate_per_share,
        taker_fee_per_share=scenario.taker_fee_per_share,
    )
    assert replay.journal_hash == res_a.journal_hash
    assert replay.state_hash == res_a.state_hash
    assert replay.fills_verified == res_a.total_fills
    _classify_journal_events(arena_a)


def test_arena_stream_covers_all_case_classes() -> None:
    """Prove Arena property streams exercise all non-vacuous exchange scenarios."""
    if sum(_ARENA_COUNTS.values()) == 0:
        test_arena_conservation_every_event()
    for lbl in (
        "partial_fill",
        "multi_level_sweep",
        "ioc",
        "post_only_reject",
        "self_trade_prevention",
        "cancel_already_filled",
        "cancel_replace",
        "equal_timestamp_tie",
    ):
        assert _ARENA_COUNTS[lbl] >= 25, (
            f"Expected >=25 Arena occurrences of {lbl!r}, got {_ARENA_COUNTS[lbl]}"
        )
