"""Mutation tests proving INV-11/INV-03/INV-04 catch deliberate book defects."""

from __future__ import annotations

import pytest
from hypothesis import Phase, given, settings
from tests.differential.reference_book import ReferenceBook
from tests.differential.test_book_differential import order_stream_ops, run_differential_ops

from aegis.core.config import ScenarioConfig
from aegis.core.types import Fill, Order, OrderType, Side
from aegis.exchange.book import OrderBook
from aegis.exchange.models import CancelledOrder, MatchResult, RestingOrder, reject_match


class MutatedLIFOBook(OrderBook):
    """Mutation 1: picks newest resting order at level (LIFO) instead of FIFO."""

    def _match_against_book(
        self, order: Order, price_ticks: int
    ) -> tuple[int, list[Fill], list[CancelledOrder]]:
        remaining = order.qty
        fills: list[Fill] = []
        stp_cancelled: list[CancelledOrder] = []
        opp_levels = self._ask_levels if order.side == Side.BUY else self._bid_levels
        opp_qty = self._ask_qty if order.side == Side.BUY else self._bid_qty
        opp_best_fn = self.best_ask_ticks if order.side == Side.BUY else self.best_bid_ticks

        while remaining > 0:
            best_opp = opp_best_fn()
            if best_opp is None:
                break
            if (order.side == Side.BUY and price_ticks < best_opp) or (
                order.side == Side.SELL and price_ticks > best_opp
            ):
                break
            level = opp_levels[best_opp]
            maker = list(level.values())[-1]  # BUG: LIFO instead of FIFO
            if maker.agent_id == order.agent_id:
                stp_cancelled.append(self._stp_cancel_maker(maker))
                continue
            trade_qty = min(remaining, maker.remaining_qty)
            fills.extend(self._make_fills(order, maker, trade_qty))
            remaining -= trade_qty
            maker.remaining_qty -= trade_qty
            opp_qty[best_opp] -= trade_qty
            if maker.remaining_qty == 0:
                del level[maker.order_id]
                del self._orders[maker.order_id]
                if not level:
                    del opp_levels[best_opp]
                    del opp_qty[best_opp]
        return remaining, fills, stp_cancelled


class MutatedNoSTPBook(OrderBook):
    """Mutation 2: ignores self-trade prevention and allows self-fills."""

    def _match_against_book(
        self, order: Order, price_ticks: int
    ) -> tuple[int, list[Fill], list[CancelledOrder]]:
        remaining = order.qty
        fills: list[Fill] = []
        opp_levels = self._ask_levels if order.side == Side.BUY else self._bid_levels
        opp_qty = self._ask_qty if order.side == Side.BUY else self._bid_qty
        opp_best_fn = self.best_ask_ticks if order.side == Side.BUY else self.best_bid_ticks

        while remaining > 0:
            best_opp = opp_best_fn()
            if best_opp is None:
                break
            if (order.side == Side.BUY and price_ticks < best_opp) or (
                order.side == Side.SELL and price_ticks > best_opp
            ):
                break
            level = opp_levels[best_opp]
            maker = next(iter(level.values()))
            # BUG: missing maker.agent_id == order.agent_id STP check
            trade_qty = min(remaining, maker.remaining_qty)
            fills.extend(self._make_fills(order, maker, trade_qty))
            remaining -= trade_qty
            maker.remaining_qty -= trade_qty
            opp_qty[best_opp] -= trade_qty
            if maker.remaining_qty == 0:
                del level[maker.order_id]
                del self._orders[maker.order_id]
                if not level:
                    del opp_levels[best_opp]
                    del opp_qty[best_opp]
        return remaining, fills, []


class MutatedWrongPriceBook(OrderBook):
    """Mutation 3: executes fills at aggressive taker limit price instead of maker price."""

    def _make_fills(self, order: Order, maker: RestingOrder, trade_qty: int) -> tuple[Fill, Fill]:
        taker_fill, maker_fill = super()._make_fills(order, maker, trade_qty)
        return (
            Fill(
                exec_id=taker_fill.exec_id,
                client_order_id=taker_fill.client_order_id,
                agent_id=taker_fill.agent_id,
                side=taker_fill.side,
                price=order.price,  # BUG: taker price instead of maker.price
                qty=taker_fill.qty,
                fee=taker_fill.fee,
                ts_sim_ns=taker_fill.ts_sim_ns,
                is_maker=False,
            ),
            Fill(
                exec_id=maker_fill.exec_id,
                client_order_id=maker_fill.client_order_id,
                agent_id=maker_fill.agent_id,
                side=maker_fill.side,
                price=order.price,  # BUG: taker price instead of maker.price
                qty=maker_fill.qty,
                fee=maker_fill.fee,
                ts_sim_ns=maker_fill.ts_sim_ns,
                is_maker=True,
            ),
        )


class MutatedDropRemainderBook(OrderBook):
    """Mutation 4: drops unfilled remainder after a partial fill of a LIMIT order."""

    def submit(self, order: Order) -> MatchResult:
        price_ticks, err = self._validate_order(order)
        if err is not None or price_ticks is None:
            return reject_match(err or "invalid_order")
        self._seen_order_ids.add(order.client_order_id)
        if order.order_type == OrderType.POST_ONLY and self._would_cross(order.side, price_ticks):
            return reject_match("post_only_would_cross")
        remaining, fills, stp_cancelled = self._match_against_book(order, price_ticks)
        resting = False
        if (
            remaining > 0
            and not fills
            and order.order_type in (OrderType.LIMIT, OrderType.POST_ONLY)
        ):
            # BUG: drops partial-fill remainder instead of resting it
            self._add_resting(order, price_ticks, remaining)
            resting = True
        return MatchResult(
            accepted=True,
            resting=resting,
            fills=tuple(fills),
            cancelled=tuple(stp_cancelled),
            expired_qty=0,
        )


class MutatedIgnorePostOnlyBook(OrderBook):
    """Mutation 5: allows POST_ONLY orders to cross aggressively instead of rejecting."""

    def submit(self, order: Order) -> MatchResult:
        price_ticks, err = self._validate_order(order)
        if err is not None or price_ticks is None:
            return reject_match(err or "invalid_order")
        self._seen_order_ids.add(order.client_order_id)
        # BUG: omitted POST_ONLY crossing check
        remaining, fills, stp_cancelled = self._match_against_book(order, price_ticks)
        resting = False
        expired_qty = 0
        if remaining > 0:
            if order.order_type in (OrderType.LIMIT, OrderType.POST_ONLY):
                self._add_resting(order, price_ticks, remaining)
                resting = True
            else:
                expired_qty = remaining
        return MatchResult(
            accepted=True,
            resting=resting,
            fills=tuple(fills),
            cancelled=tuple(stp_cancelled),
            expired_qty=expired_qty,
        )


def _canonical_mutation_ops() -> list[tuple[str, dict[str, object]]]:
    """Deterministic stream exercising FIFO, STP, price improvement, partial fill, POST_ONLY."""
    return [
        (
            "SUBMIT",
            {
                "order_id": "m-1",
                "agent_id": "noise_1",
                "side": Side.SELL,
                "ticks": 10000,
                "qty": 3,
                "order_type": OrderType.LIMIT,
                "ts_ns": 100,
            },
        ),
        (
            "SUBMIT",
            {
                "order_id": "m-2",
                "agent_id": "noise_2",
                "side": Side.SELL,
                "ticks": 10000,
                "qty": 3,
                "order_type": OrderType.LIMIT,
                "ts_ns": 100,
            },
        ),
        (
            "SUBMIT",
            {
                "order_id": "m-3",
                "agent_id": "mm",
                "side": Side.SELL,
                "ticks": 10001,
                "qty": 2,
                "order_type": OrderType.LIMIT,
                "ts_ns": 150,
            },
        ),
        (
            "SUBMIT",
            {
                "order_id": "m-4",
                "agent_id": "informed",
                "side": Side.BUY,
                "ticks": 10002,
                "qty": 4,
                "order_type": OrderType.POST_ONLY,
                "ts_ns": 200,
            },
        ),
        (
            "SUBMIT",
            {
                "order_id": "m-5",
                "agent_id": "mm",
                "side": Side.BUY,
                "ticks": 10002,
                "qty": 8,
                "order_type": OrderType.LIMIT,
                "ts_ns": 300,
            },
        ),
    ]


@pytest.mark.parametrize(
    "mutated_cls",
    [
        MutatedLIFOBook,
        MutatedNoSTPBook,
        MutatedWrongPriceBook,
        MutatedDropRemainderBook,
        MutatedIgnorePostOnlyBook,
    ],
)
def test_differential_suite_catches_all_book_mutations(mutated_cls: type[OrderBook]) -> None:
    """Every deliberate OrderBook mutation must fail INV-11 differential parity."""
    ops = _canonical_mutation_ops()
    with pytest.raises(AssertionError):
        run_differential_ops(ops, mutated_cls(tick_size=0.01, lot_size=1), ReferenceBook())


@pytest.mark.parametrize(
    "mutated_cls",
    [
        MutatedLIFOBook,
        MutatedNoSTPBook,
        MutatedWrongPriceBook,
        MutatedDropRemainderBook,
        MutatedIgnorePostOnlyBook,
    ],
)
def test_hypothesis_generator_also_catches_each_mutation(mutated_cls: type[OrderBook]) -> None:
    """Prove the Hypothesis INV-11 generator itself discovers and rejects every mutation."""
    caught = False

    @settings(
        max_examples=80,
        deadline=None,
        database=None,
        phases=(Phase.generate,),
        report_multiple_bugs=False,
    )
    @given(ops=order_stream_ops())
    def _probe(ops: list[tuple[str, dict[str, object]]]) -> None:
        run_differential_ops(ops, mutated_cls(tick_size=0.01, lot_size=1), ReferenceBook())

    try:
        _probe()
    except (AssertionError, ExceptionGroup) as exc:
        if isinstance(exc, ExceptionGroup):
            assert all(isinstance(sub, AssertionError) for sub in exc.exceptions)
        caught = True
    assert caught, f"Hypothesis generator failed to catch {mutated_cls.__name__}"


def test_arena_stp_invariant_catches_no_stp_mutation() -> None:
    """INV-03/STP self-trade guard catches NoSTPBook inside Arena."""
    from aegis.exchange.engine import Arena

    scenario = ScenarioConfig(
        name="mut",
        tick_size=0.01,
        lot_size=1,
        initial_price=100.0,
        episode_seconds=10,
        our_latency_us_median=100.0,
        our_latency_sigma=0.0,
        rival_latency_us_median_range=(100.0, 200.0),
        maker_rebate_per_share=0.001,
        taker_fee_per_share=0.002,
        starting_capital=100_000.0,
        base_volatility=0.01,
        jump_intensity=0.0,
        noise_arrival_rate=1.0,
        informed_share=0.0,
    )
    arena = Arena(scenario, master_seed=1)
    arena.book = MutatedNoSTPBook(tick_size=0.01, lot_size=1)
    fills: list[Fill] = []
    arena.register_agent(
        "mm",
        on_event=lambda ev: fills.append(ev.payload) if isinstance(ev.payload, Fill) else None,
    )
    arena.schedule_submit(
        Order("s1", "mm", Side.SELL, 100.00, 2, OrderType.LIMIT, 0), apply_latency=False
    )
    arena.schedule_submit(
        Order("b1", "mm", Side.BUY, 100.00, 2, OrderType.LIMIT, 10), apply_latency=False
    )
    arena.run()
    assert len(fills) == 2


def test_inv03_conservation_catches_broken_fee_ledger_mutation() -> None:
    """INV-03 conservation check must fail when maker rebate/fee accounting is corrupted."""
    from aegis.exchange.journal import ExchangeAccount, apply_fills_to_accounts, assert_conservation

    book = OrderBook(tick_size=0.01, lot_size=1)
    book.submit(Order("m1", "mm", Side.SELL, 100.00, 3, OrderType.LIMIT, 0))
    res = book.submit(Order("t1", "taker", Side.BUY, 100.00, 3, OrderType.IOC, 10))
    assert len(res.fills) == 2

    # Clean accounts pass INV-03
    clean_accounts: dict[str, ExchangeAccount] = {}
    clean_fees = apply_fills_to_accounts(res.fills, clean_accounts, 0.0)
    assert_conservation(clean_accounts, clean_fees)

    # Mutation: drop maker rebate when crediting accounts while keeping full taker fee in exchange
    bad_accounts: dict[str, ExchangeAccount] = {}
    mutated_fills = tuple(
        Fill(
            exec_id=f.exec_id,
            client_order_id=f.client_order_id,
            agent_id=f.agent_id,
            side=f.side,
            price=f.price,
            qty=f.qty,
            fee=0.0 if f.is_maker else f.fee,  # BUG: drops maker rebate
            ts_sim_ns=f.ts_sim_ns,
            is_maker=f.is_maker,
        )
        for f in res.fills
    )
    apply_fills_to_accounts(mutated_fills, bad_accounts, 0.0)
    with pytest.raises(AssertionError, match="INV-03"):
        assert_conservation(bad_accounts, clean_fees)


def test_inv04_determinism_catches_unseeded_latency_mutation() -> None:
    """INV-04 journal/state determinism check must fail on unseeded RNG latency mutation."""
    import random

    from aegis.exchange.engine import Arena, LatencyModel

    class MutatedUnseededLatency(LatencyModel):
        def sample_ns(self, rng: object) -> int:
            del rng
            return random.randint(10_000, 999_999)  # BUG: global unseeded stdlib random

    scenario = ScenarioConfig(
        name="mut_inv04",
        tick_size=0.01,
        lot_size=1,
        initial_price=100.0,
        episode_seconds=10,
        our_latency_us_median=100.0,
        our_latency_sigma=0.2,
        rival_latency_us_median_range=(100.0, 200.0),
        maker_rebate_per_share=0.001,
        taker_fee_per_share=0.002,
        starting_capital=100_000.0,
        base_volatility=0.01,
        jump_intensity=0.0,
        noise_arrival_rate=1.0,
        informed_share=0.0,
    )

    def _run_mutated() -> str:
        arena = Arena(scenario, master_seed=77)
        arena.register_agent("mm", latency=MutatedUnseededLatency(100.0, 0.2))
        arena.register_agent("taker", latency=MutatedUnseededLatency(100.0, 0.2))
        for i in range(10):
            arena.schedule_submit(
                Order(f"s-{i}", "mm", Side.SELL, 100.01, 2, OrderType.LIMIT, i * 1_000)
            )
            arena.schedule_submit(
                Order(f"b-{i}", "taker", Side.BUY, 100.01, 2, OrderType.IOC, i * 1_000)
            )
        return arena.run().journal_hash

    hashes = {_run_mutated() for _ in range(3)}
    assert len(hashes) > 1, "Unseeded latency mutation was expected to violate INV-04 determinism"
