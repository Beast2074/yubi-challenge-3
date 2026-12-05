"""Event-sourced append-only exchange journal and deterministic replay.

Invariants:
    - Same event stream produces byte-identical NDJSON lines and `journal_hash`.
    - `replay_journal()` reconstructs the exchange `OrderBook` and agent ledgers from
      recorded arrival commands and reproduces an identical `state_hash`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from aegis.core.hashing import (
    GENESIS_HASH,
    chain_hash,
    hash_object,
    sha256_hex,
)
from aegis.core.types import Order, OrderType, Side
from aegis.exchange.book import OrderBook


@dataclass(frozen=True, slots=True)
class JournalRecord:
    """Single immutable event-sourced journal record."""

    seq: int
    ts_sim_ns: int
    kind: str
    payload: dict[str, Any]
    rolling_hash: str


@dataclass(slots=True)
class ExchangeAccount:
    """Exchange-side truth ledger for one participant."""

    inventory: int = 0
    cash: float = 0.0


@dataclass(frozen=True, slots=True)
class ReplaySummary:
    """Outcome of replaying an event-sourced exchange journal."""

    events_replayed: int
    fills_verified: int
    journal_hash: str
    state_hash: str
    fees_collected: float


def compute_exchange_state_hash(
    book: OrderBook,
    accounts: dict[str, ExchangeAccount],
    fees_collected: float,
) -> str:
    """Compute canonical SHA-256 digest of complete exchange book and ledger state."""
    payload = {
        "book": book.state_repr(),
        "accounts": {
            agent_id: {
                "inventory": acc.inventory,
                "cash": round(acc.cash, 10),
            }
            for agent_id, acc in sorted(accounts.items())
        },
        "fees_collected": round(fees_collected, 10),
    }
    return hash_object(payload)


def apply_fills_to_accounts(
    fills: tuple[Any, ...],
    accounts: dict[str, ExchangeAccount],
    fees_collected: float,
) -> float:
    """Apply matched `Fill` records to exchange-side ledgers and return new fees total."""
    updated_fees = fees_collected
    for fill in fills:
        acc = accounts.setdefault(fill.agent_id, ExchangeAccount())
        notional = fill.qty * fill.price
        if fill.side == Side.BUY:
            acc.inventory += fill.qty
            acc.cash -= notional + fill.fee
        else:
            acc.inventory -= fill.qty
            acc.cash += notional - fill.fee
        updated_fees += fill.fee
    return updated_fees


def assert_conservation(accounts: dict[str, ExchangeAccount], fees_collected: float) -> None:
    """Assert INV-03 conservation: sum(inventory) == 0 and sum(cash) + fees == 0."""
    total_inv = sum(acc.inventory for acc in accounts.values())
    if total_inv != 0:
        raise AssertionError(f"INV-03 conservation failed: sum(inventory)={total_inv} != 0")
    total_cash_plus_fees = sum(acc.cash for acc in accounts.values()) + fees_collected
    scale = max(1.0, abs(fees_collected), *(abs(a.cash) for a in accounts.values()))
    if abs(total_cash_plus_fees) > 1e-8 * scale:
        raise AssertionError(
            f"INV-03 conservation failed: sum(cash)+fees={total_cash_plus_fees:.12g}"
        )


class EventJournal:
    """Append-only canonical NDJSON journal with rolling hash chain."""

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._records: list[JournalRecord] = []
        self._lines: list[bytes] = []
        self._rolling_hash: str = GENESIS_HASH
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"")

    @property
    def records(self) -> tuple[JournalRecord, ...]:
        """Return all recorded journal entries in sequence order."""
        return tuple(self._records)

    @property
    def rolling_hash(self) -> str:
        """Return current rolling chain hash over all recorded entries."""
        return self._rolling_hash

    def journal_bytes(self) -> bytes:
        """Return exact NDJSON bytes for the full journal."""
        return b"".join(self._lines)

    def journal_hash(self) -> str:
        """Return SHA-256 digest of the canonical NDJSON journal bytes."""
        return sha256_hex(self.journal_bytes())

    def append(self, *, ts_sim_ns: int, kind: str, payload: dict[str, Any]) -> JournalRecord:
        """Append one deterministic event record and advance rolling hash."""
        seq = len(self._records) + 1
        body = {"seq": seq, "ts_sim_ns": ts_sim_ns, "kind": kind, "payload": payload}
        body_bytes = orjson.dumps(body, option=orjson.OPT_SORT_KEYS | orjson.OPT_SERIALIZE_NUMPY)
        next_hash = sha256_hex(self._rolling_hash.encode("ascii") + b":" + body_bytes)
        record = JournalRecord(
            seq=seq,
            ts_sim_ns=ts_sim_ns,
            kind=kind,
            payload=payload,
            rolling_hash=next_hash,
        )
        wire = {**body, "rolling_hash": next_hash}
        line = orjson.dumps(wire, option=orjson.OPT_SORT_KEYS | orjson.OPT_SERIALIZE_NUMPY) + b"\n"
        self._records.append(record)
        self._lines.append(line)
        self._rolling_hash = next_hash
        if self._path is not None:
            with self._path.open("ab") as fh:
                fh.write(line)
        return record


def _order_from_payload(payload: dict[str, Any]) -> Order:
    return Order(
        client_order_id=str(payload["client_order_id"]),
        agent_id=str(payload["agent_id"]),
        side=Side(str(payload["side"])),
        price=float(payload["price"]),
        qty=int(payload["qty"]),
        order_type=OrderType(str(payload["order_type"])),
        ts_sim_ns=int(payload["ts_sim_ns"]),
    )


def replay_journal(
    raw_bytes: bytes,
    *,
    tick_size: float,
    lot_size: int,
    maker_rebate_per_share: float,
    taker_fee_per_share: float,
) -> ReplaySummary:
    """Rebuild exchange book and ledgers from NDJSON journal bytes and verify invariants."""
    book = OrderBook(
        tick_size=tick_size,
        lot_size=lot_size,
        maker_rebate_per_share=maker_rebate_per_share,
        taker_fee_per_share=taker_fee_per_share,
    )
    accounts: dict[str, ExchangeAccount] = {}
    fees_collected = 0.0
    rolling = GENESIS_HASH
    events_replayed = 0
    fills_verified = 0

    for line in raw_bytes.splitlines():
        if not line.strip():
            continue
        rec = orjson.loads(line)
        body = {
            "seq": rec["seq"],
            "ts_sim_ns": rec["ts_sim_ns"],
            "kind": rec["kind"],
            "payload": rec["payload"],
        }
        expected_hash = chain_hash(rolling, body)
        if rec["rolling_hash"] != expected_hash:
            raise ValueError(
                f"Corrupted journal at seq={rec['seq']}: expected {expected_hash}, "
                f"got {rec['rolling_hash']}"
            )
        rolling = expected_hash
        events_replayed += 1

        kind = str(rec["kind"])
        payload: dict[str, Any] = rec["payload"]
        if kind == "REGISTER_AGENT":
            accounts.setdefault(str(payload["agent_id"]), ExchangeAccount())
        elif kind == "SUBMIT":
            res = book.submit(_order_from_payload(payload["order"]))
            if res.accepted != payload["accepted"] or res.resting != payload["resting"]:
                raise ValueError(f"Replay submit status mismatch at seq={rec['seq']}")
            fees_collected = apply_fills_to_accounts(res.fills, accounts, fees_collected)
            fills_verified += len(res.fills)
            expected_fills = [
                {"exec_id": f.exec_id, "qty": f.qty, "price": f.price} for f in res.fills
            ]
            if expected_fills != payload["fills"]:
                raise ValueError(f"Replay fill mismatch at seq={rec['seq']}")
        elif kind == "CANCEL":
            cres = book.cancel(str(payload["order_id"]))
            if cres.accepted != payload["accepted"]:
                raise ValueError(f"Replay cancel status mismatch at seq={rec['seq']}")
        elif kind == "REPLACE":
            rep = book.replace(
                str(payload["old_order_id"]),
                _order_from_payload(payload["new_order"]),
            )
            if rep.accepted != payload["accepted"]:
                raise ValueError(f"Replay replace status mismatch at seq={rec['seq']}")
            if rep.match_result is not None:
                fees_collected = apply_fills_to_accounts(
                    rep.match_result.fills, accounts, fees_collected
                )
                fills_verified += len(rep.match_result.fills)
                expected_fills = [
                    {"exec_id": f.exec_id, "qty": f.qty, "price": f.price}
                    for f in rep.match_result.fills
                ]
                if expected_fills != payload["fills"]:
                    raise ValueError(f"Replay replace fill mismatch at seq={rec['seq']}")
        assert_conservation(accounts, fees_collected)

    return ReplaySummary(
        events_replayed=events_replayed,
        fills_verified=fills_verified,
        journal_hash=sha256_hex(raw_bytes),
        state_hash=compute_exchange_state_hash(book, accounts, fees_collected),
        fees_collected=fees_collected,
    )
