"""Structured JSON-lines logging via structlog + orjson.

Invariants:
    - Every log record includes: `ts_sim_ns`, `run_id`, `seed`, `component`, `level`, `event`.
    - `ts_wall` is emitted strictly when `live_mode=True` and omitted in simulation mode.
    - Never uses `print()`.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, TextIO, cast

import orjson
import structlog

from aegis.core.clock import Clock


def _orjson_dumps(event_dict: dict[str, Any], **_: Any) -> str:
    """Serialize log record dict to UTF-8 JSON using `orjson`."""
    return orjson.dumps(
        event_dict,
        option=orjson.OPT_SORT_KEYS | orjson.OPT_SERIALIZE_NUMPY,
    ).decode("utf-8")


def configure_logging(
    *,
    clock: Clock,
    run_id: str,
    seed: int,
    component: str = "aegis",
    live_mode: bool = False,
    stream: TextIO | None = None,
    level: int = logging.INFO,
) -> structlog.stdlib.BoundLogger:
    """Create a structured JSON logger bound to deterministic simulation context."""
    target_stream = stream if stream is not None else sys.stdout

    def _inject_required_fields(
        _logger: Any,
        _method_name: str,
        event_dict: dict[str, Any],
    ) -> dict[str, Any]:
        event_dict["ts_sim_ns"] = clock.now_ns()
        event_dict["run_id"] = run_id
        event_dict["seed"] = seed
        event_dict.setdefault("component", component)
        if live_mode:
            event_dict["ts_wall"] = time.time_ns()
        return event_dict

    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        _inject_required_fields,
        structlog.processors.JSONRenderer(serializer=_orjson_dumps),
    ]

    logger = structlog.wrap_logger(
        structlog.PrintLogger(file=target_stream),
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        cache_logger_on_first_use=False,
    )
    return cast(structlog.stdlib.BoundLogger, logger)
