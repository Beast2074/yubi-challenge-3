"""Replay audit, 3x stress suite, and bootstrap CI helpers for `aegis.eval.runner`."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numba
import numpy as np
import orjson
import pydantic
import yaml

from aegis import __version__
from aegis.core.config import AegisConfig, ScenarioConfig
from aegis.core.hashing import hash_object
from aegis.core.types import Fill, Order, OrderType, Side
from aegis.eval.ablation import execute_parallel_tasks
from aegis.eval.metrics import EpisodeSummary, aggregate_episodes
from aegis.exchange.engine import Arena
from aegis.gateway.replay_gateway import ReplayFillModel, ReplayGateway, frames_from_journal_bytes

REPO_ROOT = Path(__file__).resolve().parents[3]


def git_sha() -> str:
    """Resolve current git commit SHA from env, CLI, or `.git/HEAD`."""
    env_sha = os.environ.get("AEGIS_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except OSError:
        pass
    head_file = REPO_ROOT / ".git" / "HEAD"
    if head_file.is_file():
        head_txt = head_file.read_text(encoding="utf-8").strip()
        if head_txt.startswith("ref: "):
            ref_path = REPO_ROOT / ".git" / head_txt[5:]
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip()
        elif head_txt:
            return head_txt
    return "unknown"


def sha256_file_lf(path: Path) -> str:
    """Return LF-normalized SHA-256 hex digest of `path`."""
    if not path.is_file():
        return "missing"
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_env_metadata() -> dict[str, object]:
    """Capture environment, hardware, Python, library versions, and git state (`env.json`)."""
    in_docker = Path("/.dockerenv").is_file()
    return {
        "aegis_version": __version__,
        "git_sha": git_sha(),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "in_docker": in_docker,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "pydantic": pydantic.__version__,
        "yaml": yaml.__version__,
        "orjson": orjson.__version__,
    }


def write_json(path: Path, payload: object) -> None:
    """Write canonical indented JSON with sorted keys."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(payload, option=orjson.OPT_SORT_KEYS | orjson.OPT_INDENT_2))


def run_replay_verification(cfg: AegisConfig) -> dict[str, object]:
    """Verify deterministic journal replay under both `EXACT` and `CONSERVATIVE` fill models."""
    arena = Arena(cfg.scenario, master_seed=cfg.master_seed)
    arena.register_agent("mm")
    arena.register_agent("taker")
    for i in range(60):
        ts = (i + 1) * 20_000_000
        arena.schedule_submit(
            Order(
                client_order_id=f"rp-m-{i}",
                agent_id="mm",
                side=Side.BUY if i % 2 == 0 else Side.SELL,
                price=99.99 if i % 2 == 0 else 100.01,
                qty=4,
                order_type=OrderType.LIMIT,
                ts_sim_ns=ts,
            ),
            apply_latency=False,
        )
        arena.schedule_submit(
            Order(
                client_order_id=f"rp-t-{i}",
                agent_id="taker",
                side=Side.SELL if i % 2 == 0 else Side.BUY,
                price=99.99 if i % 2 == 0 else 100.01,
                qty=2,
                order_type=OrderType.IOC,
                ts_sim_ns=ts + 1_000_000,
            ),
            apply_latency=False,
        )
    arena.run()
    frames = frames_from_journal_bytes(
        arena.journal.journal_bytes(), tick_size=cfg.scenario.tick_size
    )

    def _run_model(mode: ReplayFillModel) -> tuple[int, int, str]:
        gw = ReplayGateway(agent_id="replay_mm", frames=frames, fill_model=mode)
        fills: list[Fill] = []
        for idx, fr in enumerate(frames[:40]):
            gw.step_to(fr.ts_sim_ns)
            if idx % 2 == 0:
                gw.submit(
                    Order(
                        client_order_id=f"q-{idx}",
                        agent_id="replay_mm",
                        side=Side.BUY,
                        price=99.99,
                        qty=2,
                        order_type=OrderType.POST_ONLY,
                        ts_sim_ns=fr.ts_sim_ns,
                    )
                )
                gw.submit(
                    Order(
                        client_order_id=f"qa-{idx}",
                        agent_id="replay_mm",
                        side=Side.SELL,
                        price=100.01,
                        qty=2,
                        order_type=OrderType.POST_ONLY,
                        ts_sim_ns=fr.ts_sim_ns,
                    )
                )
            for ev in gw.poll_events():
                if isinstance(ev.payload, Fill):
                    fills.append(ev.payload)
        digest = hash_object([(f.exec_id, f.qty, f.price) for f in fills])
        return len(fills), sum(f.qty for f in fills), digest

    ex_n, ex_sh, ex_h = _run_model(ReplayFillModel.EXACT)
    ex_n2, ex_sh2, ex_h2 = _run_model(ReplayFillModel.EXACT)
    co_n, co_sh, co_h = _run_model(ReplayFillModel.CONSERVATIVE)
    return {
        "frames_count": len(frames),
        "exact_fills": ex_n,
        "exact_shares": ex_sh,
        "exact_digest": ex_h,
        "exact_deterministic": ex_h == ex_h2 and ex_n == ex_n2 and ex_sh == ex_sh2,
        "conservative_fills": co_n,
        "conservative_shares": co_sh,
        "conservative_digest": co_h,
        "conservative_le_exact": co_sh <= ex_sh,
    }


def run_stress_suite(cfg: AegisConfig, *, output_dir: Path) -> dict[str, object]:
    """Execute 3x arrival/volatility stress suite across risky test scenarios."""
    base_d = cfg.model_dump(mode="python")
    stress_names = ("volatile", "high_informed", "ood_stress")
    seeds = list(range(cfg.eval.seeds_test.start, cfg.eval.seeds_test.start + 10))
    tasks: list[tuple[str, dict[str, Any], dict[str, Any], int, int]] = []
    for name in stress_names:
        sc_raw = yaml.safe_load(
            (REPO_ROOT / "configs" / "scenarios" / f"{name}.yaml").read_text(encoding="utf-8")
        )
        sc = ScenarioConfig.model_validate(sc_raw)
        stressed = sc.model_copy(
            update={
                "noise_arrival_rate": sc.noise_arrival_rate * 3.0,
                "base_volatility": min(0.25, sc.base_volatility * 1.5),
                "jump_intensity": sc.jump_intensity * 2.0,
            }
        )
        for s in seeds:
            tasks.append(("A5", stressed.model_dump(mode="python"), base_d, s, 60))

    episodes = execute_parallel_tasks(tasks)
    by_scen: dict[str, list[EpisodeSummary]] = {n: [] for n in stress_names}
    for ep in episodes:
        by_scen[ep.scenario].append(ep)
    groups = [aggregate_episodes("A5_3x_stress", n, by_scen[n]).to_dict() for n in stress_names]
    max_inv = max(e.max_abs_inventory for e in episodes)
    out = {
        "mode": "stress_3x",
        "q_max": cfg.risk.q_max,
        "max_observed_abs_inventory": max_inv,
        "invariant_inv01_ok": max_inv <= cfg.risk.q_max,
        "episodes_run": len(episodes),
        "groups": groups,
    }
    write_json(output_dir / "stress_summary.json", out)
    return out


def bootstrap_mean_ci95(values: list[float], *, n_resamples: int = 10_000) -> tuple[float, float]:
    """Return percentile 95% bootstrap CI around sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)
