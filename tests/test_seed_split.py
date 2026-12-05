"""Invariant INV-13 tests: train, validation, and test seed splits are strictly disjoint."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from aegis.core.config import EvalConfig, SeedRange, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.invariant("INV-13")
def test_default_eval_and_quick_seed_splits_are_disjoint() -> None:
    """Configured train, validation, and test seed ranges must be pairwise disjoint."""
    raw_eval = yaml.safe_load((REPO_ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
    eval_cfg = EvalConfig.model_validate(raw_eval)

    quick_cfg, _ = load_config(REPO_ROOT / "configs" / "quick.yaml")

    for cfg in (eval_cfg, quick_cfg.eval):
        train_set = set(range(cfg.seeds_train.start, cfg.seeds_train.end + 1))
        val_set = set(range(cfg.seeds_val.start, cfg.seeds_val.end + 1))
        test_set = set(range(cfg.seeds_test.start, cfg.seeds_test.end + 1))

        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert cfg.seeds_test.contains(quick_cfg.master_seed)


@pytest.mark.invariant("INV-13")
def test_overlapping_seed_ranges_are_rejected() -> None:
    """Any overlap between train, val, or test seed splits must fail validation."""
    base = yaml.safe_load((REPO_ROOT / "configs" / "eval.yaml").read_text(encoding="utf-8"))
    bad = dict(base)
    bad["seeds_val"] = [999, 1199]

    with pytest.raises(ValidationError, match="disjoint"):
        EvalConfig.model_validate(bad)


def test_reversed_seed_range_rejected() -> None:
    """A SeedRange with end < start must fail validation."""
    with pytest.raises(ValidationError, match="SeedRange"):
        SeedRange(start=100, end=99)
