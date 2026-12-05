"""Auto-discovery registry for drop-in rival `BaseAgent` subclasses."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from pathlib import Path

from aegis.agents.base import BaseAgent
from aegis.agents.baselines import FixedASMM, PennyJumper, SymmetricMM


def discover_rival_classes() -> dict[str, type[BaseAgent]]:
    """Discover all rival agent classes dynamically from `aegis.agents.rivals` + baselines."""
    registry: dict[str, type[BaseAgent]] = {
        "SymmetricMM": SymmetricMM,
        "FixedASMM": FixedASMM,
        "PennyJumper": PennyJumper,
    }
    pkg_dir = Path(__file__).resolve().parent
    for mod_info in pkgutil.iter_modules([str(pkg_dir)]):
        if mod_info.name.startswith("_") or mod_info.name == "registry":
            continue
        mod = importlib.import_module(f"aegis.agents.rivals.{mod_info.name}")
        for name, obj in inspect.getmembers(mod, inspect.isclass):
            if (
                issubclass(obj, BaseAgent)
                and obj is not BaseAgent
                and obj.__module__ == mod.__name__
            ):
                registry[name] = obj
    return registry
