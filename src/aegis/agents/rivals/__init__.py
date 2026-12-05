"""Drop-in rival agent directory auto-discovered by the evaluation arena."""

from aegis.agents.rivals.registry import discover_rival_classes
from aegis.agents.rivals.skewed_rival import SkewedRivalMM
from aegis.agents.rivals.tight_spread import TightSpreadRivalMM

__all__ = ["SkewedRivalMM", "TightSpreadRivalMM", "discover_rival_classes"]
