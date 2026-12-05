"""Exchange gateway interfaces, simulator binding, and fault-injection wrappers."""

from aegis.gateway.base import ExchangeGateway
from aegis.gateway.faults import FaultConfig, FaultInjectingGateway
from aegis.gateway.sim_gateway import SimGateway

__all__ = [
    "ExchangeGateway",
    "FaultConfig",
    "FaultInjectingGateway",
    "SimGateway",
]
