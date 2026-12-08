"""Types shared by every module. Binary contracts pay 1 or 0. Prices are floats in (0, 1); sizes are whole shares."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum


class Side(Enum):
    BUY = 1
    SELL = -1


class Priority(IntEnum):
    """Lower value is sent first."""
    URGENT = 0
    CANCEL = 1
    MAKER = 2


class Status(Enum):
    OK = "ok"              # accepted; fills are in Ack.filled
    REJECTED = "rejected"  # certainly not live
    UNKNOWN = "unknown"    # timeout or 5xx: it may or may not be live


@dataclass(frozen=True)
class Market:
    """One contract. Contracts of the same race are mutually exclusive: at most one pays 1."""
    id: str
    race: str


@dataclass(frozen=True)
class Order:
    key: str               # idempotency key: sending the same key twice never creates two orders
    market: str
    side: Side
    price: float
    size: int
    expires_at: float      # exchange clock, seconds
    epoch: int = 0         # fencing token of the lease holder that created it


@dataclass(frozen=True)
class Ack:
    key: str
    status: Status
    filled: int = 0
    avg_price: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class Quote:
    """Best bid and ask; None means that side is empty."""
    bid: float | None
    ask: float | None
    bid_size: int = 0
    ask_size: int = 0


@dataclass
class Portfolio:
    cash: float
    positions: dict[str, int] = field(default_factory=dict)   # market id -> signed shares
