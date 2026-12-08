"""One trading node at a time, using a lease in a shared store.

Two nodes run so that one can take over from the other. If both traded at once, each would spend the same risk limits.

How it works
    The store holds one record: who holds the lease, until when, and an epoch. The holder keeps renewing it. A standby
    may take it only after it expires or is released, and every takeover raises the epoch by one.
    The holder stops trading `margin` seconds before the expiry written in the store. If it cannot reach the store it
    cannot renew, so it stops by itself while the lease still blocks everyone else.

What the lease needs: bounded clock skew
    Each node compares the expiry with its own clock. If every clock stays within `e` seconds of real time, two clocks
    differ by at most 2e, so `margin` must exceed 2e. Worst case: the holder's clock is e slow, so it stops at real
    time expiry - margin + e, while the standby's is e fast, so it takes over at expiry - e. The first comes before
    the second only when margin > 2e.
    Use a clock the nodes share, such as NTP-synchronised wall time. A per-machine monotonic clock has no common zero.

Why the exchange must also check the epoch
    The lease controls who may decide to send, not when an order arrives. A process can pass `may_trade()`, freeze
    (garbage collection, a suspended VM), and send after another node took over. A suspended VM can also wake with an
    old clock and believe its lease is still good until its next successful `tick()`. No check inside the node can
    close that gap, so every order carries its epoch and the exchange rejects an epoch older than the newest it has
    seen. This is called a fencing token.

What the fence still leaves open
    The exchange learns of a new epoch only from the first order that carries it. Between the takeover and that order,
    a late order from the old holder is still accepted. Short order expiries limit how late it can be. The fence also
    does nothing about orders already resting on the book: the new holder has to cancel those or let them expire.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, replace


class StoreUnavailable(Exception):
    """The store did not answer. A write that raised this may or may not have been applied."""


@dataclass(frozen=True)
class Lease:
    holder: str | None = None   # None: never held, or released
    epoch: int = 0
    expires_at: float = 0.0


class LeaseStore:
    """In-memory stand-in for any database with an atomic conditional write."""

    def __init__(self) -> None:
        self._lease = Lease()
        self._lock = threading.Lock()

    def read(self) -> Lease:
        with self._lock:
            return self._lease

    def compare_and_swap(self, expected: Lease, new: Lease) -> bool:
        """Write `new` only if the record is still `expected`. Of two racing writers, exactly one gets True."""
        with self._lock:
            if self._lease != expected:
                return False
            # Enforced here as well as in the keeper: the fence is worthless if two tenures can share an epoch.
            changes_hands = new.holder is not None and new.holder != expected.holder
            if new.epoch < expected.epoch or (changes_hands and new.epoch == expected.epoch):
                raise ValueError("a new holder needs a higher epoch, and the epoch never goes down")
            self._lease = new
            return True


class LeaseKeeper:
    """One node's view of the lease. Call `tick()` well within every `ttl - margin` seconds, or trading pauses.

    Check `may_trade()` right before each send, and stamp each order with `epoch` when it is created.
    """

    def __init__(self, store: LeaseStore, node: str, clock: Callable[[], float], ttl: float, margin: float) -> None:
        if not 0 < margin < ttl:
            raise ValueError("need 0 < margin < ttl")
        self._store = store
        self._node = node
        self._clock = clock
        self._ttl = ttl
        self._margin = margin
        self._lease: Lease | None = None     # our lease as last confirmed by the store
        self._stand_back_until = float("-inf")

    @property
    def epoch(self) -> int:
        """Fencing token for new orders; 0 when this node holds no lease."""
        return self._lease.epoch if self._lease else 0

    def may_trade(self) -> bool:
        """Local check, no store call, so it stays correct while the store is down."""
        return self._lease is not None and self._clock() < self._lease.expires_at - self._margin

    def tick(self) -> bool:
        """Renew our lease, or take a free one. Returns `may_trade()`."""
        # Read before the store calls: a slow store must shorten our lease, never lengthen it.
        now = self._clock()
        try:
            self._renew_or_acquire(now)
        except StoreUnavailable:
            pass   # keep only what was confirmed earlier; may_trade() runs out by itself
        return self.may_trade()

    def release(self) -> bool:
        """Give the lease up so a standby can take it at once. True if the store confirmed it.

        Stop sending and settle in-flight orders first: the next holder does not wait for them. This node then stands
        back for one ttl, otherwise its own next tick could win the lease straight back.
        """
        mine, self._lease = self._lease, None   # stop trading before anyone else can start
        if mine is None:
            return False
        self._stand_back_until = self._clock() + self._ttl
        try:
            current = self._store.read()
            if not self._same_tenure(current, mine):
                return False
            return self._store.compare_and_swap(current, replace(current, holder=None))
        except StoreUnavailable:
            return False   # the standby waits for the expiry instead

    def _renew_or_acquire(self, now: float) -> None:
        current = self._store.read()
        if self._lease is not None and not self._same_tenure(current, self._lease):
            self._lease = None   # someone took over while we were away

        if self._lease is not None and now < current.expires_at:
            # max(): if our clock stepped back, a renewal must not shorten the lease. We might miss the reply and go
            # on trusting the older, later expiry.
            wanted = replace(current, expires_at=max(current.expires_at, now + self._ttl))
        elif (current.holder is None or now >= current.expires_at) and now >= self._stand_back_until:
            # Our own lapsed lease comes here too: a new epoch fences off whatever we sent before the gap.
            wanted = Lease(self._node, current.epoch + 1, now + self._ttl)
        else:
            # Held by someone else, or under our name by a tenure we do not remember (a restart, or a lost reply).
            # Waiting for expiry is slower than adopting it, but safe even if two processes share a name.
            return

        # False means another node wrote first. The next tick reads what it wrote.
        if self._store.compare_and_swap(current, wanted):
            self._lease = wanted

    @staticmethod
    def _same_tenure(current: Lease, mine: Lease) -> bool:
        """Renewals change the expiry, so compare who and which epoch, not the whole record."""
        return (current.holder, current.epoch) == (mine.holder, mine.epoch)
