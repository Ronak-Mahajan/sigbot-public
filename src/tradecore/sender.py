"""Sends orders in the background, most important first, so a slow exchange never freezes the decision loop.

Life of an order: QUEUED -> SENT -> settled, or QUEUED -> SENT -> UNKNOWN -> settled. Every submitted order is settled
exactly once, with OK or REJECTED, and reported through `on_ack`. An order dropped before sending is settled as
REJECTED with a reason that starts with "dropped".
"""
from __future__ import annotations

import asyncio
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from enum import Enum, auto

from .exchange import Exchange
from .types import Ack, Order, Priority, Status


class _Stage(Enum):
    QUEUED = auto()
    SENT = auto()      # on the wire, no reply yet
    UNKNOWN = auto()   # the reply was lost; only `lookup` can say what happened


@dataclass(eq=False)
class _Send:
    order: Order
    priority: Priority
    stage: _Stage = _Stage.QUEUED
    cancel_when_settled: bool = False


@dataclass(eq=False)
class _Cancel:
    key: str
    attempts: int = 0


class OrderSender:
    """Use from one event loop; `submit` and `cancel` are plain calls that only queue work.

    At most `workers` orders and cancels are on the wire. A call starts only if it leaves a slot for an urgent order
    and one for a cancel, except where that kind already has a call on the wire. So stuck makers and cancels cannot
    keep out an urgent order, and stuck orders of any kind cannot keep out a cancel. Lookups are not limited: each
    unknown order has one at a time.

    The sender sets no timeout of its own: the exchange client must turn a timeout into UNKNOWN or an exception.
    """

    def __init__(self, exchange: Exchange, clock: Callable[[], float], *, workers: int = 4,
                 still_valid: Callable[[Order], bool] = lambda order: True,
                 on_ack: Callable[[Order, Ack], None] = lambda order, ack: None,
                 on_cancel: Callable[[Ack], None] = lambda ack: None,
                 settle_after: float = 2.0, retry_every: float = 0.5, cancel_attempts: int = 5,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> None:
        if workers < len(Priority):
            raise ValueError("need at least one worker per priority")
        self._exchange = exchange
        self._clock = clock
        self._workers = workers
        self._still_valid = still_valid
        self._on_ack = on_ack
        self._on_cancel = on_cancel
        self._settle_after = settle_after
        self._retry_every = retry_every
        self._cancel_attempts = cancel_attempts
        self._sleep = sleep
        self._queues: dict[Priority, deque[_Send | _Cancel]] = {priority: deque() for priority in Priority}
        self._sends: dict[str, _Send] = {}         # every order that is not settled yet
        self._cancels: dict[str, _Cancel] = {}     # every cancel that is not finished yet
        self._on_wire: Counter[Priority] = Counter()
        self._stopping = False
        self._idle = asyncio.Event()
        self._idle.set()
        self._tasks: set[asyncio.Task[None]] = set()

    # Public interface

    def submit(self, order: Order, priority: Priority) -> bool:
        """Queue an order. False if the sender is stopping or an order with this key is not settled yet."""
        if self._stopping or order.key in self._sends:
            return False
        send = self._sends[order.key] = _Send(order, priority)
        self._enqueue(priority, send)
        return True

    def cancel(self, key: str) -> None:
        """Make sure the order does not stay live. Also works while stopping."""
        send = self._sends.get(key)
        if send is None:
            self._enqueue_cancel(key)
        elif send.stage is _Stage.QUEUED:
            self._drop(send, "cancelled")
        else:
            # A cancel sent now could overtake the order, find nothing, and leave the order live behind it.
            send.cancel_when_settled = True

    def in_flight(self, market: str) -> bool:
        """True while any order of this market is queued, on the wire or unknown. Do not decide on it again yet."""
        return any(send.order.market == market for send in self._sends.values())

    def pending(self) -> list[Order]:
        """Every order that is not settled. Risk checks must count these as if they could fill."""
        return [send.order for send in self._sends.values()]

    async def drain(self) -> None:
        """Wait until every order is settled and every cancel is finished."""
        while self._sends or self._cancels:
            await self._idle.wait()

    async def stop(self, send_urgent: bool) -> None:
        """Refuse new orders, drop queued ones and wait for the rest to settle.

        send_urgent=True still sends queued urgent orders (normal exit); False drops them too (kill switch). Queued
        cancels are always sent, because they only reduce risk. A stuck call keeps this waiting, so callers that
        need a deadline wrap it in asyncio.wait_for; `pending()` then lists what is still open.
        """
        self._stopping = True
        for send in list(self._sends.values()):
            keep = send_urgent and send.priority is Priority.URGENT
            if send.stage is _Stage.QUEUED and not keep:
                self._drop(send, "stopping")
        await self.drain()

    # Queue

    def _enqueue(self, priority: Priority, job: _Send | _Cancel) -> None:
        self._idle.clear()
        self._queues[priority].append(job)
        # Starting calls on the next loop turn lets everything submitted in this turn be sorted by priority first.
        asyncio.get_running_loop().call_soon(self._start_calls)

    def _enqueue_cancel(self, key: str) -> None:
        if key not in self._cancels:
            self._cancels[key] = _Cancel(key)
            self._enqueue(Priority.CANCEL, self._cancels[key])

    def _start_calls(self) -> None:
        for priority in Priority:
            queue = self._queues[priority]
            while queue and self._has_slot(priority):
                job = queue.popleft()
                if isinstance(job, _Cancel):
                    self._start(priority, self._send_cancel(job))
                elif self._sends.get(job.order.key) is job:         # else already dropped
                    reason = self._reason_to_drop(job.order)
                    if reason:
                        self._drop(job, reason)
                    else:
                        job.stage = _Stage.SENT
                        self._start(priority, self._send_order(job))

    def _has_slot(self, priority: Priority) -> bool:
        reserved = sum(kind is not priority and not self._on_wire[kind] for kind in (Priority.URGENT, Priority.CANCEL))
        return self._on_wire.total() + reserved < self._workers

    def _reason_to_drop(self, order: Order) -> str:
        """The world may have moved while the order waited, so it is checked again right before sending."""
        if order.expires_at <= self._clock():
            return "expired"
        if any(send.stage is _Stage.UNKNOWN and send.order.market == order.market for send in self._sends.values()):
            return "market has an unknown order"
        try:
            return "" if self._still_valid(order) else "no longer valid"
        except Exception as error:     # fail closed: an order that cannot be checked is not sent
            return f"check failed: {error!r}"

    # Calls

    def _start(self, priority: Priority, call: Coroutine[None, None, None]) -> None:
        self._on_wire[priority] += 1
        task = asyncio.get_running_loop().create_task(call)
        self._tasks.add(task)          # the event loop itself keeps only weak references to tasks
        task.add_done_callback(self._tasks.discard)

    async def _write(self, priority: Priority, key: str, request: Callable[[], Awaitable[Ack]]) -> Ack:
        """Make one exchange write, then free its slot. Anything but a proper Ack says nothing about what happened."""
        try:
            reply = await self._reply(request)
        finally:
            self._on_wire[priority] -= 1
            asyncio.get_running_loop().call_soon(self._start_calls)
        return reply if isinstance(reply, Ack) else Ack(key, Status.UNKNOWN, reason=repr(reply))

    @staticmethod
    async def _reply(request: Callable[[], Awaitable[object]]) -> object:
        """What the client returned or raised. `request` is called in here because it may raise before any await."""
        try:
            return await request()
        except (Exception, asyncio.CancelledError) as error:
            # Some clients raise CancelledError when a connection closes. Only a cancel of our own task is passed on.
            if asyncio.current_task().cancelling():
                raise
            return error

    async def _send_order(self, send: _Send) -> None:
        ack = await self._write(send.priority, send.order.key, lambda: self._exchange.place(send.order))
        if ack.status is Status.UNKNOWN:
            send.stage = _Stage.UNKNOWN
            ack = await self._resolve(send.order)
        self._settle(send, ack)

    async def _resolve(self, order: Order) -> Ack:
        """Ask until the outcome is certain. The order is never sent again, so it cannot be duplicated.

        "No such order" is believed only `settle_after` seconds after the failure: until then the request may still
        be on its way. `settle_after` must therefore exceed the longest delay after which a request can still land.
        """
        certain_at = self._clock() + self._settle_after
        while True:
            asked_at = self._clock()
            reply = await self._reply(lambda: self._exchange.lookup(order.key))
            if reply is None and asked_at >= certain_at:
                return Ack(order.key, Status.REJECTED, reason="never landed")
            if isinstance(reply, Ack) and reply.status is not Status.UNKNOWN:
                return reply           # an error is not the same as "no such order": ask again
            await self._sleep(self._retry_every)

    async def _send_cancel(self, job: _Cancel) -> None:
        """Unlike an order, a cancel can safely be repeated: cancelling twice is the same as cancelling once."""
        ack = await self._write(Priority.CANCEL, job.key, lambda: self._exchange.cancel(job.key))
        job.attempts += 1
        if ack.status is not Status.OK and job.attempts < self._cancel_attempts:
            await self._sleep(self._retry_every)
            self._enqueue(Priority.CANCEL, job)
            return
        del self._cancels[job.key]
        self._update_idle()
        self._notify(self._on_cancel, ack)

    # Settling

    def _drop(self, send: _Send, reason: str) -> None:
        self._settle(send, Ack(send.order.key, Status.REJECTED, reason=f"dropped: {reason}"))

    def _settle(self, send: _Send, ack: Ack) -> None:
        del self._sends[send.order.key]
        if send.cancel_when_settled and ack.status is Status.OK:
            self._enqueue_cancel(send.order.key)
        self._update_idle()
        self._notify(self._on_ack, send.order, ack)

    def _notify(self, hook: Callable[..., None], *args: object) -> None:
        """A bug in a caller's hook is reported to the event loop; it must not stop the queue."""
        try:
            hook(*args)
        except Exception as error:
            asyncio.get_running_loop().call_exception_handler({"message": "sender hook failed", "exception": error})

    def _update_idle(self) -> None:
        if not self._sends and not self._cancels:
            self._idle.set()
