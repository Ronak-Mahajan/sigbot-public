"""A simulated clock, so that tests and the demo can play through minutes of slow calls in milliseconds."""
from __future__ import annotations

import asyncio
import heapq
import itertools


class SimClock:
    """Call it for the time, pass `sleep` wherever asyncio.sleep is injected, and move time with `run_for`."""

    def __init__(self) -> None:
        self.now = 0.0
        self._sleepers: list[tuple[float, int, asyncio.Future[None]]] = []
        self._sequence = itertools.count()      # equal wake times wake in the order they went to sleep

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        wake = asyncio.get_running_loop().create_future()
        heapq.heappush(self._sleepers, (self.now + seconds, next(self._sequence), wake))
        await wake

    async def run_for(self, seconds: float) -> None:
        """Wake every sleeper due in the next `seconds`, in time order."""
        end = self.now + seconds
        await self._settle()
        while self._sleepers and self._sleepers[0][0] <= end:
            self.now, _, wake = heapq.heappop(self._sleepers)
            if not wake.done():                 # done already if its task was cancelled
                wake.set_result(None)
            await self._settle()
        self.now = end

    @staticmethod
    async def _settle() -> None:
        # Let everything that can run without time passing do so. asyncio has no "is idle" call; a chain of
        # callbacks in this project is far shorter than 50 turns of the loop.
        for _ in range(50):
            await asyncio.sleep(0)
