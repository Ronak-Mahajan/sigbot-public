"""The demo must print exactly what the README shows."""
import asyncio
from pathlib import Path

from tradecore import demo


def run(work):
    """A hang fails instead of blocking the suite."""
    return asyncio.run(asyncio.wait_for(work, timeout=10.0))


def test_demo_prints_what_the_readme_shows(capsys):
    run(demo.main())
    readme = Path(__file__).parents[1] / "README.md"
    assert f"```\n{capsys.readouterr().out}```\n" in readme.read_text(encoding="utf-8")


def test_demo_run():
    async def play():
        result = demo.Demo()
        await result.run()
        return result
    result = run(play())
    assert result.active["a"] and result.active["b"]
    assert max(result.active["a"]) < min(result.active["b"])
    assert 0 < result.worst_race <= demo.PER_RACE + 1e-6
    assert 0 < result.worst_total <= demo.TOTAL + 1e-6
    assert 0 < result.slowest_step < demo.READ_DELAY + 0.01     # no step waited for an order

    exchange = result.exchange
    assert any(ack.reason == "stale epoch" for _, _, ack in exchange.replies)
    [lost] = [order.key for _, order, ack in exchange.replies if ack.reason == "timeout"]
    assert (exchange.sent[lost], exchange.lookups[lost].filled) == (1, 40)
