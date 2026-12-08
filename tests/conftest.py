"""No test may touch the network. asyncio on Windows needs a loopback socketpair, so only non-loopback is blocked."""
import socket

import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    real = socket.socket.connect

    def connect(self, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1"):
            raise AssertionError(f"network call in a test: {address}")
        return real(self, address)

    monkeypatch.setattr(socket.socket, "connect", connect)
