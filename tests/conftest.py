"""Shared fixtures. The suite is offline: every model reply comes from ScriptedLLM or StubLLM, the corpus
is the SYNTHETIC demo set, and any attempt to open a network socket fails the test."""
from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wpa.demo import load_demo  # noqa: E402
from wpa.embed import HashingEmbedder  # noqa: E402
from wpa.index import Index  # noqa: E402
from wpa.tools import FixedClock, Workspace  # noqa: E402

NOW = "2026-12-01T09:00:00+08:00"


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch, request):
    """Every connection attempt is refused (as an unreachable host would be) and fails the test, unless the
    test is marked ``allow_network_attempt`` because it checks how that refusal is handled. The one exception
    is a loopback connection to an ephemeral port: asyncio's self-pipe on Windows is a socket pair built
    that way, and the in-process HTTP test client needs it."""
    attempts = []
    real_connect = socket.socket.connect

    def allowed(address) -> bool:
        return isinstance(address, tuple) and address[0] in LOOPBACK and int(address[1]) >= 49152

    def connect(sock, address):
        if allowed(address):
            return real_connect(sock, address)
        attempts.append(address)
        raise ConnectionRefusedError("tests must not use the network")

    def create_connection(address, *args, **kwargs):
        attempts.append(address)
        raise ConnectionRefusedError("tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", create_connection)
    yield
    if attempts and request.node.get_closest_marker("allow_network_attempt") is None:
        pytest.fail(f"network connection attempted: {attempts[:3]}")


@pytest.fixture
def demo_messages():
    return load_demo()


@pytest.fixture
def demo_index(demo_messages):
    return Index.from_messages(demo_messages, HashingEmbedder())


@pytest.fixture
def clock():
    return FixedClock(NOW)


@pytest.fixture
def workspace(clock):
    return Workspace.demo(clock)


def by_subject(messages, prefix):
    return [m for m in messages if m.subject.startswith(prefix)]


def agent_reply(action: str, **kw) -> str:
    return json.dumps({"action": action, **kw})
