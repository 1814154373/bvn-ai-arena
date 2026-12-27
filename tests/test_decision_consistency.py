"""The referee cannot credit a reply that predates its request."""
import json
import queue
import struct

import numpy as np
import pytest

from bvn_arena.bot_api import LatencyStats, SubprocessBotRunner
from bvn_arena import play_match
from bvn_arena.replay import verify_replay


def test_stale_decision_has_no_negative_latency(monkeypatch):
    runner = object.__new__(SubprocessBotRunner)
    runner.disqualified = False
    runner.disqualify_reason = ""
    runner.hard_act_timeout_sec = 0.25
    runner.latency = LatencyStats()
    runner._proc = None
    runner._resp_q = queue.Queue()
    runner._resp_q.put((b"O", struct.pack("<id", 7, 0.0), 999))
    monkeypatch.setattr(runner, "_send", lambda *args: True)
    monkeypatch.setattr("bvn_arena.bot_api.time.monotonic_ns", lambda: 1000)
    assert runner.act(np.zeros(84)) == 0
    assert runner.disqualified and runner.latency.total_ms >= 0


def test_recorded_timeout_needs_late_peak(tmp_path):
    (tmp_path / "bot.py").write_text(
        "import time\nfrom bvn_arena import FighterBot\nclass Entry(FighterBot):\n"
        "    def act(self, obs): time.sleep(.4); return 0\ndef create_bot(): return Entry()\n",
        encoding="utf-8",
    )
    path = tmp_path / "round.json"
    play_match(str(tmp_path), "builtin:L2", replay_output_path=path)
    assert verify_replay(path)["winner"] == 2
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["adjudication"]["p1"]["timeouts"] == 1
    data["adjudication"]["p1"]["max_ms"] = 250.0
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_replay(path)


def test_premature_queue_empty_retries_and_deadline_timeout_is_consistent(monkeypatch):
    # A spurious early wakeup before deadline must retry rather than record a <=250ms timeout.
    runner = object.__new__(SubprocessBotRunner)
    runner.disqualified = False
    runner.disqualify_reason = ""
    runner.hard_act_timeout_sec = 0.25
    runner.latency = LatencyStats()
    runner._proc = None

    class EarlyEmptyQueue:
        def __init__(self):
            self.calls = 0

        def get(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise queue.Empty()
            return (b"O", struct.pack("<id", 5, 0.0), 1_000_000 + 200_000_000)

        def get_nowait(self):
            raise queue.Empty()

    times = iter([1_000_000, 1_000_000, 1_000_000 + 190_000_000])
    runner._resp_q = EarlyEmptyQueue()
    monkeypatch.setattr(runner, "_send", lambda *args: True)
    monkeypatch.setattr("bvn_arena.bot_api.time.monotonic_ns", lambda: next(times))
    assert runner.act(np.zeros(84)) == 5
    assert not runner.disqualified and runner.latency.timeouts == 0

    # When deadline truly expires with no reply, recorded latency must exceed 250ms and count a timeout.
    runner2 = object.__new__(SubprocessBotRunner)
    runner2.disqualified = False
    runner2.disqualify_reason = ""
    runner2.hard_act_timeout_sec = 0.25
    runner2.latency = LatencyStats()
    runner2._proc = None
    runner2._resp_q = queue.Queue()
    times2 = iter([1_000_000, 1_000_000 + 250_000_000, 1_000_000 + 250_000_000])
    monkeypatch.setattr(runner2, "_send", lambda *args: True)
    monkeypatch.setattr("bvn_arena.bot_api.time.monotonic_ns", lambda: next(times2))
    assert runner2.act(np.zeros(84)) == 0
    assert runner2.disqualified and runner2.latency.timeouts == 1 and runner2.latency.max_ms > 250.0
