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
        "    def act(self, obs): time.sleep(.4); return 0\ndef create_bot(): return Entry()\n"
    )
    path = tmp_path / "round.json"
    play_match(str(tmp_path), "builtin:L2", replay_output_path=path)
    assert verify_replay(path)["winner"] == 2
    data = json.loads(path.read_text())
    assert data["adjudication"]["p1"]["timeouts"] == 1
    data["adjudication"]["p1"]["max_ms"] = 250.0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        verify_replay(path)
