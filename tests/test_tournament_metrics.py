"""A decision is one observation of latency. An undecided round supplies no fighter score."""
import numpy as np
from bvn_arena import FighterBot, TournamentRunner
from bvn_arena.bot_api import LatencyStats


class Entry(FighterBot):
    def __init__(self, name):
        self.name = name

    def reset(self, fighter_id, opp_fighter_id, side, seed):
        self.remaining = 100 if side else 0

    def act(self, obs):
        self.remaining -= 1
        return 0 if self.remaining >= 0 else -1


def test_decision_percentiles_are_pooled_across_unequal_rounds(monkeypatch):
    class Variable(Entry):
        def reset(self, fighter_id, opp_fighter_id, side, seed):
            self.remaining = 300 if seed % 2 else 0

    original = LatencyStats.record

    def record(stats, elapsed, limit):
        original(stats, 10.0 if not stats.calls else 1.0, limit)
    monkeypatch.setattr(LatencyStats, "record", record)

    class Passive(Entry):
        def act(self, obs):
            return 0

    cup = TournamentRunner([Variable("A"), Passive("B")], fighters=("ichigo",)).run()
    assert [m["total_frames"] for m in cup["matches"]] == [300, 0, 300, 0]
    samples = [10.0] * 4 + [1.0] * 600
    for row in cup["leaderboard"]:
        assert row["avg_latency_ms"] == round(float(np.mean(samples)), 3)
        assert row["p99_latency_ms"] == round(float(np.percentile(samples, 99)), 3)
        assert row["decision_calls"] == len(samples)


def test_double_forfeits_do_not_fabricate_fighter_scores():
    # Both sides can also disqualify on exactly the same decision.
    class Both(Entry):
        def act(self, obs):
            return -1
    cup = TournamentRunner([Both("A"), Both("B")], fighters=("ichigo",)).run()
    for row in cup["leaderboard"]:
        assert row["per_fighter_wr"]["ichigo"] is None
        assert row["weakest_fighter_wr"] is None
    assert "| A | — | — |" in TournamentRunner.format_markdown(cup["leaderboard"])
