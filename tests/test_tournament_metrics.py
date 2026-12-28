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


def test_unresolved_series_cannot_inflate_filtered_or_live_rank():
    from bvn_arena.scoring import rescore_tournament_payload, rank_leaderboard

    raw = {"leaderboard": [{"bot": name} for name in "ABC"], "series": [
        {"p1_bot": a, "p2_bot": b, "winner": w, "series_id": i}
        for i, (a, b, w) in enumerate([
            ("A", "B", 1), ("A", "B", 0), ("A", "C", 0),
            ("A", "C", 0), ("B", "C", 1), ("B", "C", 1),
        ])
    ]}
    report = rescore_tournament_payload(raw, bootstrap=0)
    assert report["champion_names"] == ["B"]
    rows = {r["bot"]: r for r in report["leaderboard"]}
    assert rows["A"]["score_rate"] == 25
    assert rows["A"]["unresolved_series"] == 3 and rows["A"]["losses"] == 0
    assert rows["B"]["score_rate"] == 50
    subset = rescore_tournament_payload(raw, include_bots=["A", "B"], bootstrap=0)
    assert subset["leaderboard"][0]["score_rate"] == 50
    tied = [dict(rows["A"], score_rate=50, bt_elo=2000), dict(rows["B"], bt_elo=1000)]
    rank_leaderboard(tied)
    assert [(r["bot"], r["rank"]) for r in tied] == [("B", 1), ("A", 2)]
