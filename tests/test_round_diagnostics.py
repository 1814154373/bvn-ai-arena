"""An undecided round is not a loss for *both* entrants."""
import json
import shutil

from bvn_arena import FighterBot, TournamentRunner, default_data_dir


def test_unresolved_round_is_excluded_from_both_players_round_score(tmp_path):
    data = tmp_path / "data"
    shutil.copytree(default_data_dir(), data)
    rules = data / "rules" / "sports_v1.json"
    cfg = json.loads(rules.read_text(encoding="utf8"))
    cfg["stall_watchdog_frames"] = 1  # Exercise both real verdict paths without waiting 3600 frames.
    rules.write_text(json.dumps(cfg), encoding="utf8")

    class Idle(FighterBot):
        name = "idle"
        def act(self, obs, action_mask=None):
            return 0

    class SometimesIllegal(Idle):
        name = "sometimes"
        def reset(self, fighter_id, opp_fighter_id, side, seed=0):
            self.bad = fighter_id == "naruto"
        def act(self, obs, action_mask=None):
            return -1 if self.bad else 0

    result = TournamentRunner([Idle(), SometimesIllegal()], fighters=("ichigo", "naruto"),
                              data_dir=data).run()
    row = next(r for r in result["leaderboard"] if r["bot"] == "idle")
    assert result["total_series"] == 8 and result["total_matches"] == 12
    assert row["wins"] == 4 and row["unresolved_series"] == 4
    assert (row["round_wins"], row["round_losses"], row["round_draws"]) == (8, 0, 0)
    # A non-scoring technical abort must not turn an 8-0 record into 66.67%.
    assert row["round_score_rate"] == 100.0
    assert all(r["unresolved_rounds"] == 4 for r in result["leaderboard"])
    markdown = TournamentRunner.format_markdown(result["leaderboard"])
    assert "| BO3 W-L-D | Unresolved BO3 |" in markdown
    assert "| 4-0-0 | 4 |" in markdown and "| 0-4-0 | 4 |" in markdown


def test_opposite_side_mirror_preserves_each_entrants_fighter_and_seed():
    class Illegal(FighterBot):
        def __init__(self, name):
            self.name = name

        def act(self, obs, action_mask=None):
            return -1

    result = TournamentRunner([Illegal("A"), Illegal("B")],
                              fighters=("ichigo", "naruto")).run()
    # No result from simultaneous DQ; there is one cheap, real round for each fixture.
    rounds = result["matches"]
    assert len(rounds) == 8
    for first, mirror in zip(rounds[::2], rounds[1::2]):
        assert (first["p1_bot"], first["p1_fighter"]) == (mirror["p2_bot"], mirror["p2_fighter"])
        assert (first["p2_bot"], first["p2_fighter"]) == (mirror["p1_bot"], mirror["p1_fighter"])
        assert first["seed"] == mirror["seed"]
    for row in result["leaderboard"]:
        assert row["unresolved_rounds"] == 8
        assert row["round_score_rate"] == 0.0


def test_swapped_character_allocations_share_round_seeds_but_trials_do_not():
    # The same two policies must get both character allocations on both sides
    # with the same random conditions; use two independent seeds per pair.
    from collections import Counter, defaultdict

    class NoInput(FighterBot):
        name = "same"
        def act(self, obs, action_mask=None):
            return -1  # Double DQ immediately: scheduling does not depend on bot strength.

    result = TournamentRunner([NoInput(), NoInput()], fighters=("ichigo", "naruto"),
                              seeds_per_pair=2).run()
    groups = defaultdict(list)
    for match in result["matches"]:
        pair = tuple(sorted((match["p1_fighter"], match["p2_fighter"])))
        groups[(pair, match["seed"])].append(match)
    distinct_seeds = Counter(pair for pair, seed in groups)
    assert len(distinct_seeds) == 3 and set(distinct_seeds.values()) == {2}
    assert len({seed for _, seed in groups}) == len(groups)
    sorted_seeds = sorted(seed for _, seed in groups)
    assert all(b - a >= 3 for a, b in zip(sorted_seeds, sorted_seeds[1:]))
    for (pair, _), entries in groups.items():
        if pair[0] == pair[1]:
            assert len(entries) == 2
        else:
            assert len(entries) == 4
            assert len({(m["p1_bot"], m["p1_fighter"]) for m in entries}) == 4


def test_two_identical_seed_conditioned_legal_policies_are_not_ranked_4_to_0():
    from bvn_arena.baselines import L3TacticalBot

    class SameLegalBot(FighterBot):
        name = "same"
        def __init__(self):
            self.tactical = L3TacticalBot()

        def reset(self, fighter_id, opp_fighter_id, side, seed=0):
            self.tactical.reset(fighter_id, opp_fighter_id, side, seed)
            self.active = fighter_id != opp_fighter_id and (
                (1004 <= seed < 1007 and fighter_id == "ichigo")
                or (1007 <= seed < 1010 and fighter_id == "naruto")
            )

        def act(self, obs, action_mask=None):
            return self.tactical.act(obs) if self.active else 0

    result = TournamentRunner([SameLegalBot(), SameLegalBot()],
                              fighters=("ichigo", "naruto")).run()
    assert all(m["finish_reason"] in ("ko", "technical_abort_no_damage") for m in result["matches"])
    assert sum(m["finish_reason"] == "ko" for m in result["matches"]) == 8
    assert [(r["wins"], r["losses"], r["unresolved_series"], r["bt_elo"])
            for r in result["leaderboard"]] == [(2, 2, 4, 1500.0)] * 2
