import pytest
from bvn_arena import TournamentRunner
from bvn_arena.dashboard_server import ArenaHubService


@pytest.mark.parametrize("fighters", [("ichigo", "ichigo"), ("uryuu", "ichigo", "uryuu")])
def test_repeated_fighter_cannot_reweight_seed_matrix(fighters):
    with pytest.raises(ValueError, match="duplicate"):
        TournamentRunner(["builtin:L2", "builtin:L3"], fighters=fighters)


@pytest.mark.parametrize("seeds", [0, -2, True, 1.5])
def test_seed_trials_require_positive_integer(seeds):
    with pytest.raises(ValueError, match="positive integer"):
        TournamentRunner(["builtin:L2", "builtin:L3"], seeds_per_pair=seeds)


def test_dashboard_rejects_repeated_fighter_before_launch(tmp_path, monkeypatch):
    import threading
    import shutil
    from bvn_arena import default_data_dir
    shutil.copytree(default_data_dir(), tmp_path / "data")
    monkeypatch.setattr(threading.Thread, "start", lambda self: None)
    with pytest.raises(ValueError, match="duplicate"):
        ArenaHubService(tmp_path).start_tournament_job(
            {"bots": ["builtin:L2", "builtin:L3"], "fighters": ["sasuke", "sasuke"]})
