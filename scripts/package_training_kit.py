"""Create a source-only entrant archive from the current working tree."""
import ast
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def package(target: Path) -> None:
    paths = {
        ".cargo/config.toml", "pyproject.toml", "uv.lock", "LICENSE", "NOTICE",
        "scripts/build_core.ps1", "scripts/Enter-BvnMsvc.ps1",
        "crates/bvn-core/Cargo.lock", "crates/bvn-core/Cargo.toml",
        "crates/bvn-core/build.rs", "viewer/index.html", "viewer/dashboard.html",
        "data/rules/sports_v1.json", "data/maps/standard_arena.json",
        "data/maps/seireitei.json", "data/maps/shumatsu_no_tani.json",
        "starter_kit/example_bot/bot.py",
    }
    # Never glob a development checkout. Local probes and organizer notes can
    # contain blind layouts even when they do not mention a single map ID.
    for root, names in (
        ("crates/bvn-core/src", (
            "config.rs", "engine.rs", "lib.rs", "state.rs", "vec_env.rs",
            "engine/boundaries.rs", "engine/characters.rs", "engine/source_parity.rs",
        )),
        ("python/bvn_arena", (
            "__init__.py", "_bot_worker.py", "arena.py", "baselines.py", "benchmarks.py", "bot_api.py",
            "budget.py", "cli.py", "constants.py", "dashboard_server.py", "env.py",
            "replay.py", "coverage_stats.py", "scoring.py", "seat_catalog.py", "event_registry.py", "training_job.py", "training_insights.py", "season_review.py",
        )),
        ("starter_kit", (
            "AGENT_PROMPT_TEMPLATE.md", "CONDITIONS_TEMPLATE.md", "NOTES_TEMPLATE.md",
            "SPEC.md", "DIAGNOSTICS.md", "drills.py", "probe.py", "DRILLS.md", "clock.py", "eval_candidate.py", "snapshots.py",
            "train_ppo_baseline.py", "train_strong_benchmark.py",
        )),
    ):
        paths.update(f"{root}/{name}" for name in names)
    paths.update(f"data/fighters/{name}.json" for name in ("ichigo", "naruto", "sasuke", "uryuu"))
    hidden_ids = {p.stem for p in (ROOT / "data/maps/hidden").glob("*.json")}
    constants = "python/bvn_arena/constants.py"
    labels = {}
    for node in ast.parse((ROOT / constants).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "HIDDEN_MAPS" for t in node.targets
        ):
            hidden_ids.update(ast.literal_eval(node.value))
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "MAP_NAMES" for t in node.targets
        ):
            labels = ast.literal_eval(node.value)
    private = {token.casefold().encode() for mid in hidden_ids for token in (mid, labels.get(mid, mid))}
    buffer = BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for name in sorted(paths):
            source = ROOT / name
            if not source.resolve().is_relative_to(ROOT):
                raise ValueError(name)
            data = source.read_bytes()
            if name == "crates/bvn-core/build.rs":
                # Only change the wheel resource list. Keep compiled combat sources identical.
                data = b"".join(line for line in data.splitlines(keepends=True)
                                if b'"data/maps/hidden/' not in line)
            if name == constants:
                lines = data.decode("utf-8").splitlines(keepends=True)
                data = "".join(
                    "HIDDEN_MAPS = ()\n" if line.startswith("HIDDEN_MAPS =") else line
                    for line in lines
                    if not any(line.strip().startswith(f'"{mid}":') for mid in hidden_ids)
                ).encode("utf-8")
            if any(token in data.lower() for token in private):
                raise ValueError(f"Hidden map metadata in {name}")
            archive.writestr(name, data)
        # The isolated runtime may have an older installed dashboard.
        archive.writestr("starter_kit/coverage_stats.py", (ROOT/"python/bvn_arena/coverage_stats.py").read_bytes())
        paths.add("starter_kit/coverage_stats.py")
        archive.writestr("starter_kit/training_insights.py", (ROOT/"python/bvn_arena/training_insights.py").read_bytes())
        paths.add("starter_kit/training_insights.py")
    with ZipFile(buffer) as archive:
        if archive.testzip() or set(archive.namelist()) != paths:
            raise ValueError("Training archive verification failed")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as output:
        output.write(buffer.getbuffer())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    package(parser.parse_args().output)
