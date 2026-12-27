"""Create a source-only entrant archive from the current working tree."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def package(target: Path) -> None:
    paths = {
        ".cargo/config.toml", "pyproject.toml", "uv.lock",
        "scripts/build_core.ps1", "scripts/Enter-BvnMsvc.ps1",
        "crates/bvn-core/Cargo.lock", "crates/bvn-core/Cargo.toml",
        "crates/bvn-core/build.rs", "viewer/index.html", "viewer/dashboard.html",
        "data/rules/sports_v1.json", "data/maps/standard_arena.json",
        "data/maps/seireitei.json", "data/maps/shumatsu_no_tani.json",
        "docs/character-mechanics.md", "docs/幽步规则与版本依据.md",
        "starter_kit/example_bot/bot.py",
    }
    for pattern in (
        "crates/bvn-core/src/**/*.rs", "python/bvn_arena/*.py",
        "starter_kit/*.py", "starter_kit/*.md",
    ):
        paths.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    paths.update(f"data/fighters/{name}.json" for name in ("ichigo", "naruto", "sasuke", "uryuu"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:
        for name in sorted(paths):
            source = ROOT / name
            if not source.resolve().is_relative_to(ROOT):
                raise ValueError(name)
            data = source.read_bytes()
            if name == "crates/bvn-core/build.rs":
                # Only change the wheel resource list. Keep compiled combat sources identical.
                data = b"".join(line for line in data.splitlines(keepends=True)
                                if b'"data/maps/hidden/' not in line)
            archive.writestr(name, data)
    with ZipFile(target) as archive:
        if archive.testzip() or set(archive.namelist()) != paths:
            raise ValueError("Training archive verification failed")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    package(parser.parse_args().output)
