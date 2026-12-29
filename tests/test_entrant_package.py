import importlib.util
from pathlib import Path
from zipfile import ZipFile

import pytest


def test_source_kit_excludes_local_files_and_rejects_private_labels(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("pack", root / "scripts/package_training_kit.py")
    pack = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pack)
    archive = tmp_path / "source.zip"
    pack.package(archive)
    with pytest.raises(FileExistsError):
        pack.package(archive)
    with ZipFile(archive) as kit:
        for name in ("LICENSE", "NOTICE"):
            assert kit.read(name) == (root / name).read_bytes()
        kit.extractall(tmp_path / "tree")
        expected = set(kit.namelist())
        assert {p for p in expected if p.startswith("data/maps/")} == {
            "data/maps/standard_arena.json", "data/maps/seireitei.json",
            "data/maps/shumatsu_no_tani.json",
        }
    pack.ROOT = tmp_path / "tree"
    constants = Path("python/bvn_arena/constants.py")
    (pack.ROOT / constants).write_bytes((root / constants).read_bytes())
    for name in ("starter_kit/private.md", "python/bvn_arena/private.py",
                 "crates/bvn-core/src/private.rs"):
        (pack.ROOT / name).write_text("local only")
    pack.package(tmp_path / "second.zip")
    with ZipFile(tmp_path / "second.zip") as kit:
        assert set(kit.namelist()) == expected
    for marker in ("雪原", "SNOWFIELD"):
        (pack.ROOT / "starter_kit/SPEC.md").write_text(marker, encoding="utf-8")
        with pytest.raises(ValueError, match="Hidden map metadata"):
            pack.package(tmp_path / "rejected.zip")
        assert not (tmp_path / "rejected.zip").exists()
