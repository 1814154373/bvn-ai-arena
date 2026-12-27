"""Release regression: two different source checkouts, one Cargo cache, real wheels.

Usage (maturin 1.17.1+, project dependencies cached for --offline):
    python tests/wheel_worktree_resources.py [--maturin /path/to/maturin]
Only redistributable source is copied. Does not use the user's project cache
unless the caller explicitly supplies CARGO_TARGET_DIR.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def make_checkout(dest, *, variant):
    # Allow-list sources; do not copy the user's optional viewer assets, models,
    # credentials, build tree, .git directory or installed native modules.
    manifest = [
        ".cargo/config.toml", "pyproject.toml", "README.md",
        "crates/bvn-core/Cargo.toml", "crates/bvn-core/Cargo.lock", "crates/bvn-core/build.rs",
        "viewer/dashboard.html", "viewer/index.html",
    ]
    for folder, pattern in (("crates/bvn-core/src", "*.rs"), ("python/bvn_arena", "*.py"),
                            ("data/rules", "*.json"), ("data/fighters", "*.json"), ("data/maps", "*.json")):
        manifest.extend(p.relative_to(ROOT) for p in (ROOT/folder).rglob(pattern))
    for rel in manifest:
        (dest/rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/rel, dest/rel)
    if variant:
        for rel, marker in (("viewer/dashboard.html", b"\n<!-- alternate worktree -->\n"),
                            ("data/fighters/ichigo.json", b"\n")):
            p = dest/rel
            p.write_bytes(p.read_bytes() + marker)
            os.utime(p, (978307200, 978307200))  # Genuine different bytes with older mtimes.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maturin", default="maturin")
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="bvn-wheel-worktrees-") as tmp:
        tmp = Path(tmp)
        env = dict(os.environ)
        env.setdefault("CARGO_TARGET_DIR", str(tmp/"target"))
        make_checkout(tmp/"A", variant=True)
        make_checkout(tmp/"B", variant=False)
        fingerprints = []
        for i, name in enumerate(("A", "B", "A")):
            root = tmp/name
            out = tmp/f"wheels-{i}"
            subprocess.run([args.maturin, "build", "--release", "--locked", "--offline",
                            "-i", sys.executable, "--out", str(out)], cwd=root, env=env, check=True)
            wheels = list(out.glob("*.whl"))
            assert len(wheels) == 1, wheels
            with zipfile.ZipFile(wheels[0]) as z:
                expected = {p.relative_to(root).as_posix(): p.read_bytes()
                            for p in list((root/"data").rglob("*.json")) +
                            [root/"viewer/index.html", root/"viewer/dashboard.html"]}
                prefix = "bvn_arena/_resources/"
                assert {k[len(prefix):] for k in z.namelist() if k.startswith(prefix)} == set(expected)
                for rel, data in expected.items():
                    assert z.read(prefix+rel) == data, (name, rel)
                fingerprints.append(hashlib.sha256(z.read(prefix+"viewer/dashboard.html")).hexdigest())
        assert fingerprints[0] != fingerprints[1] and fingerprints[0] == fingerprints[2]
        print("PASS: A -> B -> A, byte-exact resources in all three non-editable wheels.")


if __name__ == "__main__":
    main()
