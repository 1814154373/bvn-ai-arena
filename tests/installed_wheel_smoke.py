"""Run with the Python of a non-editable wheel install: python tests/installed_wheel_smoke.py [--train].

Uses only redistributable data. Run outside the checkout with an isolated interpreter;
a broken/missing wheel must fail rather than silently use source or the current directory.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import urllib.request
from http.server import ThreadingHTTPServer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="also train, export and validate a new GRU")
    parser.add_argument("--browser", action="store_true", help="also check both installed pages in real Chromium (requires Playwright)")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="bvn-installed-wheel-") as td, contextlib.chdir(td):
        outside = Path(td).resolve()
        # Even a stray data/ folder must not replace rules from this wheel.
        decoy = outside / "data/rules/sports_v1.json"
        decoy.parent.mkdir(parents=True)
        decoy.write_text("not official rules", encoding="utf-8")
        workspace = outside / "workspace"
        os.environ["BVN_ARENA_HOME"] = str(workspace)
        from bvn_arena import _bvn_core
        from bvn_arena.constants import default_data_dir
        from bvn_arena.budget import compute_ruleset_fingerprint
        from bvn_arena.dashboard_server import ArenaHubService, make_handler

        data = default_data_dir()
        assert Path(_bvn_core.__file__).resolve().is_relative_to(Path(sysconfig.get_path("platlib")).resolve())
        assert data.parent.name == "_resources" and data.parent.parent.name == "bvn_arena"
        installed = {f.relative_to(data).as_posix() for f in data.rglob("*.json")}
        canonical = {f.relative_to(source / "data").as_posix() for f in (source / "data").rglob("*.json")}
        assert installed == canonical, (installed, canonical)
        for rel in sorted(canonical):
            assert (data / rel).read_bytes() == (source / "data" / rel).read_bytes(), rel
        assert compute_ruleset_fingerprint() == compute_ruleset_fingerprint(source / "data")
        print(f"installed native={_bvn_core.__file__} rules={compute_ruleset_fingerprint()} canonical JSON={len(installed)}")

        hub = ArenaHubService()
        assert hub.root == workspace and not hub.root.is_relative_to(data.parent)
        assert hub.results_dir == workspace / "results" and hub.submissions_dir == workspace / "submissions"
        for filename in ("index.html", "dashboard.html"):
            assert (hub.viewer_dir / filename).read_bytes() == (source / "viewer" / filename).read_bytes()
        assert not (hub.viewer_dir / "assets").exists(), "Private optional assets leaked into wheel"
        with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub)) as server:
            w = threading.Thread(target=server.serve_forever, daemon=True)
            w.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                with urllib.request.urlopen(base + "/api/health", timeout=10) as req:
                    assert json.load(req)["project_root"] == str(workspace)
                with urllib.request.urlopen(base + "/", timeout=10) as req:
                    assert req.read() == (source / "viewer/dashboard.html").read_bytes()
            finally:
                server.shutdown()
                w.join(timeout=5)

        cli = Path(sysconfig.get_path("scripts")) / ("bvn-arena.exe" if os.name == "nt" else "bvn-arena")
        def run(*cmd):
            subprocess.run(list(map(str, cmd)), cwd=outside, check=True, timeout=180)
        run(cli, "--help")
        run(cli, "tournament", "--help")
        run(cli, "bench", "--num-envs", "2", "--steps", "10")
        replay = outside / "installed-match.replay.json"
        run(cli, "match", "--p1", "builtin:L3", "--p2", "builtin:L1_SPAM_ATTACK",
            "--f1", "ichigo", "--f2", "naruto", "--seed", "72", "--replay", replay)
        run(cli, "verify-replay", replay)
        if args.browser:
            # Run against the installed HTML, outside the checkout, after generating
            # and verifying a real replay from the same installed CLI.
            from playwright.sync_api import expect, sync_playwright
            with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(hub)) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    with sync_playwright() as pw:
                        browser = pw.chromium.launch(executable_path=os.getenv("BVN_BROWSER") or shutil.which("chromium"),
                                                     headless=True, args=["--mute-audio"])
                        page = browser.new_page()
                        errors = []
                        page.on("pageerror", lambda exc: errors.append(str(exc)))
                        page.goto(f"http://127.0.0.1:{server.server_port}/")
                        page.locator("[data-tab=bots]").click()
                        expect(page.locator("#botListScroll")).to_contain_text("COM_Hell")
                        expect(page.locator("#botListScroll")).to_contain_text("COM_VeryHard")
                        page.goto((hub.viewer_dir / "index.html").as_uri())
                        expect(page.locator("#ruleBadge")).to_have_text("等待载入录像")
                        page.locator("#fileInput").set_input_files(replay)
                        expect(page.locator("#ruleBadge")).to_contain_text(hub.rules["ruleset_id"])
                        expect(page.locator("#metaTitle")).to_contain_text("Seed 72", timeout=30000)
                        page.locator("#btnNext").click()
                        expect(page.locator("#p1Stats")).to_contain_text("对局结果")
                        assert not errors, errors
                        browser.close()
                finally:
                    server.shutdown()
                    thread.join(5)
            print("PASS: real Chromium installed dashboard plus standalone replay playback")
        if args.train:
            trainer = outside / "train_ppo_baseline.py"
            shutil.copyfile(source / "starter_kit" / trainer.name, trainer)
            run(sys.executable, trainer, "--cpu", "--arch", "gru", "--name", "wheel_smoke",
                "--hidden", "16", "--seq-len", "8", "--num-envs", "4", "--rollout-len", "16",
                "--total-steps", "128", "--ppo-epochs", "1", "--num-minibatches", "1", "--seed", "72",
                "--opponent", "selfplay", "--checkpoint-interval", "1", "--out-dir", workspace / "submissions")
            submission = workspace / "submissions/wheel_smoke"
            receipt = json.loads((submission / "training_receipt.json").read_text(encoding="utf-8"))
            assert receipt["total_env_steps"] == 128
            run(cli, "validate", submission, "--track", "pure_rl")
        print("PASS: non-editable installation outside checkout" + (" with training" if args.train else ""))


if __name__ == "__main__":
    main()
