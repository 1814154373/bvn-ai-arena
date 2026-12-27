"""Run the human duel browser regression on a local, preinstalled dev environment.

No downloads or training. In the current venv, install Playwright and a Chromium
browser once (or point BVN_BROWSER to an existing one), then run this script.
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TESTS = (
    "dashboard_directional_ghost_e2e.py", # raw direction tests with no contact, and bare L on contact
    "dashboard_live_ready_browser.py",    # selected assets, real countdown, stale room callbacks
    "dashboard_keyboard_duel.py",         # precise input windows, action transport, and native replay
    "dashboard_human_controls_e2e.py",    # desktop backend process, real-time keyboard for all four fighters
)


def main() -> None:
    env = os.environ.copy()
    # Preserve the caller's import configuration: a dev-installed Python/native
    # package is the same entry point a real desktop process will use.
    for script in TESTS:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, str(ROOT / "tests" / script)], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
