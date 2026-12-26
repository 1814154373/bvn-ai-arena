"""Run the actual dashboard and standalone viewer in Chromium (Playwright required)."""
import json
import os
import shutil
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from bvn_arena import TournamentRunner, default_data_dir
from bvn_arena.dashboard_server import ArenaHubService, make_handler


def run(root):
    source = default_data_dir().parent
    shutil.copytree(source / "data", root / "data")
    (root / "viewer").mkdir()
    for page in ("dashboard.html", "index.html"):
        shutil.copyfile(source / "viewer" / page, root / "viewer" / page)
    shutil.copytree(source / "submissions" / "ppo_gru_baseline", root / "submissions" / "ppo_gru_baseline")
    svc = ArenaHubService(root)
    cup = svc.results_dir / "browser-fixture"
    res = TournamentRunner(["builtin:L2", "builtin:L3"], fighters=("ichigo",), output_dir=cup).run()
    replay = cup / res["matches"][0]["replay_path"]
    http = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
    worker = threading.Thread(target=http.serve_forever, daemon=True)
    worker.start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.getenv("BVN_BROWSER") or shutil.which("chromium"),
                                         headless=True, args=["--mute-audio"])
            page = browser.new_page(viewport={"width": 1480, "height": 980})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            expect(page.locator("#lbTableHost")).to_contain_text("L2_Aggressive")
            page.locator("[data-tsub=matches]").click()
            with page.expect_response(lambda r: r.url.endswith("/api/replay")) as event:
                page.locator("#matchTableBody button").first.click()
            data = event.value.json()
            assert data["stats"]["winner"] == res["matches"][0]["winner"]
            expect(page.locator("#tab-theater")).to_be_visible()
            page.locator("#speedSelect").select_option("0.25")
            page.locator("#btnPrev").click()
            page.locator("#btnNext").click()
            page.locator("#chkBoxes").check()
            page.locator("#btnReset").click()
            print("PASS archive, original replay, speed, frame controls and hitboxes")
            page.locator("[data-tab=bots]").click()
            expect(page.locator("#botListScroll")).to_contain_text("ppo_gru_baseline")
            page.locator("[data-tab=play]").click()
            page.locator("#exP1Bot").select_option("builtin:L2")
            page.locator("#exP2Bot").select_option("builtin:L3")
            page.locator("#exP1Fighter").select_option("sasuke")
            page.locator("#exP2Fighter").select_option("uryuu")
            page.locator("#exDelay").fill("0")
            with page.expect_response(lambda r: r.url.endswith("/api/exhibition"), timeout=60000) as event:
                page.locator("#btnLaunchExhibition").click()
            data = event.value.json()
            assert data["obs_delay_frames"] == 0 and data["p1"]["fighter_id"] == "sasuke"
            assert data["p2"]["fighter_id"] == "uryuu"
            expect(page.locator("#theaterSub")).to_contain_text("0f (0ms)")
            print("PASS model library, fighter selection, exhibition and zero-frame delay")
            page.locator("[data-tab=play]").click()
            page.locator("#newTournName").fill("browser-invalid-track")
            page.locator("#newTournTrack").select_option("pure_rl")
            page.locator("#btnStartTourn").click()
            expect(page.locator("#tournJobStatus")).to_contain_text("失败", timeout=30000)
            page.locator("#newTournName").fill("browser-stop")
            page.locator("#newTournTrack").select_option("open")
            page.locator("#btnStartTourn").click()
            expect(page.locator("#tournJobStatus")).to_contain_text("帧", timeout=30000)
            page.locator("#btnStopTourn").click()
            expect(page.locator("#tournJobStatus")).to_contain_text("技术中止", timeout=30000)
            status = json.loads((svc.results_dir/"browser-stop"/"leaderboard.json").read_text())
            assert status["status"] == "aborted"
            print("PASS invalid track feedback, live series status, operator stop and persisted result")
            page.goto((root / "viewer" / "index.html").as_uri())
            page.locator("#fileInput").set_input_files(replay)
            expect(page.locator("#metaTitle")).to_contain_text("Seed", timeout=30000)
            page.locator("#btnNext").click()
            expect(page.locator("#p1Stats")).to_contain_text("对局结果")
            assert not errors, errors
            print("PASS standalone compressed file import, playback and no uncaught page errors")
            browser.close()
    finally:
        http.shutdown()
        http.server_close()
        worker.join(5)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory))
