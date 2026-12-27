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
    # An actual intentionally nonconforming entrant produces official DQ rounds after side swaps.
    invalid = root / "submissions" / "invalid-action"
    invalid.mkdir()
    (invalid / "bot.py").write_text("from bvn_arena import FighterBot\nclass Entry(FighterBot):\n"
        "    def act(self, obs): return -1\ndef create_bot(): return Entry()\n", encoding="utf-8")
    dq_cup = svc.results_dir / "dq-fixture"
    dq = TournamentRunner([str(invalid), "builtin:L2"], fighters=("ichigo",), output_dir=dq_cup).run()
    shutil.copyfile(replay, svc.results_dir / "sample.replay.json.gz")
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
            # Observe labels actually painted by the canvas, not just the replay's JSON.
            page.add_init_script("""const fill = CanvasRenderingContext2D.prototype.fillText;
                window.seenUnlimited = false;
                CanvasRenderingContext2D.prototype.fillText = function (text, ...args) {
                    if (text === '∞') window.seenUnlimited = true;
                    return fill.call(this, text, ...args);
                };""")
            base = f"http://127.0.0.1:{http.server_port}"
            page.goto(base + "/")
            expect(page.locator("#lbTableHost")).to_contain_text("L2_Aggressive")
            # dq was saved last; select the older cup and ensure the select and detail stay in sync.
            expect(page.locator("#tournSelect")).to_have_value("dq-fixture")
            page.locator("#tournSelect").select_option("browser-fixture")
            expect(page.locator("#archiveGrid .active")).to_contain_text("browser-fixture")
            expect(page.locator("#tournSelect")).to_have_value("browser-fixture")
            leader = res["leaderboard"][0]
            expect(page.locator("#lbTableHost")).to_contain_text(
                f"小局 {leader['round_wins']}胜 / {leader['round_losses']}负 / {leader['round_draws']}平 · "
                f"未决 {leader.get('unresolved_rounds','未记录')}")
            expect(page.locator("#archiveGrid")).to_contain_text("sample.replay.json.gz")
            page.locator("[data-tsub=matches]").click()
            page.locator("#seriesScores summary").click()
            first_series = res["series"][0]
            row = page.locator("#seriesScoresHost tbody tr").first
            expect(row.locator("td").nth(1)).to_have_text(first_series["p1_bot"])
            expect(row.locator("td").nth(2)).to_have_text(" : ".join(map(str, first_series["score"])))
            expect(row.locator("td").nth(3)).to_have_text(first_series["p2_bot"])
            with page.expect_response(lambda r: r.url.endswith("/api/replay")) as event:
                page.locator("#matchTableBody button").first.click()
            data = event.value.json()
            assert data["stats"]["winner"] == res["matches"][0]["winner"]
            assert data["round_time_frames"] == 0
            page.wait_for_function("window.seenUnlimited === true")
            for index, key in enumerate(("p1", "p2")):
                fighter = data[key]["fighter_id"]
                base_hp = json.loads((root / "data" / "fighters" / f"{fighter}.json").read_text(encoding="utf-8"))["max_hp"]
                assert data["frames"][0]["fighters"][index]["hp"] == 2 * base_hp
            expect(page.locator("#tab-theater")).to_be_visible()
            page.locator("#speedSelect").select_option("0.25")
            page.locator("#btnPrev").click()
            page.locator("#btnNext").click()
            page.locator("#chkBoxes").check()
            page.locator("#btnReset").click()
            print("PASS archive selection retained, swapped-side BO3 scores, original replay, infinite HUD, doubled HP, speed and frame controls")
            page.locator("[data-tab=tournaments]").click()
            page.locator("#tournSelect").select_option("dq-fixture")
            expect(page.locator("#archiveGrid .active")).to_contain_text("dq-fixture")
            page.locator("[data-tsub=matches]").click()
            page.locator("#fltFinish").select_option("dq")
            rows = page.locator("#matchTableBody tr")
            expect(rows).to_have_count(len(dq["matches"]))
            round2 = dq["matches"][1]
            with page.expect_response(lambda r: r.url.endswith("/api/replay")) as event:
                rows.nth(1).locator("button").click()
            round2_replay = event.value.json()
            assert round2_replay["seed"] == round2["seed"]
            assert round2_replay["stats"]["finish_reason"] == round2["finish_reason"]
            assert round2_replay["stats"]["winner"] == round2["winner"]
            print("PASS actual isolated entrant DQ, archived alternate-side round selected and matched to referee")
            # Reject invalid requests immediately at the actual API before creating a job.
            both = {"bots":["builtin:L2","builtin:L3"]}
            for opts in ({"seeds":0}, {"seeds":1.5}, {"timeout_ms":500},
                         {"obs_delay_frames":0}, {"max_env_steps":100}):
                assert page.request.post(base+"/api/tournament/run", data={**both,**opts}).status == 400
            for opts in ({"seed":-1}, {"seed":1.5}, {"obs_delay_frames":61}, {"obs_delay_frames":False}):
                assert page.request.post(base+"/api/exhibition", data=opts).status == 400
            print("PASS HTTP form bounds and fixed official rule rejection")
            page.locator("[data-tab=bots]").click()
            expect(page.locator("#botListScroll")).to_contain_text("ppo_gru_baseline")
            page.locator("[data-tab=play]").click()
            page.locator("#exP1Bot").select_option("builtin:L2")
            page.locator("#exP2Bot").select_option("builtin:L3")
            page.locator("#exP1Fighter").select_option("sasuke")
            page.locator("#exP2Fighter").select_option("uryuu")
            page.locator("#exDelay").fill("0.5")
            page.locator("#btnLaunchExhibition").click()
            assert not page.locator("#exDelay").evaluate("el => el.validity.valid")
            expect(page.locator("#tab-play")).to_be_visible()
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
            status = json.loads((svc.results_dir/"browser-stop"/"leaderboard.json").read_text(encoding="utf-8"))
            assert status["status"] == "aborted"
            expect(page.locator("#tournSelect")).to_have_value("browser-stop")
            champ = page.locator("#tournKpis .kpi").first
            expect(champ).to_contain_text("未决")
            expect(champ).not_to_contain_text("Elo")
            expect(champ).not_to_contain_text("%")
            active_card = page.locator("#archiveGrid .active")
            expect(active_card).to_contain_text("未决")
            expect(active_card).not_to_contain_text("%")
            if any(m["finish_reason"].startswith("technical_abort") for m in status["matches"]):
                page.locator("[data-tsub=matches]").click()
                page.locator("#fltFinish").select_option("technical_abort")
                expect(page.locator("#matchTableBody")).to_contain_text("technical_abort")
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
