"""Run the actual dashboard and standalone viewer in Chromium (Playwright required)."""
import json
import os
import shutil
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from bvn_arena import TournamentRunner, default_data_dir, event_registry as events
from bvn_arena.dashboard_server import ArenaHubService, make_handler


def run(root):
    source = default_data_dir().parent
    shutil.copytree(source / "data", root / "data")
    (root / "viewer").mkdir()
    for page in ("dashboard.html", "index.html"):
        shutil.copyfile(source / "viewer" / page, root / "viewer" / page)
    shutil.copytree(source / "tests/legacy_models" / "ppo_gru_baseline", root / "submissions" / "ppo_gru_baseline")
    svc = ArenaHubService(root)
    # A new offline fixture registry keeps these cups scoped; no host registry is opened.
    strong = "submissions/strong_rl_benchmark"
    shutil.copytree(source/strong,root/strong)
    from unittest.mock import patch
    from zipfile import ZipFile
    seats=root/"results/seats"
    seats.mkdir(parents=True,exist_ok=True)
    with ZipFile(seats/"kit.zip","w") as pack:
        for file in ("SPEC.md","AGENT_PROMPT_TEMPLATE.md"):
            pack.write(source/"starter_kit"/file,"starter_kit/"+file)
    runtime=patch.object(events,"_runtime_signature",return_value={"test":"browser"})
    runtime.start()
    events.initialize(root)
    cup = svc.results_dir / "browser-fixture"
    res = TournamentRunner(
        ["builtin:VERY_HARD", "builtin:HELL", "builtin:L1_SPAM_ATTACK"],
        fighters=("ichigo",),
        maps=("shumatsu_no_tani",),
        replay_mode="compact",
        output_dir=cup, event_id="S1",
    ).run()
    replay = cup / res["matches"][0]["replay_path"]
    # An actual intentionally nonconforming entrant produces official DQ rounds after side swaps.
    invalid = root / "submissions" / "invalid-action"
    invalid.mkdir()
    (invalid / "bot.py").write_text("from bvn_arena import FighterBot\nclass Entry(FighterBot):\n"
        "    def act(self, obs): return -1\ndef create_bot(): return Entry()\n", encoding="utf-8")
    dq_cup = svc.results_dir / "dq-fixture"
    dq = TournamentRunner([str(invalid), "builtin:L2"], fighters=("ichigo",), output_dir=dq_cup,event_id="S1").run()
    full_replay = dq_cup / dq["matches"][0]["replay_path"]
    shutil.copyfile(full_replay, svc.results_dir / "sample.replay.json.gz")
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
            page.locator("[data-tsub=review]").click()
            review = page.locator("#tsub-review")
            expect(review).to_contain_text(f"{res['total_series']} 场 BO3")
            expect(review).to_contain_text("逐图剔除范围")
            expect(review).to_contain_text("镜像对局与未决原因")
            page.locator("#loadInputs").click()
            expect(review).to_contain_text(f"{res['total_matches']} 局通过摘要校验", timeout=30000)
            expect(review).to_contain_text("防御请求")
            print("PASS series review and input/contact audit")
            page.locator("[data-tsub=coverage]").click()
            expect(page.locator("#coverageHost")).to_contain_text("局核验通过", timeout=30000)
            page.locator("#coverageHost button").first.click()
            expect(page.locator("#move0")).to_contain_text("GUARD")
            page.locator("[data-tsub=overview]").click()
            # Test interactive bot subset filtering chip + fixed BT anchor rescoring
            expect(page.locator("#tournFilterBar")).to_be_visible()
            expect(page.locator("#tournFilterChips .bot-chip")).to_have_count(3)
            with page.expect_response(lambda r: "/api/tournaments/browser-fixture?" in r.url and "exclude=" in r.url):
                page.locator("#tournFilterChips .bot-chip", has_text="L1_SpamAttack").click()
            expect(page.locator("#lbTableHost")).not_to_contain_text("L1_SpamAttack")
            expect(page.locator("#btnResetTournFilter")).to_be_visible()
            with page.expect_response(lambda r: "/api/tournaments/browser-fixture" in r.url):
                page.locator("#btnResetTournFilter").click()
            expect(page.locator("#lbTableHost")).to_contain_text("L1_SpamAttack")
            # Keep only the final pairing. Its archive indices exceed the filtered list length.
            with page.expect_response(lambda r: "/api/tournaments/browser-fixture?" in r.url and "exclude=" in r.url):
                page.locator("#tournFilterChips .bot-chip", has_text="COM_VeryHard").click()
            expect(page.locator("#lbTableHost")).not_to_contain_text("COM_VeryHard")
            page.locator("[data-tsub=matches]").click()
            with page.expect_response(lambda r: r.url.endswith("/api/replay")) as event:
                page.locator("#matchTableBody button").last.click()
            assert event.value.request.post_data_json["match_index"] == len(res["matches"]) - 1
            expect(page.locator("#tab-theater")).to_be_visible()
            page.locator("[data-tab=tournaments]").click()
            with page.expect_response(lambda r: "/api/tournaments/browser-fixture" in r.url):
                page.locator("#btnResetTournFilter").click()
            expect(page.locator("#lbTableHost")).to_contain_text("COM_VeryHard")
            print("PASS filtered replay opens with original archive index")
            # Check Matchups sub-tab (4x4 fighter matrix + tactical profile)
            page.locator("[data-tsub=matchups]").click()
            expect(page.locator("#fighterMatrixHost")).to_contain_text("一护")
            expect(page.locator("#tacticalProfileHost")).to_contain_text("COM_Hell")
            print("PASS interactive bot subset filter, fixed BT anchor, 4x4 matrix and tactical profiles")
            expect(page.locator("#archiveGrid")).not_to_contain_text("sample.replay.json.gz")
            page.locator("#seasonSelect").select_option("all")
            expect(page.locator("#archiveGrid")).to_contain_text("sample.replay.json.gz")
            page.locator("#seasonSelect").select_option("S1")
            expect(page.locator("#archiveGrid")).not_to_contain_text("sample.replay.json.gz")
            page.locator("#tournSelect").select_option("browser-fixture")
            expect(page.locator("#archiveGrid .active")).to_contain_text("browser-fixture")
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
            expect(page.locator("#botListScroll")).not_to_contain_text("ppo_gru_baseline")
            expect(page.locator("#botListScroll")).to_contain_text("COM_VeryHard")
            expect(page.locator("#botListScroll")).to_contain_text("COM_Hell")
            page.locator("[data-tab=play]").click()
            page.locator("#exP1Bot").select_option("builtin:VERY_HARD")
            page.locator("#exP2Bot").select_option("builtin:HELL")
            page.locator("#exP1Fighter").select_option("sasuke")
            page.locator("#exP2Fighter").select_option("uryuu")
            page.locator("#exMapSelect").select_option("seireitei")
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
            assert data["map"]["map_id"] == "seireitei"
            expect(page.locator("#theaterSub")).to_contain_text("0f (0ms)")
            print("PASS 3-tier benchmark library, multi-map exhibition and zero-frame delay")
            # Exercise real-time Play vs AI session lifecycle
            page.locator("[data-tab=play]").click()
            page.locator("#liveP2Bot").select_option("builtin:VERY_HARD")
            page.locator("#liveMapSelect").select_option("shumatsu_no_tani")
            with page.expect_response(lambda r: r.url.endswith("/api/play/start"), timeout=30000):
                page.locator("#btnStartLiveDuel").click()
            expect(page.locator("#liveDuelBar")).to_be_visible()
            expect(page.locator("#btnLiveReady")).to_be_visible()
            expect(page.locator("#frameLabel")).to_have_text("Frame 0 / 0")
            with page.expect_response(lambda r: r.url.endswith("/api/play/step"), timeout=12000):
                page.locator("#btnLiveReady").click()
            page.keyboard.down("KeyD")
            page.wait_for_timeout(250)
            page.keyboard.up("KeyD")
            with page.expect_response(lambda r: r.url.endswith("/api/play/stop"), timeout=30000):
                page.locator("#btnStopLiveDuel").click()
            expect(page.locator("#liveDuelBar")).to_be_hidden()
            print("PASS real-time Play vs AI start, keyboard step and stop-to-replay")
            page.locator("[data-tab=play]").click()
            page.locator("#newTournName").fill("browser-invalid-track")
            page.locator("#newTournTrack").select_option("pure_rl")
            expect(page.locator("#btnStartTourn")).to_be_disabled()
            expect(page.locator("#scheduleHint")).to_contain_text("共 0 场 BO3")
            page.locator("#newTournName").fill("browser-stop")
            page.locator("#newTournTrack").select_option("open")
            page.locator("#newTournWorkers").select_option("1")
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
            page.locator("#fileInput").set_input_files(full_replay)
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
        runtime.stop()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory))
