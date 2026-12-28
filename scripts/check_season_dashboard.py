"""Headless browser smoke test for season UI. All HTTP endpoints are mocked.
No real tournament, Python arena server, training, or seat changes occur."""
import json
import os
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import expect, sync_playwright

HTML = Path(__file__).resolve().parents[1] / "viewer" / "dashboard.html"
ZERO_CAREER = dict(games=0, score_rate=0, ko_kills=0, ko_deaths=0,
                   per_fighter_wr={}, wins=0, losses=0, draws=0, net_hp_diff=0,
                   total_damage_dealt=0, total_hp_lost=0)
S1 = dict(event_id="S1", status="active", entrants=[
    dict(seat_id="eligible", harness="Harness A", model_label="Model A", status="closed"),
    dict(seat_id="pending", harness="Harness B", model_label="Model B", status="created"),
], runs=[], ruleset_fingerprint="rule1", kernel_sha256="kernel1", kit_sha256="kit1")
S1_ROWS = [dict(harness="Harness A", model_label="Model A", elo=42.0, rank=1,
                wins=8, losses=4, unresolved_series=1, steps=600, seconds=20)]
state = {"active_event_id": None, "events": [], "comparison": {"events": []}}
S1_SUMMARY = dict(event_id="S1", tournament_id="S1-example", comparison_key="rule1-anchor1", elo_anchor="Strong_RL", rows=S1_ROWS)
calls = []
run_payloads = []

def bot(spec, name, tier=None, **kw):
    return dict(spec=spec, name=name, benchmark_tier=tier, kind="submission",
                arch="gru", track="pure_rl", receipt_valid=True, career=ZERO_CAREER, **kw)

refs = [bot("builtin:VERY_HARD", "VeryHard", "low"),
        bot("builtin:HELL", "Hell", "mid")]
strong = bot("submissions/strong_rl_benchmark", "Strong", "high")

def submissions(event_id):
    if event_id == "S1":
        return [bot("seat:eligible", "eligible", model_label="Model A", league_eligible=True),
                bot("seat:pending", "pending", model_label="Model B", league_eligible=False), strong]
    return [strong]

def training(event_id):
    if event_id == "S1":
        return [dict(name="eligible", model_label="Model A", harness="Harness A",
                     ready=True, league_eligible=True, steps=600, seconds=20, status="closed"),
                dict(name="pending", model_label="Model B", harness="Harness B",
                     ready=True, league_eligible=False, steps=30, seconds=10, status="closed but invalid")]
    return []

def route_handler(route):
    req = route.request
    u = urlparse(req.url)
    path = u.path
    event_id = parse_qs(u.query).get("event_id", [None])[0]
    calls.append((req.method, path, event_id))
    def answer(data, status=200):
        route.fulfill(status=status, content_type="application/json", body=json.dumps(data))
    if path == "/":
        route.fulfill(status=200, content_type="text/html; charset=utf-8", body=HTML.read_text(encoding="utf-8"))
    elif path == "/api/events":
        if req.method == "POST":
            payload = req.post_data_json
            event = payload["event_id"]
            if payload["action"] == "init":
                state["events"].append(S1)
                state["comparison"]["events"].append(S1_SUMMARY)
            if payload["action"] == "create":
                state["events"].append(dict(event_id=event, status="active", entrants=[], runs=[]))
            if payload["action"] == "close":
                season=next(e for e in state["events"] if e["event_id"]==event)
                season["status"]="sealed"
            else:
                state["active_event_id"] = event
        answer(state)
    elif path == "/api/bots":
        assert event_id in ("S1", "S2") or event_id is None and state["active_event_id"] is None
        answer(dict(event_id=event_id, builtins=refs, submissions=submissions(event_id),
                    training=training(event_id), strong_benchmark_ready=True))
    elif path == "/api/training":
        assert event_id in ("S1", "S2")
        answer(dict(event_id=event_id, training=training(event_id)))
    elif path == "/api/tournaments":
        answer(dict(tournaments=[], unfinished=[], standalone_replays=[
            dict(name="legacy-replay", replay_path="not-a-real-replay", updated_at="today")
        ] if event_id is None else []))
    elif path == "/api/maps":
        answer(dict(maps=[]))
    elif path == "/api/tournament/active":
        answer(dict(jobs=[]))
    elif path == "/api/tournament/run":
        run_payloads.append(req.post_data_json)
        # Never start a real or mock job; returning a controlled denial is deliberate.
        answer({"error": "Browser smoke only: match not launched"}, 409)
    else:
        answer({"error": "Mock media unavailable"}, 404)

def run():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=os.environ.get("BVN_BROWSER") or None, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/*", route_handler)
        page.goto("http://bvn-season-test.local/")
        season = page.locator("#seasonSelect")
        active = page.locator("#seasonActiveBadge")
        start = page.locator("#btnStartTourn")
        roster = page.locator("#newTournBotChecks input")
        expect(page.locator("#btnCreateSeason")).to_have_text("初始化 S1")
        expect(page.locator("#btnCreateSeason")).to_be_enabled()
        page.locator('[data-tab="play"]').click()
        expect(page.locator("#btnStartLiveDuel")).to_be_enabled()
        expect(start).to_be_disabled()
        page.locator("#btnCreateSeason").click()
        expect(season).to_have_value("S1")
        expect(active).to_contain_text("S1")
        expect(page.locator("#trainingView .seat-row")).to_have_count(2)
        page.locator('[data-tab="play"]').click()
        expect(roster).to_have_count(4)
        assert all(box.is_disabled() for box in roster.all())
        assert roster.evaluate_all("(nodes) => nodes.map(n => n.value).includes('seat:eligible')")
        assert not roster.evaluate_all("(nodes) => nodes.map(n => n.value).includes('seat:pending')")
        expect(start).to_be_enabled()
        expect(page.locator("#newTournMaps")).to_be_disabled()
        expect(page.locator("#newTournSeeds")).to_be_disabled()
        start.click()
        expect(page.locator("#tournJobStatus")).to_contain_text("Browser smoke only")
        assert run_payloads[-1]["event_id"] == "S1" and run_payloads[-1]["track"] == "league"
        assert "bots" not in run_payloads[-1], run_payloads[-1]
        assert run_payloads[-1]["maps"] == "all" and run_payloads[-1]["seeds"] == 1

        page.locator("#btnCreateSeason").click()
        expect(season).to_have_value("S2")
        expect(active).to_contain_text("S2")
        expect(page.locator("#trainingView .seat-row")).to_have_count(0)
        # Summary can mention older models; current-season roster and archive cannot.
        expect(page.locator("#botListScroll")).not_to_contain_text("eligible")
        page.locator('[data-tab="play"]').click()
        expect(roster).to_have_count(3)
        expect(start).to_be_disabled()
        assert ("GET", "/api/bots", "S2") in calls
        assert ("GET", "/api/tournaments", "S2") in calls

        season.select_option("S1")
        expect(season).to_have_value("S1")
        expect(active).to_contain_text("S2")
        expect(roster).to_have_count(4)
        expect(start).to_be_disabled()
        expect(page.locator("#btnActivateSeason")).to_be_enabled()
        page.locator("#btnActivateSeason").click()
        expect(active).to_contain_text("S1")
        expect(page.locator("#trainingView .seat-row")).to_have_count(2)
        page.locator('[data-tab="play"]').click()
        expect(start).to_be_enabled()
        # Explicitly sealing signup cannot deadlock the first official league.
        page.on("dialog",lambda d:d.accept())
        page.locator("#btnCloseSeason").click()
        expect(page.locator("#seasonMeta")).to_contain_text("已封存")
        page.locator('[data-tab="play"]').click()
        expect(start).to_be_enabled()
        expect(page.locator("#btnActivateSeason")).to_be_disabled()

        # All archives are view-only and do not fetch a merged model/career list.
        unscoped_before=sum(c==("GET", "/api/bots", None) for c in calls)
        season.select_option("all")
        expect(season).to_have_value("all")
        expect(page.locator("#archiveGrid")).to_contain_text("legacy-replay")
        expect(page.locator("#tsub-archive")).to_be_visible()
        expect(page.locator("#seasonComparisonArchive")).to_contain_text("Model A")
        expect(page.locator("#seasonComparisonArchive")).to_contain_text("42.0")
        expect(page.locator("#seasonComparisonArchive")).to_contain_text("8 / 4 / 1")
        expect(page.locator("#seasonComparisonArchive .season-summary-row .pill").filter(has_text="同一可比组")).to_have_count(0)
        page.locator('[data-tab="play"]').click()
        expect(start).to_be_disabled()
        assert sum(c==("GET", "/api/bots", None) for c in calls)==unscoped_before
        assert not errors, errors
        assert len(run_payloads) == 1
        browser.close()
    print("Season dashboard browser checks passed: automatic roster, create/switch, historical read-only, archive/comparison; zero games launched.")

if __name__ == "__main__":
    run()
