"""Local integration test with copies of the two historic entrants and a private registry."""
from pathlib import Path
import os
import time
import shutil
import tempfile
import threading
from http.server import ThreadingHTTPServer

from playwright.sync_api import sync_playwright, expect
from bvn_arena import event_registry as events
from bvn_arena.dashboard_server import ArenaHubService, make_handler


def stage(root):
    source = Path(__file__).resolve().parents[1]
    shutil.copytree(source/"data",root/"data")
    for name in ["viewer/dashboard.html","viewer/index.html","results/seats/kit.zip"]:
        (root/name).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/name,root/name)
    seats=root/"results/seats"
    runtime=Path("results/seats/runtime/Lib/site-packages/bvn_arena")
    (root/runtime).mkdir(parents=True)
    for p in (source/runtime).iterdir():
        if p.suffix in (".py",".pyd"):
            shutil.copyfile(p,root/runtime/p.name)
    strong="submissions/"+events.STRONG
    shutil.copytree(source/"results/seats/dsh_01"/strong,root/strong)
    for eid,seat in [("S1","dsh_01"),("S2","antigravity_01")]:
        events.mutate(root,"init" if eid=="S1" else "create",eid)
        events.reserve_entrant(root,seat,seat.split("_")[0])
        events.set_entrant_state(root,seat,"created")
        for suffix in [".id",".clock.json"]:
            shutil.copyfile(source/"results/seats"/(seat+suffix),seats/(seat+suffix))
        for name in (seat,events.STRONG):
            dest=seats/seat/"submissions"/name
            dest.mkdir(parents=True)
            for f in events.MODEL_FILES:
                shutil.copyfile(source/"results/seats"/seat/"submissions"/name/f,dest/f)
        events.mutate(root,"close",eid)


def verify_resume(svc):
    for resume in (False,True):
        req=dict(name="s2_final",event_id="S2",track="league",workers=1,resume=resume)
        job=svc.start_tournament_job(req)
        deadline=time.monotonic()+100
        stopped=False
        while job["status"]=="running":
            if not stopped and (job.get("live") or time.monotonic()>=deadline):
                svc.stop_job(job["job_id"])
                stopped=True
            time.sleep(.1)
        assert job["status"]=="aborted" and job.get("live"), job
        assert "s2_final" in svc.list_tournaments("S2")["unfinished"]
        assert "s2_final" not in svc.list_tournaments("S1")["unfinished"]
        assert not events.summary(svc.root)["comparison"]["events"]
        try:
            svc.start_tournament_job(dict(name="s2_final",resume=True,event_id="S1"))
        except ValueError as exc:
            assert "其他赛季" in str(exc)
        else:
            raise AssertionError("cross-season resume")
    print("PASS official validation, abort, same-season recovery and rejected foreign recovery")


def run(root):
    stage(root)
    svc=ArenaHubService(root)
    for eid in ("S1","S2"):
        assert not svc.preflight(eid)["errors"], svc.preflight(eid)
    before=(root/"results/events/registry.json").read_bytes()
    http=ThreadingHTTPServer(("127.0.0.1",0),make_handler(svc))
    worker=threading.Thread(target=http.serve_forever,daemon=True)
    worker.start()
    try:
        with sync_playwright() as pw:
            browser=pw.chromium.launch(executable_path=os.environ.get("BVN_BROWSER"),
                                        headless=True, args=["--mute-audio"])
            page=browser.new_page(viewport={"width":1440,"height":900})
            errors=[]
            page.on("pageerror",lambda error:errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{http.server_port}/")
            el=page.locator
            expect(el("#seasonSelect")).to_have_value("S2")
            expect(el("#trainingView .seat-row")).to_have_count(1)
            expect(el("#trainingView .seat-row")).to_contain_text("antigravity_01")
            el("[data-tab=play]").click()
            el("#seasonCheck").click()
            expect(el("#checkResult")).to_contain_text("检查通过")
            el("#btnFriendly").click()
            expect(el("#friendStart")).to_be_enabled(timeout=15000)
            with page.expect_response(lambda r:r.url.endswith("/api/friendly"),timeout=60000) as response:
                el("#friendStart").click()
            assert response.value.ok, response.value.text()[:300]
            expect(el("#tab-theater")).to_be_visible()
            el("#btnFriendly").click()
            el("#friendlyHistory button").first.click()
            expect(el("#friendlyDialog")).to_be_hidden()
            assert len(svc.friendlies())==1
            print("PASS cross-season friendly with real ONNX copies and separate replay")
            el("[data-tab=play]").click()
            el("#newTournTrack").select_option("open")
            el("#newTournName").fill("scratch_open")
            el("#newTournMaps").select_option("public")
            el("#newTournWorkers").select_option("1")
            el("#btnStartTourn").click()
            expect(el("#tournJobStatus")).to_contain_text("帧",timeout=45000)
            el("#btnStopTourn").click()
            expect(el("#tournSelect")).to_have_value("scratch_open",timeout=45000)
            assert svc.list_tournaments("S2")["tournaments"][0]["kind"]=="practice"
            assert not svc.list_tournaments("S1")["tournaments"]
            assert (root/"results/events/registry.json").read_bytes()==before
            el("#seasonSelect").select_option("S1")
            expect(el("#trainingView .seat-row")).to_contain_text("dsh_01")
            expect(el("#archiveGrid")).not_to_contain_text("scratch_open")
            print("PASS season selector, preflight, unranked abort and unchanged registry")
            assert not errors,errors
            browser.close()
    finally:
        http.shutdown()
        http.server_close()
        worker.join(5)
    verify_resume(svc)


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder))
