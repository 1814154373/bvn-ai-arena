"""Human opening, real keyboard and stale-room races via the same HTTP UI as the EXE.
Run: python tests/dashboard_live_ready_browser.py   (requires Chromium + Playwright)
The only fixture media is a test-generated one-pixel swatch, never an original game asset.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
import threading
import time
import zlib
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from bvn_arena.dashboard_server import ArenaHubService, make_handler
from bvn_arena import default_data_dir


def rgb_pixel():
    def chunk(kind, data):
        return struct.pack("!I", len(data)) + kind + data + struct.pack("!I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!2I5B", 1,1,8,2,0,0,0)) +
            chunk(b"IDAT", zlib.compress(b"\0\x40\x80\xc0")) + chunk(b"IEND", b""))


def run(root):
    source = default_data_dir().parent
    shutil.copytree(source/"data", root/"data")
    (root/"viewer").mkdir()
    shutil.copyfile(source/"viewer/dashboard.html", root/"viewer/dashboard.html")
    assets = root/"viewer/assets"
    for path in ("maps","fighters","vfx","portraits"):
        (assets/path).mkdir(parents=True)
    (assets/"maps/manifest.json").write_text(json.dumps([
        {"id":"seireitei", "name":"fixture stage", "faction":"any", "image":"/assets/maps/stage.png"}]))
    (assets/"vfx/manifest.json").write_text(json.dumps({"noncritical":{"url":"/assets/vfx/late.png"}}))
    pixel = rgb_pixel()
    for rel in ("maps/stage.png", "vfx/late.png", "fighters/ichigo.png","fighters/sasuke.png"):
        (assets/rel).write_bytes(pixel)
    for fid in ("ichigo","sasuke"):
        (assets/f"fighters/{fid}.json").write_text(json.dumps({
            "id":fid,"atlas":f"/assets/fighters/{fid}.png","frames":[[0,0,1,1,0,1]],"anims":{"idle":[0]}}))
        (assets/f"portraits/{fid}_hud.png").write_bytes(pixel)

    block_start, entered_start, release_start = [threading.Event() for _ in range(3)]
    block_stop, entered_stop, release_stop = [threading.Event() for _ in range(3)]
    late = {}
    stale_protocol = threading.Event()
    class Service(ArenaHubService):
        def start_play_session(self, req):
            result = super().start_play_session(req)
            if stale_protocol.is_set():
                stale_protocol.clear()
                late["legacy_sid"] = result["session_id"]
                result = dict(result, replay=dict(result["replay"], ruleset_id="arena_live_v1"))
            if block_start.is_set():
                block_start.clear()
                late["sid"] = result["session_id"]; entered_start.set()
                release_start.wait(25)
            return result

        def stop_play_session(self, req):
            result = super().stop_play_session(req)
            if req.get("discard") is not True and block_stop.is_set():
                block_stop.clear(); entered_stop.set(); release_stop.wait(25)
            return result

    # Disable symmetric left/right jitter only in this disposable fixture so we
    # can deliberately reverse the two spawns in the second match.
    rules_path = root/"data/rules/sports_v1.json"
    rules_path.write_text(json.dumps(json.loads(rules_path.read_text()) | {"spawn_jitter_x":0}))
    svc = Service(root)
    def snapshot(sid):
        with svc._play_lock:
            return json.loads(svc._play_sessions[sid]["env"].current_snapshot_json())
    def exists(sid):
        with svc._play_lock:
            return sid in svc._play_sessions

    slow = {f"/assets/{p}":threading.Event() for p in ("maps/stage.png","fighters/ichigo.png","vfx/late.png")}
    class SlowAssets(make_handler(svc)):
        def do_GET(self):
            if gate := slow.get(self.path):
                gate.wait(25)
            super().do_GET()

    http = ThreadingHTTPServer(("127.0.0.1",0), SlowAssets)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(executable_path=os.getenv("BVN_BROWSER") or shutil.which("chromium"),
                                         headless=True,args=["--mute-audio"])
            page = browser.new_page(viewport={"width":1320,"height":820})
            page.add_init_script("""const real = CanvasRenderingContext2D.prototype.drawImage;
              window.openingDraws = new Set();
              CanvasRenderingContext2D.prototype.drawImage = function(im,...args) {
                if(this.canvas.id==='arenaCanvas' && im.currentSrc)
                  window.openingDraws.add(new URL(im.currentSrc).pathname);
                return real.call(this,im,...args);
              };""")
            errors, calls = [], []
            page.on("pageerror",lambda e: errors.append(str(e)))
            def record(req):
                if req.url.endswith("/api/play/step"): calls.append((time.monotonic(), req.post_data_json))
            page.on("request",record)
            page.goto(f"http://127.0.0.1:{http.server_port}/", wait_until="domcontentloaded")
            def select(fid="ichigo", map_id="seireitei"):
                page.locator("[data-tab=play]").click()
                page.locator("#liveP1Fighter").select_option(fid)
                page.locator("#liveP2Bot").select_option("builtin:HELL")
                page.locator("#liveP2Fighter").select_option("sasuke")
                page.locator("#liveMapSelect").select_option(map_id)
            def open_match(fid="ichigo", map_id="seireitei"):
                select(fid,map_id)
                with page.expect_response(lambda r:r.url.endswith("/api/play/start")) as got:
                    page.locator("#btnStartLiveDuel").click()
                return got.value.json()["session_id"]
            ready = page.locator("#btnLiveReady")
            title = page.locator("#liveOpeningTitle")
            sid = open_match()
            before = snapshot(sid)
            assert before["frame"] == 0
            page.wait_for_timeout(1200)
            assert not calls and snapshot(sid) == before
            expect(ready).to_be_hidden()
            slow["/assets/fighters/ichigo.png"].set()
            page.wait_for_timeout(150)
            assert not calls and snapshot(sid) == before
            expect(ready).to_be_hidden()
            slow["/assets/maps/stage.png"].set()
            # Optional VFX is still stalled; both real sprite atlas draw calls and the
            # stage must already have happened when the ready button is first usable.
            expect(ready).to_be_visible(timeout=12000)
            expect(title).to_contain_text("画面已就绪")
            draws = set(page.evaluate("Array.from(window.openingDraws)"))
            assert {"/assets/maps/stage.png","/assets/fighters/ichigo.png","/assets/fighters/sasuke.png"} <= draws, draws
            assert snapshot(sid) == before and not calls
            page.keyboard.down("KeyJ")  # never release as an attack when the room opens
            confirmed_at = time.monotonic()
            page.keyboard.press("Enter")
            for n in ("3","2","1"):
                expect(title).to_have_text(n)
                assert not calls and snapshot(sid) == before
            page.wait_for_function("replay.frames.length >= 3")
            assert calls and calls[0][1]["action"] == calls[0][1]["second_action"] == 0
            elapsed_ms = round((calls[0][0] - confirmed_at) * 1000)
            assert elapsed_ms >= 3000, elapsed_ms
            page.keyboard.up("KeyJ")
            page.keyboard.down("KeyD")
            page.wait_for_function("replay.frames.some(f=>f.fighters[0].last_action===2)")
            page.keyboard.up("KeyD")
            assert all(payload["session_id"] == sid for _,payload in calls)
            print(f"PASS slow atlas/stage: frame 0, HP {[f['hp'] for f in before['fighters']]}, "
                  f"no movement before Ready + 3/2/1; first step {elapsed_ms}ms after confirmation; "
                  "both opening sprites drawn, optional FX not blocking, fresh keyboard movement.")
            slow["/assets/vfx/late.png"].set()

            block_stop.set()
            page.locator("#btnStopLiveDuel").click()
            assert entered_stop.wait(3)
            # Reverse spawn only in this disposable map to cover the human on either side.
            mappath = root/"data/maps/seireitei.json"
            level = json.loads(mappath.read_text())
            level["spawn_p1_x"],level["spawn_p2_x"] = level["spawn_p2_x"],level["spawn_p1_x"]
            mappath.write_text(json.dumps(level))
            sid2 = open_match("uryuu")  # missing local fighter art is an explicit fallback, not an autostart
            expect(ready).to_be_visible()
            expect(title).to_contain_text("简化画面")
            release_stop.set()
            page.wait_for_timeout(200)
            assert page.evaluate("liveSession?.session_id") == sid2
            reverse = snapshot(sid2)
            assert reverse["frame"] == 0 and not exists(sid)
            assert before["fighters"][0]["x"] < before["fighters"][1]["x"]
            assert reverse["fighters"][0]["x"] > reverse["fighters"][1]["x"]
            # Real navigation while counting down: cancel, do not let the timer leak.
            with page.expect_response(lambda r:r.url.endswith("/api/play/ready")):
                ready.click()
            expect(title).to_have_text("3")
            select("naruto")
            page.wait_for_timeout(200)
            assert not exists(sid2)

            block_start.set()
            page.locator("#btnStartLiveDuel").click()
            assert entered_start.wait(5)
            sid3 = open_match("sasuke")
            expect(ready).to_be_visible()
            release_start.set()
            page.wait_for_timeout(250)
            assert page.evaluate("liveSession?.session_id") == sid3
            assert not exists(late["sid"])
            with page.expect_response(lambda r:r.url.endswith("/api/play/ready")):
                ready.click()
            page.reload(wait_until="domcontentloaded")
            page.wait_for_timeout(3300)
            assert not exists(sid3) and page.evaluate("liveSession") is None
            assert all(payload["session_id"] == sid for _,payload in calls)
            sid4 = open_match("sasuke", "shumatsu_no_tani")  # no art for this stage
            expect(ready).to_be_visible()
            expect(title).to_contain_text("简化画面")
            assert page.evaluate("activeStage") is None and snapshot(sid4)["frame"] == 0
            page.locator("[data-tab=play]").click()
            print("PASS missing-media fallback opt-in, stop/start out-of-order replies, leave during countdown and refresh; no later room advanced.")
            # Simulate a stale pre-migration service answering a current 20-action page.
            stale_protocol.set()
            select("ichigo", "seireitei")
            with page.expect_response(lambda r:r.url.endswith("/api/play/stop") and r.request.post_data_json.get("discard") is True and r.request.post_data_json.get("session_id") == late.get("legacy_sid")) as discarded:
                stale_sid = open_match()
            assert discarded.value.request.post_data_json["session_id"] == stale_sid
            expect(page.locator("#toast")).to_contain_text("旧版输入规则")
            assert not exists(stale_sid) and page.evaluate("liveSession") is None
            assert all(payload["session_id"] != stale_sid for _,payload in calls)
            print("PASS current dashboard refuses an old room before play, reports the mismatch and discards it.")
            assert not errors,errors
            browser.close()
    finally:
        for flag in [*slow.values(),release_start,release_stop]:
            flag.set()
        http.shutdown(); http.server_close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
