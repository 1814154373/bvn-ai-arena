"""Real Chromium keyboard -> dashboard HTTP -> native engine -> stop replay.
Run from a checkout: python tests/dashboard_human_controls_e2e.py
Set BVN_BROWSER to a Chromium executable if needed. Private game media not needed.
"""
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
ROSTER = ("ichigo", "naruto", "sasuke", "uryuu")


async def wait(page, expression, ms=18000):
    await page.wait_for_function(expression, polling=10, timeout=ms)


async def start(page, fighter, bot, ready=True):
    await page.locator('[data-tab="play"]').click()
    await page.select_option('#liveP1Fighter', fighter)
    await page.select_option('#liveP2Fighter', 'ichigo')
    await page.select_option('#liveP2Bot', bot)
    await page.select_option('#liveStartQi', '100' if bot == 'submissions/qa-idle' else 'default')
    await page.select_option('#liveMapSelect', 'standard_arena')
    async with page.expect_response(lambda r: r.url.endswith('/api/play/start')) as pending:
        await page.click('#btnStartLiveDuel')
    initial = await (await pending.value).json()
    assert initial['session_id'] and initial['phase'] == 'waiting_ready'
    assert [f['frame'] for f in initial['replay']['frames']] == [0]
    if ready:
        async with page.expect_response(lambda r: r.url.endswith('/api/play/step'), timeout=20000):
            await page.click('#btnLiveReady')
    return initial


async def stop(page):
    async with page.expect_response(lambda r: r.url.endswith('/api/play/stop')) as pending:
        await page.click('#btnStopLiveDuel')
    data = await (await pending.value).json()
    assert data['stopped'] and data['replay']
    return data['replay']


async def prove(url, screenshot_dir=None):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True,
            executable_path=os.getenv('BVN_BROWSER') or shutil.which('chromium'),
            args=['--mute-audio'])
        page = await browser.new_page(viewport={'width':1152, 'height':800})
        errors = []
        records = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('request', lambda req: records.append((time.monotonic(), req.url.rsplit('/',1)[-1], req.post_data_json))
                if '/api/play/' in req.url else None)
        # Do not replace input, timers, network or engine state. Observe the actual countdown text.
        await page.add_init_script("""document.addEventListener('DOMContentLoaded', () => {
            const el = document.getElementById('liveOpeningTitle');
            window.qaVisibleCount = [];
            if (el) new MutationObserver(() => {
                if (el.parentElement && !document.hidden) window.qaVisibleCount.push(el.textContent);
            }).observe(el, {childList:true, characterData:true, subtree:true});
        });""")
        held = asyncio.Event()
        async def slow_asset(route):
            await held.wait()
            await route.continue_()
        await page.route('**/assets/maps/manifest.json', slow_asset)
        try:
            await page.goto(url, wait_until='domcontentloaded')
            initial = await start(page, 'ichigo', 'builtin:HELL', ready=False)
            expected = [2.0*json.loads((ROOT/'data'/'fighters'/'ichigo.json').read_text())['max_hp']]*2
            # Press an actual attack during blocked asset load and countdown. Neither may leak in.
            await page.keyboard.press('KeyJ')
            await page.wait_for_timeout(500)
            assert not await page.locator('#btnLiveReady').is_visible()
            assert not any(k=='step' for _,k,_ in records)
            assert await page.evaluate('replay.frames.at(-1).frame') == 0
            assert [f['hp'] for f in initial['replay']['frames'][0]['fighters']] == expected
            held.set()
            await page.locator('#btnLiveReady').wait_for(state='visible')
            # No optional assets in temp project; fallback should be explicit, not an automatic fight.
            assert '简化' in await page.locator('#liveDuelHint').inner_text()
            await page.wait_for_timeout(900)
            assert not any(k=='step' for _,k,_ in records)
            if screenshot_dir:
                await page.locator('#liveOpening').screenshot(path=str(screenshot_dir/'opening-ready.png'))
            async with page.expect_response(lambda r:r.url.endswith('/api/play/ready')):
                await page.keyboard.press('Enter')
            await page.keyboard.press('KeyJ')
            await page.wait_for_timeout(500)
            assert not any(k=='step' for _,k,_ in records)
            if screenshot_dir:
                await page.locator('#liveOpening').screenshot(path=str(screenshot_dir/'opening-countdown.png'))
            await wait(page, 'replay.frames.at(-1).frame >= 2')
            ready_ts=next(t for t,k,_ in records if k=='ready')
            first_step=next(t for t,k,_ in records if k=='step')
            minimum=first_step-ready_ts
            assert minimum >= 2.98, minimum
            assert ['3','2','1'] == [x for x in await page.evaluate('window.qaVisibleCount') if x in ('3','2','1')][:3]
            replay=await stop(page)
            assert [x[0] for x in replay['actions'][:2]] == [0,0]
            assert replay['round_time_frames']==0 and replay['obs_delay_frames']==15
            print(json.dumps(dict(case='cold-Hell',waiting_frame=0,hp=expected,countdown_ms=round(minimum*1000),
                                  drawn=['3','2','1'],first_inputs=replay['actions'][:2]),ensure_ascii=False),flush=True)
            await page.unroute('**/assets/maps/manifest.json')
            for fighter in ROSTER:
                await start(page, fighter, 'submissions/qa-idle')
                # Use a normal match map and real walk input, not fixture reach or forced hit flags.
                await page.keyboard.down('KeyD')
                await wait(page,'replay.frames.at(-1).fighters[1].x - replay.frames.at(-1).fighters[0].x < 48',24000)
                await page.keyboard.up('KeyD')
                await page.keyboard.press('KeyJ')
                await wait(page,"replay.frames.at(-1).fighters[0].move_has_hit_or_blocked",8000)
                # Contact remains a valid use of a directional move, not a prerequisite.
                await page.keyboard.press('KeyS+KeyL')
                await wait(page,"replay.frames.some(f => f.events.includes('p1_ghost_step'))",6000)
                wall=await stop(page)
                by_frame = [(fr, pair[0]) for fr,pair in zip(wall['frames'][1:],wall['actions'])]
                ghost=next((fr,a) for fr,a in by_frame if 'p1_ghost_step' in fr['events'])
                prev=wall['frames'][ghost[0]['frame']-1]['fighters'][0]
                after=ghost[0]['fighters'][0]
                assert wall['p1']['fighter_id'] == fighter and wall['stats']['p1_ghost_steps']==1
                assert ghost[1]==19 and prev['can_ghost_step'] and after['state']==13
                assert abs((prev['qi']-after['qi'])-60) < 1, (prev['qi'],after['qi'])
                assert any(a==7 and fr['fighters'][0]['current_move_name'] for fr,a in by_frame)
                print(json.dumps(dict(case=fighter, input='D -> J -> S+L', attack=next(fr['fighters'][0]['current_move_name']
                    for fr,a in by_frame if a==7 and fr['fighters'][0]['current_move_name']),
                    ghost_frame=ghost[0]['frame'],action=ghost[1],event='p1_ghost_step',state=after['state'],
                    qi=[prev['qi'],after['qi']],event_count=wall['stats']['p1_ghost_steps']),ensure_ascii=False),flush=True)
            assert not errors, errors
        finally:
            held.set()
            await browser.close()


def main():
    screenshots = Path(os.environ['BVN_SCREENSHOTS']) if os.getenv('BVN_SCREENSHOTS') else None
    if screenshots: screenshots.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='bvn-keys-e2e-') as tmp:
        temp=Path(tmp)
        shutil.copytree(ROOT/'data',temp/'data')
        (temp/'viewer').mkdir()
        for name in ('dashboard.html','index.html'):
            shutil.copyfile(ROOT/'viewer'/name,temp/'viewer'/name)
        # Make the existing engine's inert test bot a normal selectable submission; no frame injection.
        bot=temp/'submissions'/'qa-idle'; bot.mkdir(parents=True)
        (bot/'bot.py').write_text('from bvn_arena.baselines import L0DummyBot\ndef create_bot(): return L0DummyBot()\n',encoding='utf-8')
        # Same server/module and project-root flags as the native desktop launcher. Forward no auth.
        with (temp/'http.log').open('w+',encoding='utf-8') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m','bvn_arena.dashboard_server','--host','127.0.0.1',
                 '--port','0','--project-root',str(temp)],stdout=log,stderr=subprocess.STDOUT)
            try:
                addr=None
                for _ in range(240):
                    text=(temp/'http.log').read_text(encoding='utf-8',errors='replace')
                    m=re.search(r'Listening at (http://127\.0\.0\.1:\d+/)',text)
                    if m:
                        addr=m.group(1); break
                    if proc.poll() is not None: raise RuntimeError(text)
                    time.sleep(.125)
                assert addr,'Dashboard did not start'
                asyncio.run(prove(addr,screenshots))
            finally:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill();proc.wait(timeout=5)

if __name__=='__main__':
    main()
