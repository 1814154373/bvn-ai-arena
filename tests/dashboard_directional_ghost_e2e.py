"""Real browser -> production live HTTP -> native core; no original media, no simulated hits.
P2 is a stationary practice dummy. Earliest keys start at separated map spawn.
No input is conditioned on can_ghost_step. Run: python tests/dashboard_directional_ghost_e2e.py
"""
import argparse, json, os, shutil, tempfile, threading, time
from http.server import ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright
from bvn_arena import default_data_dir
from bvn_arena.dashboard_server import ArenaHubService, make_handler

def case(page,url,case,fid,opponent):
    page.goto(url,wait_until='domcontentloaded')
    page.locator('[data-tab=play]').click();page.locator('#liveP1Fighter').select_option(fid)
    dummy=page.locator('#liveP2Bot option[value="builtin:L0"]')
    dummy.wait_for(state='attached')
    assert dummy.text_content()=='练习木桩（不移动、不攻击）'
    assert page.locator('#liveP2Bot').input_value()=='builtin:HELL'
    assert page.locator('#exP1Bot option[value="builtin:L0"], #exP2Bot option[value="builtin:L0"], #newTournBotChecks input[value="builtin:L0"]').count()==0
    assert page.evaluate("appBots.builtins.every(b=>b.spec!=='builtin:L0')")
    page.locator('#liveP2Bot').select_option(opponent);page.locator('#liveP2Fighter').select_option('naruto');page.locator('#liveMapSelect').select_option('standard_arena')
    page.locator('#btnStartLiveDuel').click()
    page.locator('#btnLiveReady').wait_for(state='visible',timeout=15000)
    if case=='practice-idle':
        page.wait_for_timeout(200)
        assert page.evaluate("replay.frames.at(-1).frame")==0
    ready_at=time.monotonic()
    page.locator('#btnLiveReady').click();page.wait_for_function("liveSession?.phase==='playing'")
    if case=='practice-idle':
        assert time.monotonic()-ready_at>=2.8
        page.wait_for_function("replay.frames.at(-1).frame>=180",timeout=20000,polling=40)
        idle=page.evaluate("replay.frames.map(f=>f.fighters[1])")
        assert len(idle)>=181 and all(f['last_action']==0 and f['x']==idle[0]['x'] and f['hp']==idle[0]['hp'] for f in idle)

    if case in ('l-on-hit','practice-idle'):
        page.keyboard.down('KeyD')
        page.wait_for_function('Math.abs(replay.frames.at(-1).fighters[0].x-replay.frames.at(-1).fighters[1].x)<57',polling=8)
        page.keyboard.up('KeyD');page.wait_for_timeout(80)
        page.keyboard.press('KeyJ')
        # post-contact L checks the explicit non-rule: plain L must not become an
        # unnamed horizontal ghost; this is NOT required for direction tests.
        page.wait_for_function("replay.frames.some(f=>f.events.includes('p2_hit'))",polling=8)
        if case=='practice-idle':
            page.wait_for_function("replay.frames.at(-1).fighters[0].state===0",timeout=8000,polling=8)
    if case in ('dive','air-rise','held-dive'):
        page.keyboard.press('KeyK')
        page.wait_for_function("replay.frames.at(-1).fighters[0].y > 50",polling=7)
    if case=='air-rise':
        page.wait_for_function("replay.frames.at(-1).fighters[0].vy < -1 && replay.frames.at(-1).fighters[0].y > 25",polling=6)
    if case=='held-down':
        page.keyboard.down('KeyS')
        page.wait_for_function("replay.frames.at(-1).fighters[0].state === 4",polling=7)
    if case=='whiff-rise':
        page.keyboard.press('KeyJ')
        page.wait_for_function("replay.frames.at(-1).fighters[0].state === 5",polling=7)
    if case in ('rise','whiff-rise','air-rise','practice-idle'):page.keyboard.press('KeyW+KeyL')
    elif case in ('lunge','dive'):page.keyboard.press('KeyS+KeyL')
    elif case=='held-dive':
        page.keyboard.down('KeyS');page.keyboard.down('KeyL')
        for _ in range(5):
            page.wait_for_timeout(150);page.keyboard.down('KeyL') # trusted repeated keydown
        page.wait_for_timeout(250)
        packets_before_release=page.evaluate('window.__ghostSeen.filter(([a,b])=>a===19||b===19).length')
        page.keyboard.up('KeyL');page.keyboard.press('KeyL');page.keyboard.up('KeyS')

    elif case=='held-down':
        page.keyboard.press('KeyL');page.keyboard.up('KeyS')
    elif case in ('l-on-hit','l-dash'):page.keyboard.press('KeyL')
    else:raise ValueError(case)
    page.wait_for_timeout(500)
    with page.expect_response(lambda r:r.url.endswith('/api/play/stop')) as rv:page.locator('#btnStopLiveDuel').click()
    r=rv.value.json()['replay']
    ev=[(i,e) for i,fr in enumerate(r['frames']) for e in fr['events']]
    gs=[i for i,e in ev if e=='p1_ghost_step']
    trace=[(i,fr['fighters'][0]['last_action'],fr['fighters'][0]['state'],fr['fighters'][0]['on_ground'],fr['fighters'][0]['y'],fr['fighters'][0]['qi'],fr['fighters'][0]['stamina'],fr['events']) for i,fr in enumerate(r['frames'])]
    row=dict(case=case,fid=fid,seed=r['seed'],rules=r['ruleset_id'],events=ev,ghost=gs,
             used=r['stats']['p1_ghost_steps'],hit=r['stats']['p1_hits_landed'],packets=page.evaluate('window.__ghostSeen'),trace=trace)
    ok=True
    if opponent=='builtin:L0':
        assert all(a[1]==0 for a in r['actions'])
    if case=='practice-idle':
        row['idle_frames']=len(idle)-1
        row['dummy_hp']=[r['frames'][0]['fighters'][1]['hp'],r['frames'][-1]['fighters'][1]['hp']]
        row['dummy_x']=[r['frames'][0]['fighters'][1]['x'],r['frames'][-1]['fighters'][1]['x']]
        ok=(len(gs)==1 and (gs[0],'p1_ghost_rise') in ev and row['hit']>0 and
            row['dummy_hp'][1]<row['dummy_hp'][0] and row['dummy_x'][1]!=row['dummy_x'][0])
    elif case in ('l-on-hit','l-dash'):
        rows=[[a,b] for a,b in row['packets'] if a==6 or b==6]
        ok=not gs and bool(rows) and (row['hit']>0 if case=='l-on-hit' else any(x[2]==3 for x in trace))
    else:
        want={'rise':'p1_ghost_rise','air-rise':'p1_ghost_rise','whiff-rise':'p1_ghost_rise','lunge':'p1_ghost_ground_lunge','held-down':'p1_ghost_ground_lunge','dive':'p1_ghost_dive','held-dive':'p1_ghost_dive'}[case]
        ok=(len(gs)==1 and row['used']==1 and row['hit']==0 and (gs[0],want) in ev)
        if ok:
            prev,now=trace[gs[0]-1],trace[gs[0]]
            ok=prev[5]-now[5]==60 and now[6]==max(0,prev[6]-80) and (case in ('dive','air-rise','held-dive') or prev[3])
            if case in ('lunge','held-down'):ok = ok and now[3] and now[4]==0
            if case in ('rise','whiff-rise'):
                ok = ok and not now[3] and prev[4] == 0
                if fid == 'ichigo':
                    heights = [r[4] for r in trace[gs[0]:gs[0]+4]]
                    ok = ok and len(heights) == 4 and all(
                        abs(y - expected) < 0.01
                        for y, expected in zip(heights, (0, 6, 11.95, 17.85)))
                else:
                    ok = ok and now[4] > 0
            if case=='air-rise':ok = ok and not prev[3] and now[4]>prev[4] and r['frames'][gs[0]-1]['fighters'][0]['jumps_left']==r['frames'][gs[0]]['fighters'][0]['jumps_left']
            if case in ('dive','held-dive'):ok = ok and not prev[3] and now[4]<prev[4]
    if case=='held-dive':
        row['down_before_release']=packets_before_release
        row['down_after_release']=sum(1 for aa,bb in row['packets'] if aa==19 or bb==19)
        # The second deliberate request reaches the engine with only 40 qi left,
        # so one event is right; held/repeated keydown must not send another request.
        ok=ok and packets_before_release==1 and row['down_after_release']==2
    row['opponent']=opponent
    return row,ok

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=default_data_dir().parent);ap.add_argument('--out',type=Path);ap.add_argument('--observe',action='store_true');ap.add_argument('--fighter',default='ichigo');ap.add_argument('--bot',default='builtin:L0');ap.add_argument('cases',nargs='*')
    a=ap.parse_args(); root=a.root.resolve(); results=[]; bad=[]
    with tempfile.TemporaryDirectory(prefix='bvn-human-rules-') as td:
        temp=Path(td);shutil.copytree(root/'data',temp/'data');(temp/'viewer').mkdir()
        for name in ('dashboard.html','index.html'):shutil.copyfile(root/'viewer'/name,temp/'viewer'/name)
        bot=temp/'submissions/qa-stand';bot.mkdir(parents=True)
        (bot/'bot.py').write_text('from bvn_arena import FighterBot\nclass Dummy(FighterBot):\n def act(self,obs): return 0\ndef create_bot(): return Dummy()\n')
        h=ThreadingHTTPServer(('127.0.0.1',0),make_handler(ArenaHubService(temp)));threading.Thread(target=h.serve_forever,daemon=True).start()
        with sync_playwright() as pw:
            b=pw.chromium.launch(executable_path=os.getenv('BVN_BROWSER') or shutil.which('chromium'),headless=True,args=['--mute-audio']);p=b.new_page(viewport={'width':1260,'height':880});p.add_init_script("""window.__ghostSeen=[];const original=fetch; window.fetch=(u,i)=>{if(String(u).endsWith('/api/play/step')){const b=JSON.parse(i.body);window.__ghostSeen.push([b.action,b.second_action])}return original(u,i)};""")
            default_cases=['l-dash','rise','lunge','held-down','dive','air-rise','held-dive','whiff-rise','l-on-hit']
            if a.bot=='builtin:L0':default_cases.append('practice-idle')
            for c in a.cases or default_cases:
                row,ok=case(p,'http://127.0.0.1:%d'%h.server_port,c,a.fighter,a.bot);results.append(row)
                if not ok:bad.append(c)
                if a.out:a.out.write_text(json.dumps(results,ensure_ascii=False,indent=1))
                print('PASS' if ok else 'FAIL',c,'P1 ghost',row['used'],'P1 hits',row['hit'],'events',row['events'][-5:], flush=True)
            b.close()
        h.shutdown();h.server_close()
    if bad and not a.observe:raise RuntimeError('Failed -- '+', '.join(bad))

if __name__=='__main__':main()
