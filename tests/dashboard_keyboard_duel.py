"""Real physical-key regression on the live dashboard, HTTP service and native engine.
Run like dashboard_browser_smoke.py. No private game media. The gate delays delivery
of real HTTP responses so a CI machine can press keys at a known simulation frame;
it never fabricates player inputs, engine states, responses, or combat results.
"""
import os
import shutil
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright
from bvn_arena import default_data_dir
from bvn_arena.dashboard_server import ArenaHubService, make_handler


class Duel:
    def __init__(self, page, url):
        self.page, self.url = page, url
        self.pending = None
        self.frames = []
        self.sent = []
        self.errors = []
        page.on('pageerror', lambda e: self.errors.append(str(e)))
        page.route('**/api/play/step', self._gate)
        page.add_init_script("""window.__trustedDuelKeys = [];
            addEventListener('keydown', e => {if(e.isTrusted) window.__trustedDuelKeys.push(e.code);});""")
        page.goto(url)
    def _gate(self, route):
        self.sent.append(route.request.post_data_json)
        resp = route.fetch()
        data = resp.json()
        assert resp.ok, data
        self.frames.extend(data['frames'])
        self.pending = (route, resp)
    def wait(self):
        until = time.monotonic() + 8
        while self.pending is None:
            assert time.monotonic() < until, f'no live frames; errors={self.errors}'
            self.page.wait_for_timeout(10)
        return self.frames[-1]
    def step(self):
        route, resp = self.pending
        self.pending = None
        route.fulfill(response=resp)
        resp.dispose()
        return self.wait()
    def until(self, cond, pairs=180):
        for _ in range(pairs):
            if cond(self.frames[-1]): return self.frames[-1]
            self.step()
        f, o = self.frames[-1]['fighters']
        raise AssertionError(f'condition not reached; frame={self.frames[-1]["frame"]} '
            f'P1={f["state"]}/{f["current_move_name"]}:{f["state_frame"]} '
            f'positions=({f["x"]},{f["y"]})/({o["x"]},{o["y"]}) '
            f'last keys={self.page.evaluate("window.__trustedDuelKeys")[-8:]}')
    def start(self, fighter='ichigo', opponent='dummy'):
        p = self.page
        p.locator('[data-tab=play]').click()
        p.locator('#liveP1Fighter').select_option(fighter)
        p.locator('#liveP2Bot').select_option('submissions/'+opponent)
        p.locator('#liveStartQi').select_option('100')
        p.locator('#liveMapSelect').select_option('seireitei')
        self.frames, self.sent = [], []
        p.locator('#btnStartLiveDuel').click()
        ready = p.locator('#btnLiveReady')
        if ready.count(): ready.click(timeout=15000)
        self.wait()
    def close(self):
        # Stop through the same control used to obtain a user's final replay.
        p = self.page
        with p.expect_response(lambda r: r.url.endswith('/api/play/stop')) as stop:
            p.locator('#btnStopLiveDuel').click()
        replay = stop.value.json()['replay']
        assert replay['frames'][-1]['frame'] == self.frames[-1]['frame']
        assert replay['frames'][-1]['fighters'] == self.frames[-1]['fighters']
        route,resp=self.pending
        self.pending=None
        route.fulfill(response=resp)
        resp.dispose()
        assert not self.errors, self.errors
        return replay
    def near(self):
        self.page.keyboard.down('KeyD')
        self.until(lambda fr: abs(fr['fighters'][1]['x']-fr['fighters'][0]['x'])<=58)
        self.page.keyboard.up('KeyD')
        self.step()
    def tap(self, *keys):
        for k in keys: self.page.keyboard.down(k)
        for k in reversed(keys): self.page.keyboard.up(k)
        self.step()
    def p1(self): return self.frames[-1]['fighters'][0]
    def trace(self):
        return [(fr['frame'],ev) for fr in self.frames for ev in fr['events']]


def ghost(g, variant):
    keys = {'horizontal':('KeyS','KeyL'),'blocked':('KeyS','KeyL'),'rise':('KeyW','KeyL'),
            'ground':('KeyS','KeyL'),'dive':('ArrowDown','Numpad3'),
            'overlap':('KeyL','KeyW')}[variant]
    g.start(opponent='guard' if variant=='blocked' else 'dummy')
    g.near()
    if variant == 'dive':
        g.tap('KeyK')
    g.tap('KeyJ')
    if variant == 'blocked': g.until(lambda f:f['fighters'][0]['move_has_hit_or_blocked'],20)
    before=g.p1()
    if variant=='dive': assert not before['on_ground']
    g.tap(*keys)
    trace=g.trace(); evs=[e for n,e in trace]
    wanted={'rise':'p1_ghost_rise','ground':'p1_ghost_ground_lunge','dive':'p1_ghost_dive','overlap':'p1_ghost_rise',
            'blocked':'p2_ghost_guard_release'}.get(variant,'p1_ghost_step')
    assert 'p1_ghost_step' in evs and wanted in evs, (variant,before['can_ghost_step'],g.sent[-1],trace)
    if variant in ('horizontal','blocked'):
        assert 'p1_ghost_ground_lunge' in evs and 'p1_ghost_rise' not in evs and 'p1_ghost_dive' not in evs
    after=g.p1()
    # A single HTTP response can contain two simulation frames. Check the debit
    # on the event frame itself, including fractional qi earned from a block.
    i = next(i for i, fr in enumerate(g.frames) if 'p1_ghost_step' in fr['events'])
    before, after = [fr['fighters'][0] for fr in g.frames[i-1:i+1]]
    assert abs(before['qi']-after['qi']-60) < 1e-4, (before['qi'],after['qi'])
    assert abs(after['stamina']-max(0,before['stamina']-80)) < 1e-4, (before['stamina'],after['stamina'])
    replay=g.close()
    assert replay['stats']['p1_ghost_steps']==1
    print('PASS',variant,'request',g.sent[-1]['action'],g.sent[-1]['second_action'],
          'events',[(n,e) for n,e in trace if 'ghost' in e],
          'qi',before['qi'],'->',after['qi'],flush=True)


def sasuke_repress(g):
    g.start('sasuke')
    g.page.keyboard.down('KeyS'); g.step()
    g.page.keyboard.down('KeyU'); g.step()
    g.until(lambda f:f['fighters'][0]['current_move_name']=='skill_special_down'
                     and f['fighters'][0]['state_frame']>=5,12)
    assert g.p1()['qi']==100 and not any('counter_chidori'==f['fighters'][0]['current_move_name'] for f in g.frames)
    g.page.keyboard.up('KeyU'); g.step()
    g.tap('KeyU')
    assert g.p1()['current_move_name']=='counter_chidori' and g.p1()['qi']==0, (g.p1(),g.sent[-1])
    g.page.keyboard.up('KeyS')
    g.close()
    print('PASS Sasuke held down+U does not spend qi; release/repress -> counter_chidori (100 -> 0)',flush=True)



def sword_chain(g, retap):
    # Pin by walking; do not edit spawn positions or the opponent's state.
    g.start('sasuke', 'guard')
    g.page.keyboard.down('KeyD')
    g.until(lambda f:f['fighters'][1]['x'] > 1164, 220)
    g.page.keyboard.up('KeyD'); g.step()
    g.page.keyboard.down('KeyJ'); g.step()
    if retap:
        g.until(lambda f:f['fighters'][0]['current_move_name']=='attack_2',20)
        g.page.keyboard.up('KeyJ'); g.step()
        g.until(lambda f:f['fighters'][0]['state_frame']>=10,12)
        g.tap('KeyJ')
        assert g.p1()['current_move_name']=='ranged', (g.p1(), g.sent[-2:])
    else:
        g.until(lambda f:f['fighters'][0]['current_move_name']=='z_attack_4',35)
        names=[fr['fighters'][0]['current_move_name'] for fr in g.frames]
        assert all(n in names for n in ('attack_1','attack_2','attack_3','z_attack_4'))
        assert 'ranged' not in names
        g.page.keyboard.up('KeyJ')
    replay=g.close()
    sequence=list(dict.fromkeys(x['fighters'][0]['current_move_name'] for x in replay['frames'] if x['fighters'][0]['current_move_name']))
    print('PASS Sasuke '+('late J re-tap' if retap else 'single held J')+':',sequence,flush=True)


def aim_landing(g):
    # Press J deliberately just before hitting the floor. A physical W used to
    # aim must not become a new jump when the shot is canceled by landing.
    g.start('uryuu')
    # Use a known platform-free spot for all ordinary randomized spawns.
    g.page.keyboard.down('KeyA')
    g.until(lambda f:f['fighters'][0]['x']<40)
    g.page.keyboard.up('KeyA'); g.step()
    # Releasing guard uses the first frame, so the real jump is the second
    # input of its packet and landing will be the first input of a later one.
    g.page.keyboard.down('KeyS'); g.step(); g.page.keyboard.up('KeyS')
    g.tap('KeyK')
    g.until(lambda f:f['fighters'][0]['vy'] < -8 and 10 < f['fighters'][0]['y'] < 105,30)
    g.tap('KeyJ')
    assert g.p1()['current_move_name']=='air_attack'
    g.page.keyboard.down('KeyW'); g.step()
    g.until(lambda f:f['fighters'][0]['on_ground'],14)
    g.step(); g.step()
    assert g.p1()['jumps_left']==2 and g.p1()['on_ground']
    g.page.keyboard.up('KeyW')
    replay=g.close()
    lands=[fr['frame'] for prev,fr in zip(replay['frames'],replay['frames'][1:])
           if prev['fighters'][0]['current_move_name']=='air_attack' and
              not prev['fighters'][0]['on_ground'] and fr['fighters'][0]['on_ground']]
    assert len(lands)==1 and all(fr['fighters'][0]['on_ground'] for fr in replay['frames'][lands[0]:])
    n = lands[0]
    assert n % 2 == 1, ('fixture must land on the first frame of a request', n)
    assert [a[0] for a in replay['actions'][n-1:n+1]] == [3,0]
    packet = g.sent[(n-1)//2]
    assert (packet['action'],packet['second_action']) == (3,3)  # refused after landing
    print('PASS Uryuu W steering spanning landing did not create a new jump; landed at',lands[0],flush=True)


def main():
    source = default_data_dir().parent
    with tempfile.TemporaryDirectory(prefix='bvn-real-keys-') as tmp:
        root=Path(tmp)
        shutil.copytree(source/'data',root/'data'); (root/'viewer').mkdir()
        for file in ('dashboard.html','index.html'): shutil.copyfile(source/'viewer'/file,root/'viewer'/file)
        for bot,action in [('dummy',0),('guard',5)]:
            dest=root/'submissions'/bot;dest.mkdir(parents=True)
            (dest/'bot.py').write_text('from bvn_arena import FighterBot\nclass Entry(FighterBot):\n'
                f'    def act(self, obs): return {action}\ndef create_bot(): return Entry()\n',encoding='utf-8')
        http=ThreadingHTTPServer(('127.0.0.1',0),make_handler(ArenaHubService(root)))
        threading.Thread(target=http.serve_forever,daemon=True).start()
        try:
            with sync_playwright() as pw:
                b=pw.chromium.launch(executable_path=os.getenv('BVN_BROWSER') or shutil.which('chromium'),headless=True,args=['--mute-audio'])
                p=b.new_page(viewport={'width':1480,'height':980})
                g=Duel(p,f'http://127.0.0.1:{http.server_port}')
                for case in (sys.argv[1:] or ['horizontal','blocked','rise','ground','dive','overlap','sasuke','hold','retap','landing']):
                    if case=='sasuke': sasuke_repress(g)
                    elif case in ('hold','retap'): sword_chain(g,case=='retap')
                    elif case=='landing': aim_landing(g)
                    else: ghost(g,case)
                print('Trusted physical keys:',sorted(set(p.evaluate('window.__trustedDuelKeys'))))
                b.close()
        finally:
            http.shutdown(); http.server_close()

if __name__=='__main__': main()
