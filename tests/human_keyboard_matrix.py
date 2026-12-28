"""True Chromium keyboard -> unmodified production bindings -> HTTP service -> native state.
Setup-only test fixtures: deterministic spawn, stationary/programmable opponent; only
extreme and threshold meter cases change starting resources, never a fighter move or P1 actions.
The native state, resources, hits and projectile trajectories are read-only evidence.

Run from an environment with this checkout installed (including its Rust extension)
and Playwright Chromium available:
    python tests/human_keyboard_matrix.py --out /tmp/human-input.json

Select a subset using a case substring, or an exact match with "=":
    python tests/human_keyboard_matrix.py --filter ghost,=sasuke:combo --out /tmp/chords.json

The match-ready flow uses the real timer. After that, the harness delivers the normal
scheduled JS battle callback one two-frame batch at a time, so timing-sensitive chords
can be reproduced. It never calls the Python step or HTTP action API on behalf of P1.
The test opponent is intentionally controlled. Real difficulty play and physical
Windows/WebView2 hardware testing are separate from this matrix."""

import argparse
import json
import os
import shutil
import tempfile
import threading
import traceback
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from bvn_arena import BvnDualEnv
from bvn_arena import dashboard_server as ds


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, default=Path(__file__).resolve().parents[1], help='Game checkout supplying both viewer and data.')
    parser.add_argument('--html', type=Path, help='Optional alternative dashboard for a before/after run.')
    parser.add_argument('--out', type=Path, required=True, help='Destination JSON; progresses after each case.')
    parser.add_argument('--filter', default='', help='Comma-separated case snippets; =name is exact.')
    return parser.parse_args()


config = {}
rows = []


class Dummy:
    """Reproducible P2: a constant action, or a schedule indexed by simulation frame."""
    name = 'Reproducible test opponent'

    def __init__(self, script):
        self.script = script
        self.n = 0

    def act(self, *args):
        self.n += 1
        if isinstance(self.script, int):
            return self.script
        return self.script.get(self.n, self.script.get('default', 0))


class Fixture(ds.ArenaHubService):
    """Production service; only initial spawn/resource conditions and the opponent script vary."""

    def start_play_session(self, req):
        p = self.data_dir / 'maps/seireitei.json'
        d = dict(self.orig)
        d.update(spawn_p1_x=config.get('x', 555), spawn_p2_x=config.get('opp', 607))
        if 'platforms' in config:
            d['platforms'] = config['platforms']
        p.write_text(json.dumps(d), encoding='utf-8')
        self.rules['spawn_jitter_x'] = 0
        self.rules['max_stamina'] = config.get('max_sp', 100)
        out = super().start_play_session(req)
        s = self._play_sessions[out['session_id']]
        s.update(bot=Dummy(config.get('bot', 0)), accepts_mask=False)
        return out


def create_env(*args, **kwargs):
    """Change initial qi only for explicit fixtures, before the production engine is constructed."""
    if 'qi' in config and config['qi'] != 100:
        p = Path(kwargs['data_dir']) / 'rules/sports_v1.json'
        d = json.loads(p.read_text())
        d['initial_qi'] = config['qi']
        p.write_text(json.dumps(d), encoding='utf-8')
    return BvnDualEnv(*args, **kwargs)


def save():
    ARGS.out.write_text(json.dumps({'method': 'real Chromium keyboard down/up; actual dashboard HTTP and native state; opponent and initial spacing deterministic; special initial meters only as labeled', 'rows': rows}, ensure_ascii=False, indent=1), encoding='utf-8')


def run(key, fn):
    if ARGS.filter and (not any((key == q[1:] if q.startswith('=') else q in key for q in ARGS.filter.split(',')))):
        return
    good = False
    try:
        evidence = fn()
        rows.append(dict(case=key, result='pass', **evidence))
        good = True
    except Exception as e:
        rows.append(dict(case=key, result='fail', error=str(e), exc=traceback.format_exc().splitlines()[-4:], frame=compact(last()) if 'page' in globals() and page.evaluate('typeof replay!=="undefined"&&!!replay') else None))
    print('PASS' if good else 'FAIL', key, '' if good else str(rows[-1])[:850], flush=True)
    save()


def compact(f):
    p, o = f['fighters']
    return {'n': f['frame'], 'move': p['current_move_name'], 'state': p['state'], 'sf': p['state_frame'], 'k': p['last_action'], 'x': round(p['x'], 2), 'y': round(p['y'], 2), 'hp': p['hp'], 'qi': p['qi'], 'sp': round(p['stamina'], 2), 'targethp': o['hp'], 'targetx': round(o['x'], 2), 'events': f['events']}


def start(fid, **kw):
    """Open Play vs AI via real controls. If present, click Ready and wait for its real countdown."""
    if page.evaluate('typeof liveSession!=="undefined"&&!!liveSession'):
        page.locator('#btnStopLiveDuel').click()
        page.wait_for_function('liveSession===null')
    config.clear()
    config.update(kw)
    for key in list(pressed):
        up(key)
    page.locator('[data-tab=play]').click()
    page.locator('#liveP1Fighter').select_option(fid)
    page.locator('#liveP2Fighter').select_option(kw.get('fid2', 'ichigo'))
    page.locator('#liveMapSelect').select_option('seireitei')
    page.locator('#liveStartQi').select_option('100')
    page.evaluate('window.__simStep=null')
    with page.expect_response(lambda r: r.url.endswith('/api/play/start') and r.status == 200):
        page.locator('#btnStartLiveDuel').click()
    page.wait_for_function('liveSession && replay && document.querySelector("#tab-theater").classList.contains("active")')
    if not page.evaluate('!!window.__simStep'):
        ready = page.locator('#btnReadyLiveDuel:visible,#btnLiveReady:visible,#btnReadyLive:visible,[data-live-ready]:visible')
        if page.locator('#btnLiveReady').count():
            page.locator('#btnLiveReady').wait_for(state='visible', timeout=10000)
            page.locator('#btnLiveReady').click()
        elif ready.count():
            ready.first.click()
    page.wait_for_function('!!window.__simStep', timeout=12000)
    assert last()['frame'] == 0, ('unsafe start', last()['frame'])


def down(key):
    page.keyboard.down(key)
    pressed.add(key)


def up(key):
    page.keyboard.up(key)
    pressed.discard(key)


def tap(key):
    down(key)
    up(key)


def chord(first, second):
    down(first)
    tap(second)
    up(first)


def step(n=1):
    """Advance scheduled, real HTTP battle callbacks and read resulting native frames."""
    return page.evaluate("async n=>{let f=[];for(let i=0;i<n;i++){const step=window.__simStep;\n      if(!step)throw new Error('No live step is scheduled');window.__simStep=null;const old=replay.frames.length;\n      await step();if(replay.frames.length<=old)throw Error('step advanced no frames');\n      f.push(...replay.frames.slice(old))}return f}", n)


def last():
    return page.evaluate('replay.frames.at(-1)')


def check(v, msg):
    if not v:
        raise AssertionError(msg)


def until(pred, cap=32):
    f = last()
    if pred(f):
        return f
    for _ in range(cap):
        f = step()[-1]
        if pred(f):
            return f
    raise AssertionError(('condition never true', compact(f)))


def frames():
    return page.evaluate('replay.frames')


def rec(f):
    return {'evidence': compact(f)}


def p(f):
    return f['fighters'][0]


def t(f):
    return f['fighters'][1]


def cast(fid, keys, name):
    """Assert the actual native move name, then collect contact, damage and resource evidence."""
    sup = name == 'bisha_super'
    fixture = {'qi': 300} if sup else {}
    dist = 46 if name in ('throw','throw_skill') else 52
    start(fid, x=555, opp=555 + dist, **fixture)
    if name.startswith('air_'):
        tap('KeyK')
        step()
    fr0 = last()
    if len(keys) == 2:
        chord(*keys)
    else:
        tap(keys[0])
    fs = step(1)
    f = next((f for f in fs if p(f)['current_move_name'] == name), None)
    check(f, ('did not launch ' + name, [compact(fr) for fr in fs]))
    # Each HTTP request advances two frames. Include the delayed throw payoff
    # and all six hits of the long second throw instead of grading startup alone.
    fmoves = step(55 if name == 'throw_skill' else 26 if name == 'throw' else 18)
    batch = fs + fmoves
    seen = any((p(fr)['move_has_hit_or_blocked'] for fr in batch))
    damage = max((t(fr0)['hp'] - t(fr)['hp'] for fr in batch))
    shots = sum((any((pr['owner'] == 0 for pr in fr['projectiles'])) for fr in batch))
    spend = p(fr0)['qi'] - min((p(fr)['qi'] for fr in batch))
    if name in ('air_bisha', 'bisha', 'bisha_up'):
        check(spend >= 99, ('no meter charge', spend))
    if sup:
        check(spend >= 299, ('no meter charge', spend, seen))
    if name in ('throw','throw_skill'):
        expected = 50 if name == 'throw' else {'ichigo': 150, 'sasuke': 150, 'naruto': 120, 'uryuu': 170}[fid]
        check(damage == expected, ('throw damage', damage, expected, compact(last())))
    return {**rec(f), 'keys': keys, 'fixtureQi': fixture.get('qi', 100), 'seenHit': seen, 'damage': round(damage, 2), 'projectileFrames': shots, 'attackerQIspentGrossLowerBound': round(spend, 2)}


def neutral(fid):
    start(fid)
    initial = last()
    down('KeyA')
    a = step(2)[-1]
    up('KeyA')
    down('KeyD')
    d = step(4)[-1]
    up('KeyD')
    step()
    check(p(a)['x'] < p(initial)['x'] < p(d)['x'], [compact(i) for i in (initial, a, d)])
    down('KeyS')
    s = step(2)[-1]
    check(p(s)['state'] == 4, compact(s))
    up('KeyS')
    step()
    tap('KeyK')
    j = step()[-1]
    tap('KeyK')
    jj = step()[-1]
    check(not p(j)['on_ground'] and p(j)['jumps_left'] == 1 and (p(jj)['jumps_left'] == 0), [compact(j), compact(jj)])
    tap('KeyL')
    dash = step()[-1]
    check(p(dash)['state'] == 3 and p(dash)['stamina'] == 80, compact(dash))
    return {'left': compact(a), 'right': compact(d), 'guard': compact(s), 'jump': p(j)['jumps_left'], 'doubleJump': p(jj)['jumps_left'], 'airDash': compact(dash)}


def escape(fid):
    start(fid, bot={1: 7})
    f = until(lambda f: p(f)['can_escape'])
    tap('KeyP')
    fs = step()
    outcome = 'p1_reiatsu_burst' if fid in ('ichigo', 'uryuu') else 'p1_substitution'
    e = next((fr for fr in fs if outcome in fr['events']), None)
    check(e, (outcome, [compact(x) for x in fs]))
    check(p(e)['escape_cd'] == 0 and abs(p(f)['qi'] - p(e)['qi'] - 100) < .01, compact(e))
    if outcome.endswith('burst'):
        check(t(e)['hp'] <= t(f)['hp'] - 50 and p(e)['stamina'] <= 45.01, compact(e))
    else:
        check(abs(p(e)['x'] - p(f)['x']) > 100 and p(e)['stamina'] == 100, compact(e))
    return {**rec(e), 'before': compact(f), 'cooldown': p(e)['escape_cd']}


def ghost(fid, direction='lunge', bot=0, side='center', early=False):
    pos = {'rightwall': (1158, 1106), 'leftwall': (38, 90), 'center': (555, 607), 'fromright': (605, 553)}[side]
    opts = {'x': pos[0], 'opp': pos[1], 'bot': bot}
    if direction == 'dive':
        opts['bot'] = {1: 3}
    start(fid, **opts)
    # Right-side fixtures reverse spawn positions, not the initial P1 facing.
    # Turn with the real movement key under the same manual-facing rule as AI.
    if pos[0] > pos[1]:
        down('KeyA')
        step()
        up('KeyA')
        check(p(last())['facing'] < 0, compact(last()))
    step(1)
    if direction == 'dive':
        tap('KeyK')
        step()
    tap('KeyJ')
    step()
    if not early:
        until(lambda f: p(f)['move_has_hit_or_blocked'])
    before = last()
    if direction == 'rise':
        chord('KeyW', 'KeyL')
    elif direction in ('lunge', 'dive'):
        chord('KeyS', 'KeyL')
    else:
        raise ValueError(direction)
    fs = step(5)
    g = next((fr for fr in fs if 'p1_ghost_step' in fr['events']), None)
    check(g, (direction, side, 'no native ghost event', compact(before), [compact(x) for x in fs]))
    ff = frames()
    prev = ff[g['frame'] - 1]
    dx = p(g)['x'] - p(prev)['x']
    if direction == 'lunge':
        step(24)
        dx = p(frames()[g['frame']+22])['x'] - p(prev)['x']
    dy = p(g)['y'] - p(prev)['y']
    eq = p(prev)['qi'] - p(g)['qi']
    es = p(prev)['stamina'] - p(g)['stamina']
    check(round(eq, 2) == 60 and round(es, 2) == 80, ('live cost', eq, es))
    if direction == 'lunge':
        check(abs(dx) > 85 and abs(dy) < 10, ('horizontal', dx, dy))
        if side == 'rightwall':
            check(dx < 0, ('wrong wall', dx))
        if side == 'leftwall':
            check(dx > 0, ('wrong wall', dx))
        if side == 'fromright':
            check(dx < 0, ('wrong facing', dx))
    elif direction == 'rise':
        ys = [p(ff[g['frame']+k])['y'] - p(prev)['y'] for k in range(4)]
        check(all(abs(v-w)<0.01 for v,w in zip(ys, (0, 6, 11.95, 17.85))), ('rise', ys))
    else:
        check(abs(dy + 7.5) < 0.01 and p(ff[g['frame']+1])['y'] < p(prev)['y']-10,
              ('dive', dx, dy))
    return {**rec(g), 'before': compact(before), 'dx': round(dx, 2), 'dy': round(dy, 2), 'meterCost': eq, 'staminaCost': es, 'source': 'on block' if bot == 5 else 'on hit', 'wall': side}


def aimset(attack):
    """Compare launched projectiles, not sprite direction; aiming must not spend a jump."""
    results = {}
    for mode in ('KeyW', 'none', 'KeyS'):
        start('uryuu', x=380, opp=890)
        tap('KeyK')
        jump = step()[-1]
        tap(attack)
        step()
        if mode != 'none':
            down(mode)
        fs = step(13)
        if mode != 'none':
            up(mode)
        missile = next((pr for fr in fs for pr in fr['projectiles'] if pr['owner'] == 0), None)
        check(missile, ('no real arrow', mode, attack))
        shootframe = next((f for f in fs if any((pr['owner'] == 0 for pr in f['projectiles']))))
        check(p(shootframe)['jumps_left'] == p(jump)['jumps_left'], ('aim spent jump', mode, p(jump)['jumps_left'], p(shootframe)['jumps_left']))
        results[mode] = [round(missile['vx'], 3), round(missile['vy'], 3)]
    check(results['KeyW'][1] > results['none'][1] + 0.1 and results['none'][1] > results['KeyS'][1] + 0.1, ('up/neutral/down arrows', results))
    return {'velocities': results, 'keys': attack}


def combo(fid, fire=0, held=False):
    start(fid, x=1080, opp=1135)
    first = 'KeyJ'
    seq = []
    if held:
        down(first)
    else:
        tap(first)
    step()
    stages = 4 if fid == 'sasuke' else 3
    for i in range(1, stages + 1):
        name = 'z_attack_4' if i == 4 else 'attack_' + str(i)
        if held:
            until(lambda f: p(f)['current_move_name'] == name, cap=18)
            seq.append(name)
            continue
        check(p(last())['current_move_name'] == name, ('missing', name, compact(last())))
        seq.append(name)
        if i == stages and (not fire):
            break
        if i == fire:
            d = 10 if i == 2 else 13
            until(lambda f: p(f)['current_move_name'] == name and p(f)['state_frame'] >= d)
            tap(first)
            fs = step(3)
            check(any((p(x)['current_move_name'] == 'ranged' for x in fs)), ('no late J fireball', [compact(x) for x in fs]))
            return {'moves': seq + ['ranged'], 'castFrame': next((x['frame'] for x in fs if p(x)['current_move_name'] == 'ranged'))}
        spec = json.loads((CHECKOUT / 'data/fighters' / (fid + '.json')).read_text())['moves'][name]
        lo, hi = spec['cancel_window']
        until(lambda f: p(f)['current_move_name'] == name and p(f)['move_has_hit_or_blocked'] and (p(f)['state_frame'] >= lo - 1))
        tap(first)
        step()
    if held:
        up(first)
    return {'moves': seq, 'nativeFrame': last()['frame']}


def counter():
    start('sasuke', x=300, opp=780)
    chord('KeyS', 'KeyU')
    fs = step(3)
    check(p(fs[0])['current_move_name'] == 'skill_special_down', compact(fs[0]))
    chord('KeyS', 'KeyU')
    fs = step(3)
    r = next((x for x in fs if p(x)['current_move_name'] == 'counter_chidori'), None)
    check(r, ('no force counter', [compact(x) for x in fs]))
    check(p(r)['qi'] == 0, compact(r))
    return rec(r)


def guardtest():
    start('ichigo', bot={1: 7})
    down('KeyS')
    fs = step(8)
    up('KeyS')
    events = [(f['frame'], f['events']) for f in fs if f['events']]
    check(any((t(f)['move_has_hit_or_blocked'] and p(f)['state'] == 7 for f in fs)), events)
    check(p(fs[0])['hp'] - p(fs[-1])['hp'] == 2 and p(fs[-1])['stamina'] < 100, compact(fs[-1]))
    return {'events': events, **rec(fs[-1])}


def platform():
    start('ichigo', x=550, opp=820, platforms=[{'x_min': 390, 'x_max': 730, 'y': 75}])
    tap('KeyK')
    step()
    land = until(lambda f: p(f)['on_ground'] and p(f)['y'] >= 74.5, cap=35)
    chord('KeyS', 'KeyK')
    fs = step(3)
    check(any((p(f)['y'] < 72 and (not p(f)['on_ground']) for f in fs)), [compact(x) for x in fs])
    return {'land': compact(land), **rec(fs[-1])}


def meterlock():
    start('ichigo', qi=0)
    tap('KeyI')
    empty = step()[-1]
    check(p(empty)['current_move_name'] in ('', 'none') and p(empty)['qi'] == 0, compact(empty))
    tap('KeyJ')
    step(5)
    chord('KeyW','KeyL')
    fs = step(6)
    check(all(('p1_ghost_step' not in f['events'] for f in fs)), [compact(x) for x in fs])
    return {'noMeter': compact(empty), 'ghosts': 0, 'fixtureQi': 0}


def airborne_ghost_negative():
    start('ichigo', x=170, opp=780)
    tap('KeyJ')
    step(4)
    tap('KeyL')
    fs = step(8)
    check(all(('p1_ghost_step' not in f['events'] for f in fs)) and p(fs[-1])['qi'] == 100, compact(fs[-1]))
    return rec(fs[-1])


def numpad():
    start('ichigo', bot=5)
    tap('Numpad1')
    step()
    until(lambda f: p(f)['can_ghost_step'])
    chord('ArrowUp', 'Numpad3')
    fs = step(5)
    g = next((x for x in fs if 'p1_ghost_step' in x['events']), None)
    check(g, ('numpad ghost', [compact(x) for x in fs]))
    return rec(g)


def num_alias():
    start('ichigo', x=410, opp=880)
    r0 = last()
    tap('Numpad6')
    k6 = step()[-1]
    check(p(k6)['state'] == 0 and p(k6)['last_action'] == 0, compact(k6))
    down('ArrowRight')
    rr = step(3)[-1]
    up('ArrowRight')
    down('ArrowLeft')
    ll = step(5)[-1]
    up('ArrowLeft')
    step()
    check(p(rr)['x'] > p(r0)['x'] and p(ll)['x'] < p(rr)['x'], [compact(rr), compact(ll)])
    down('ArrowDown')
    gd = step(2)[-1]
    up('ArrowDown')
    step()
    check(p(gd)['state'] == 4, compact(gd))
    chord('ArrowUp', 'Numpad1')
    j = step()[0]
    check(p(j)['current_move_name'] == 'skill_up', compact(j))
    step(18)
    tap('Numpad2')
    a = step()[-1]
    check(not p(a)['on_ground'], compact(a))
    tap('Numpad4')
    u = step()[0]
    check(p(u)['current_move_name'] == 'air_ranged', compact(u))
    step(25)
    until(lambda fr: p(fr)['state'] in (0, 1) and p(fr)['on_ground'])
    tap('Numpad5')
    i = step()[0]
    check(p(i)['current_move_name'] == 'bisha' and p(i)['qi'] < 20, compact(i))
    return {'moveRight': p(rr)['x'], 'moveLeft': p(ll)['x'], 'downGuard': p(gd)['state'], 'upNumpad1': p(j)['current_move_name'], 'numpad2JumpLeft': p(a)['jumps_left'], 'numpad4': p(u)['current_move_name'], 'numpad5': p(i)['current_move_name'], 'numpad6': 'disabled as specified'}


def num_escape():
    start('naruto', bot={1: 7})
    f = until(lambda fr: p(fr)['can_escape'])
    tap('NumpadAdd')
    fs = step()
    g = next((fr for fr in fs if 'p1_substitution' in fr['events']), None)
    check(g, [compact(fr) for fr in fs])
    return rec(g)


def neardash():
    start('ichigo', x=500, opp=820)
    before = last()
    tap('KeyL')
    fs = step(2)
    r = next((f for f in fs if p(f)['state'] == 3), None)
    check(r and p(r)['stamina'] == 80 and (p(fs[-1])['x'] > p(before)['x'] + 15), (compact(before), [compact(f) for f in fs]))
    check(all(abs(p(fr)['x'] - p(before)['x'] - dx) < 0.01
              for fr, dx in zip(fs, (0, 0, 9.225, 18.45))), [compact(f) for f in fs])
    return {'before': compact(before), **rec(r)}


def meter_threshold(mode):
    """Change only the starting resource to test each side of the 60 qi threshold and 80 stamina expenditure."""
    # The opening hit earns 6.8 qi. Check just below and exactly at 60.
    cfg = {'qi': 52.2 if mode == 'low_qi' else 53.2 if mode == 'exact_qi' else 100}
    if mode in ('low_sp', 'exact_sp'):
        cfg['max_sp'] = 79 if mode == 'low_sp' else 80
    start('ichigo', **cfg)
    tap('KeyJ')
    step()
    before = until(lambda f: p(f)['move_has_hit_or_blocked'])
    pre = p(before)
    if mode in ('low_qi', 'exact_qi'):
        check(abs(pre['qi'] - (59 if mode == 'low_qi' else 60)) < 1e-4, compact(before))
    allowed = mode != 'low_qi'
    check(pre['can_ghost_step'] == allowed and t(before)['hp'] < t(frames()[0])['hp'], compact(before))
    chord('KeyW','KeyL')
    fs = step(5)
    gs = [f for f in fs if 'p1_ghost_step' in f['events']]
    check(bool(gs) == allowed, {'mode': mode, 'before': compact(before), 'after': [compact(f) for f in fs]})
    if allowed:
        check(abs(pre['qi'] - p(gs[0])['qi'] - 60) < 1e-4 and pre['stamina'] - p(gs[0])['stamina'] == min(80, pre['stamina']), compact(gs[0]))
    else:
        check(p(fs[-1])['qi'] == pre['qi'] and p(fs[-1])['stamina'] == pre['stamina'], compact(fs[-1]))
    return {'inputFixture': cfg, 'onContact': compact(before), 'allowed': allowed, 'ghostEvents': len(gs), 'after': compact(gs[0] if gs else fs[-1])}


def rejected_escape():
    start('ichigo', bot={1: 14})
    f = until(lambda fr: p(fr)['state'] in (6, 7, 8, 9), cap=35)
    tap('KeyP')
    fs = step(4)
    check(not p(f)['can_escape'] and any((p(fr)['last_action'] == 18 for fr in fs)) and all((not ('p1_reiatsu_burst' in fr['events'] or 'p1_substitution' in fr['events']) for fr in fs)), [compact(x) for x in fs])
    return {'before': compact(f), 'escapeEvents': 0}


def counter_reactive():
    start('sasuke', bot={1: 7})
    chord('KeyS', 'KeyU')
    fs = step(13)
    r = next((fr for fr in fs if p(fr)['current_move_name'] == 'counter_chidori'), None)
    check(r and p(r)['qi'] == 100, [compact(fr) for fr in fs])
    return rec(r)


def counter_postattack():
    start('sasuke', x=310, opp=870)
    tap('KeyJ')
    step(6)
    chord('KeyS', 'KeyU')
    fs = step(3)
    r = next((fr for fr in fs if p(fr)['current_move_name'] == 'skill_special_down'), None)
    check(r and t(r)['hp'] == t(frames()[0])['hp'], [compact(fr) for fr in fs])
    return rec(r)


def cancel_ranged():
    start('ichigo', x=555, opp=610)
    tap('KeyU')
    step(7)
    bef = last()
    tap('KeyI')
    fs = step(4)
    r = next((fr for fr in fs if p(fr)['current_move_name'] == 'bisha'), None)
    check(r and p(bef)['current_move_name'] == 'ranged' and p(bef)['move_has_hit_or_blocked'], [compact(bef)] + [compact(fr) for fr in fs])
    return {'before': compact(bef), **rec(r)}


def throw_side():
    start('sasuke', x=606, opp=560)
    down('KeyA')
    step()
    up('KeyA')
    step()
    check(p(last())['facing'] < 0, compact(last()))
    bef = last()
    chord('KeyA', 'KeyU')
    fs = step(24)
    r = next((fr for fr in fs if p(fr)['current_move_name'] == 'throw_skill'), None)
    check(r and p(r)['facing'] < 0 and any((t(fr)['hp'] < t(bef)['hp'] for fr in fs)), [compact(fr) for fr in fs])
    return {**rec(r), 'damage': t(bef)['hp'] - min((t(fr)['hp'] for fr in fs))}


def air_hit(fid, key, gap, opp_jump=False):
    start(fid, x=450, opp=450 + gap, platforms=[], bot={1: 3} if opp_jump else 0)
    tap('KeyK')
    step()
    tap(key)
    fs = step(22)
    fs0 = frames()[0]
    dmg = t(fs0)['hp'] - min((t(f)['hp'] for f in fs))
    if fid == 'naruto':
        # This is a traveling melee attack, not a projectile. The 3.8.8.6
        # 205-gap trial also missed. The 140-gap trial dealt one 80 HP hit.
        # Our jump timing differs, so these are project contact regressions.
        check(any(p(f)['current_move_name'] == 'air_ranged' for f in fs), 'no airborne launch')
        check(not any(f['projectiles'] for f in fs), 'unexpected projectile')
        check(dmg == (80 if gap == 140 else 0), ('air skill damage', gap, dmg))
    else:
        check(dmg > 0, ('projectile missed target', fid, key, gap))
    return {'damage': dmg, 'gap': gap, 'projectiles': sum((any((pr['owner'] == 0 for pr in f['projectiles'])) for f in fs))}


def overlap(kind):
    start('ichigo')
    down('KeyJ')
    if kind == 'released':
        up('KeyJ')
    down('KeyW')
    up('KeyW')
    if kind != 'released':
        up('KeyJ')
    fs = step(1)
    r = next((fr for fr in fs if p(fr)['current_move_name']), None)
    expected = 'skill_up' if kind == 'overlap' else 'attack_1'
    check(r and p(r)['current_move_name'] == expected, (kind, [compact(fr) for fr in fs]))
    return rec(r)


def reversedghost():
    start('ichigo')
    tap('KeyJ')
    step()
    until(lambda f: p(f)['can_ghost_step'])
    down('KeyL')
    down('KeyW')
    up('KeyL')
    up('KeyW')
    fs = step(3)
    g = next((fr for fr in fs if 'p1_ghost_step' in fr['events']), None)
    check(g and p(g)['y'] == 0 and abs(p(frames()[g['frame']+3])['y']-17.85)<0.01,
          ('reverse ghost chord', [compact(fr) for fr in fs]))
    return rec(g)


def earn_super():
    """Reach 300 from the real 100 opening qi with physical J hits and then release S+I."""
    start('ichigo', x=1112, opp=1164)
    opening = last()
    charges = []
    taps = 0
    while p(last())['qi'] < 300 and taps < 35:
        tap('KeyJ')
        fs = step(31)
        taps += 1
        charges.append(p(fs[-1])['qi'])
    check(charges[-1] == 300, charges)
    chord('KeyS', 'KeyI')
    fs = step(12)
    r = next((fr for fr in fs if p(fr)['current_move_name'] == 'bisha_super'), None)
    check(r and p(r)['qi'] == 0, [compact(fr) for fr in fs])
    return {'opening': compact(opening), 'hitAttempts': taps, 'qiTrace': charges, 'beforeSuper': 300, **rec(r)}


def allcases():
    keymap = {'attack_1': ['KeyJ'], 'skill_down': ['KeyS', 'KeyJ'], 'skill_up': ['KeyW', 'KeyJ'], 'ranged': ['KeyU'], 'skill_special_down': ['KeyS', 'KeyU'], 'skill_special_up': ['KeyW', 'KeyU'], 'throw': ['KeyD', 'KeyJ'], 'throw_skill': ['KeyD','KeyU'], 'bisha': ['KeyI'], 'bisha_up': ['KeyW', 'KeyI'], 'bisha_super': ['KeyS', 'KeyI'], 'air_attack': ['KeyJ'], 'air_ranged': ['KeyU'], 'air_bisha': ['KeyI']}
    for fid in ('ichigo', 'naruto', 'sasuke', 'uryuu'):
        for name, keys in keymap.items():
            if (fid in ('ichigo','naruto') and name == 'air_bisha') or (fid == 'uryuu' and name == 'bisha_up'):
                continue
            run(fid + ':' + name, lambda: cast(fid, keys, name))
        run(fid + ':move_guard_jump_dash', lambda: neutral(fid))
        run(fid + ':escape', lambda: escape(fid))
        run(fid + ':combo', lambda: combo(fid))
        run(fid + ':ghost_lunge_onhit', lambda: ghost(fid))
    for lbl, dd, bot, side in [('onblock', 'lunge', 5, 'center'), ('rise', 'rise', 5, 'center'), ('lunge', 'lunge', 0, 'center'), ('dive', 'dive', 0, 'center'), ('rightwall', 'lunge', 0, 'rightwall'), ('leftwall', 'lunge', 0, 'leftwall'), ('fromright', 'lunge', 0, 'fromright')]:
        run('extra:ghost_' + lbl, lambda: ghost('ichigo', dd, bot, side))
    for key in ('KeyJ', 'KeyU', 'KeyI'):
        run('uryuu:aim_' + key, lambda: aimset(key))
    run('sasuke:hold_J', lambda: combo('sasuke', held=True))
    for number in (2, 4):
        run('sasuke:late_fireball' + str(number), lambda: combo('sasuke', fire=number))
    run('sasuke:force_counter', counter)
    run('extra:actual_block', guardtest)
    run('extra:drop_platform', platform)
    run('extra:zero_meter', meterlock)
    run('extra:whiff_plain_L_no_ghost', airborne_ghost_negative)
    run('extra:numpad', numpad)
    run('extra:overlap_attack_up', lambda: overlap('overlap'))
    run('extra:released_attack_not_modified', lambda: overlap('released'))
    run('extra:reverse_ghost_rise', reversedghost)
    run('extra:num_alias_layout', num_alias)
    run('extra:num_add_escape', num_escape)
    run('extra:ground_dash', neardash)
    run('extra:ghost_precontact', lambda: ghost('ichigo', early=True))
    for mode in ('low_qi', 'exact_qi', 'low_sp', 'exact_sp'):
        run('extra:resource_' + mode, lambda: meter_threshold(mode))
    run('extra:bisha_escape_locked', rejected_escape)
    run('sasuke:react_counter', counter_reactive)
    run('sasuke:whiff_to_stance', counter_postattack)
    run('ichigo:ranged_to_bisha', cancel_ranged)
    run('sasuke:right_side_throw', throw_side)
    run('ichigo:natural_300_super', earn_super)
    run('naruto:air_ranged_contact', lambda: air_hit('naruto', 'KeyU', 140))
    run('naruto:air_ranged_far', lambda: air_hit('naruto', 'KeyU', 208))
    run('uryuu:air_attack_contact', lambda: air_hit('uryuu', 'KeyJ', 100, True))
    run('uryuu:air_ranged_contact', lambda: air_hit('uryuu', 'KeyU', 105, True))


if __name__ == '__main__':
    ARGS = arguments()
    CHECKOUT = ARGS.checkout
    ARGS.out.parent.mkdir(parents=True, exist_ok=True)
    ds.BvnDualEnv = create_env
    with tempfile.TemporaryDirectory(prefix='bvn-handtest-') as temp:
        root = Path(temp)
        shutil.copytree(CHECKOUT / 'data', root / 'data')
        (root / 'viewer').mkdir()
        shutil.copyfile(ARGS.html or CHECKOUT / 'viewer/dashboard.html', root / 'viewer/dashboard.html')
        svc = Fixture(root)
        svc.orig = json.loads((root / 'data/maps/seireitei.json').read_text())
        http = ThreadingHTTPServer(('127.0.0.1', 0), ds.make_handler(svc))
        th = threading.Thread(target=http.serve_forever, daemon=True)
        th.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(executable_path=os.environ.get('BVN_BROWSER') or shutil.which('chromium'), headless=True, args=['--mute-audio', '--disable-dev-shm-usage'])
                page = browser.new_page(viewport={'width': 1280, 'height': 980}, reduced_motion='reduce')
                page.set_default_timeout(18000)
                pressed = set()
                page.add_init_script("const real=setTimeout;window.setTimeout=(fn,ms,...a)=>{if(fn?.name==='stepLive'){window.__simStep=fn;return 424242}return real(fn,ms,...a)};")
                pgerr = []
                page.on('pageerror', lambda e: pgerr.append(str(e)))
                page.goto('http://127.0.0.1:' + str(http.server_port))
                page.wait_for_selector('#liveP2Bot option', state='attached')
                allcases()
                browser.close()
                print('Page errors:', pgerr)
                print('SUMMARY', sum((r['result'] == 'pass' for r in rows)), '/', len(rows), flush=True)
        finally:
            http.shutdown()
            http.server_close()
    if not rows or any((r['result'] != 'pass' for r in rows)) or pgerr:
        raise SystemExit(1)
