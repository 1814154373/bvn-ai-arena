"""Black-box regression for the sports_v1 audit, using the same PyO3 engine as the desktop app.

Both players get production 15-frame opponent delay. Scripts below are predetermined;
the referee reads an omniscient replay only AFTER the last input. Only the small
JSON rules/map/fighter fixtures are copied, never viewer assets or source game files.
"""
import json
import shutil

import numpy as np
import pytest

from bvn_arena import Action as A, BvnDualEnv, OBS_DIM, OBS_INDEX, ROSTER, default_data_dir


@pytest.fixture
def make(tmp_path):
    def factory(*, p1="ichigo", p2="ichigo", gap=55, qi=100, center=600, rule_overrides=None, mod_moves=None, mod_defender=None):
        root = tmp_path / "arena"
        for name in ("fighters", "rules", "maps"):
            target = root / name
            target.mkdir(parents=True, exist_ok=True)
            for path in (default_data_dir() / name).glob("*.json"):
                shutil.copyfile(path, target / path.name)
        def update(file, mutator):
            path = root / file
            obj = json.loads(path.read_text(encoding="utf-8"))
            mutator(obj)
            path.write_text(json.dumps(obj), encoding="utf-8")
        update("maps/standard_arena.json", lambda m: m.update(spawn_p1_x=center-gap/2, spawn_p2_x=center+gap/2))
        update("rules/sports_v1.json", lambda r: r.update(initial_qi=qi, spawn_jitter_x=0, **(rule_overrides or {})))
        if mod_moves is not None:
            update(f"fighters/{p1}.json", lambda f: mod_moves(f["moves"]))
        if mod_defender is not None:
            update(f"fighters/{p2}.json", mod_defender)
        env = BvnDualEnv(p1, p2, data_dir=root, obs_delay_frames=15, mirror_p2=True, seed=0, record_replay=True)
        env.reset(seed=0)
        return env
    return factory


def replay(env, commands, defender=A.NOOP, end=60):
    for n in range(1, end + 1):
        a = commands.get(n, A.NOOP)
        b = defender.get(n, A.NOOP) if isinstance(defender, dict) else defender
        env.step(a, b)
    result = json.loads(env.export_replay_json("script A", "script B"))
    assert result["obs_delay_frames"] == 15 and result["frames"][-1]["frame"] == end
    return result["frames"]


def p(frame, i=0):
    return frame["fighters"][i]


def at(f, n, i=0):
    assert f[n]["frame"] == n
    return p(f[n], i)


@pytest.mark.parametrize("second", [10, 11, 12])
def test_held_front_guard_has_no_single_frame_hole(make, second):
    env = make()
    f = replay(env, {1:A.ATTACK, second:A.ATTACK}, A.GUARD)
    assert p(f[-1], 1)["hp"] == p(f[0], 1)["hp"]
    assert env.stats()["p2_blocks"] == 2  # neither attack may have simply missed


@pytest.mark.parametrize("roster_id", ROSTER)
@pytest.mark.parametrize("defender", [A.GUARD, A.NOOP])
def test_owned_projectile_confirms_current_cast(make, roster_id, defender):
    f = replay(make(p1=roster_id), {1:A.RANGED}, defender)
    impact = [fr for fr in f if p(fr)["current_move_name"] == "ranged" and p(fr)["move_has_hit_or_blocked"]]
    assert impact, (roster_id, defender)
    assert any(p(fr)["can_ghost_step"] for fr in impact)


def test_ichigo_ranged_into_bisha_enters_requested_move(make):
    f = replay(make(), {1:A.RANGED, 14:A.BISHA})
    assert at(f,14)["current_move_name"] == "bisha"


def test_older_projectile_cannot_confirm_new_cast_of_same_move(make):
    # Stress cast identity: first slow shot arrives while another U is active.
    def slow(moves):
        moves["ranged"]["projectiles"][0].update(vx=4.0, ttl=120)
    f = replay(make(gap=230, mod_moves=slow), {1:A.RANGED, 32:A.RANGED}, end=58)
    hits = [n for n in range(1,len(f)) if at(f,n,1)["hp"] < at(f,n-1,1)["hp"]]
    assert hits and hits[0] > 32
    assert at(f,hits[0])["current_move_name"] == "ranged"
    assert not at(f,hits[0])["move_has_hit_or_blocked"]
    assert at(f,hits[0])["can_ghost_step"]  # ordinary free movement is independent of projectile ownership


def test_ghost_distance_and_guardstun_release(make):
    f = replay(make(), {1:A.ATTACK,8:A.GHOST_DOWN}, {**dict.fromkeys(range(1,9), A.GUARD), 9:A.DASH}, end=12)
    assert "p1_ghost_step" in f[8]["events"]
    assert abs(at(f,8)["x"]-at(f,7)["x"]) == pytest.approx(140, abs=1e-3)
    assert at(f,7,1)["stun_remaining"] > 0 and at(f,8,1)["stun_remaining"] == 0
    assert at(f,9,1)["state"] == 3  # defender can dash, not merely change facing


@pytest.mark.parametrize("roster_id,damage",list(zip(ROSTER, [75,78,76,68])))
def test_throw_breaks_guard_only_on_contact(make,roster_id,damage):
    near = make(p1=roster_id,gap=46)
    near_mask = near.action_masks()[0].copy()
    f = replay(near, {1:A.THROW}, A.GUARD, end=28)
    assert near.stats()["p1_damage_dealt"] == pytest.approx(damage)
    assert any(p(t,1)["state"] == 9 for t in f)
    far = make(p1=roster_id,gap=480)
    assert np.array_equal(near_mask, far.action_masks()[0]), "current range leaked via mask"
    f = replay(far, {1:A.THROW}, A.GUARD, end=28)
    assert any(p(t)["current_move_name"] == "throw" for t in f), "a whiff is legal"
    assert p(f[-1],1)["hp"] == p(f[0],1)["hp"]


def test_throw_mask_cannot_leak_changed_enemy_before_250ms(make):
    a, b = make(gap=75), make(gap=75)
    oa, _ = a.reset(); ob, _ = b.reset()
    assert np.array_equal(oa,ob)
    for _ in range(6):
        oa, *_ = a.step(A.NOOP,A.MOVE_RIGHT)
        ob, *_ = b.step(A.NOOP,A.MOVE_LEFT)
        # Skip frames with actual body contact, where displacement legitimately reveals contact.
        if oa[OBS_INDEX["self_x"]] != ob[OBS_INDEX["self_x"]]:
            break
        assert oa[OBS_INDEX["opp_x"]] == ob[OBS_INDEX["opp_x"]]
        assert np.array_equal(a.action_masks()[0], b.action_masks()[0])


def test_ghost_followup_suppresses_meter_and_scales_different_skill(make):
    f = replay(make(),{1:A.SKILL_DOWN,11:A.GHOST_DOWN,12:A.ATTACK})
    assert at(f,10,1)["hp"] < at(f,0,1)["hp"]
    first = at(f,11,1)["hp"]
    after = [fr for fr in f[12:] if p(fr,1)["hp"]<first]
    assert after, "different follow-up must still connect"
    # Fixed data: ordinary second-hit jab without ghost modifier deals 42 * .92.
    dmg = first-p(after[0],1)["hp"]
    assert 0 < dmg < 42 * .92 - .02
    assert p(after[0])["qi"] == pytest.approx(at(f,11)["qi"])


def test_repeat_skill_no_more_damage_and_forces_knockdown(make):
    f = replay(make(), {1:A.SKILL_DOWN,11:A.GHOST_DOWN,12:A.SKILL_DOWN})
    initial_damage = at(f,0,1)["hp"] - at(f,10,1)["hp"]
    assert initial_damage > 0
    assert at(f,12)["current_move_name"] == "skill_down"
    assert min(p(t,1)["hp"] for t in f[11:]) == pytest.approx(at(f,10,1)["hp"])
    assert any(p(t,1)["state"] == 9 for t in f[12:26])


def test_dropped_combo_enters_knockdown_not_idle(make):
    f = replay(make(), {1:A.ATTACK}, end=68)
    states = [p(fr,1)["state"] for fr in f]
    start=states.index(6) # hitstun
    following=next(state for state in states[start+1:] if state!=6)
    assert following == 9


def test_protected_knockdown_cannot_fast_wake_but_normal_throw_can(make):
    # Lower the combo threshold only in this fixture; no need to force a 10-hit route.
    for is_protected in (False,True):
        env = make(rule_overrides={"combo_max_hits":1} if is_protected else {})
        attacker={1:A.ATTACK if is_protected else A.THROW}
        defender={n:A.DASH for n in range(12,85)}
        f = replay(env, attacker, defender, end=90)
        assert any(p(fr,1)["state"] == 9 for fr in f)
        fast = any("p2_fast_wakeup" in fr["events"] for fr in f)
        assert fast == (not is_protected)


def test_atomic_action_and_observation_sizes(make):
    env=make()
    o1,o2=env.reset(seed=21)
    assert o1.shape == o2.shape == (OBS_DIM,) and OBS_DIM==84
    assert len(env.action_masks()[0]) == 20
    # Existing non-ghost controls retain their numbers. New v3 policies require 20 outputs.
    assert [int(a) for a in (A.NOOP,A.GUARD,A.THROW,A.GHOST_RISE,A.ESCAPE,A.GHOST_DOWN)] == [0,5,13,17,18,19]

@pytest.mark.parametrize("fighter", ["sasuke","ichigo"])
def test_super_whiff_meter_is_character_specific(make, fighter):
    f = replay(make(p1=fighter,gap=850,qi=300), {1:A.MOVE_LEFT, 2:A.BISHA_SUPER}, end=90)
    assert at(f,2)["current_move_name"] == "bisha_super"
    assert p(f[-1],1)["hp"] == p(f[0],1)["hp"]
    assert p(f[-1])["qi"] == pytest.approx(300 if fighter == "sasuke" else 0)


def test_sasuke_super_hit_is_not_free(make):
    f = replay(make(p1="sasuke",gap=90,qi=300),{1:A.BISHA_SUPER}, end=65)
    assert any(p(fr,1)["hp"] < at(f,0,1)["hp"] for fr in f)
    assert p(f[-1])["qi"] == pytest.approx(0)


@pytest.mark.parametrize("qi,can_force", [(100,True),(0,False)])
def test_sasuke_can_buy_force_counter_on_second_tap_only(make,qi,can_force):
    f = replay(make(p1="sasuke",gap=500,qi=qi),{1:A.SKILL_SPECIAL_DOWN, 6:A.SKILL_SPECIAL_DOWN},end=30)
    assert at(f,1)["current_move_name"] == "skill_special_down"
    forced = [fr for fr in f if p(fr)["current_move_name"] == "counter_chidori"]
    assert bool(forced) == can_force
    if forced:
        assert p(forced[0])["qi"] < qi


@pytest.mark.parametrize("shot",[A.ATTACK,A.RANGED])
def test_uryuu_air_aiming_shoots_in_opposite_vertical_directions(make,shot):
    def vertical_velocity(direction):
        inputs = {1:A.JUMP,2:shot,**dict.fromkeys(range(3,23),direction)}
        f = replay(make(p1="uryuu",gap=400),inputs,end=26)
        shots=[pr for fr in f for pr in fr["projectiles"] if pr["owner"]==0]
        assert shots, "expected an actual launched arrow, not merely the aiming/firing animation"
        return shots[0]["vy"]
    assert vertical_velocity(A.JUMP)>0
    assert vertical_velocity(A.JUMP_DOWN)<0

def test_air_ghost_direction_is_an_input_not_hidden_autotarget(make):
    for action,event in [(A.GHOST_RISE,"p1_ghost_rise"),(A.GHOST_DOWN,"p1_ghost_dive")]:
        f=replay(make(gap=500),{1:A.JUMP,9:action},end=11)
        assert event in f[9]["events"] and "p1_ghost_step" in f[9]["events"]
        dy=at(f,9)["y"]-at(f,8)["y"]
        assert (dy > 0) if action==A.GHOST_RISE else (dy < 0)
        assert at(f,8)["jumps_left"]==at(f,9)["jumps_left"]
        assert all(not p(fr)["move_has_hit_or_blocked"] for fr in f)


def test_guard_needs_prior_commitment_not_a_zero_frame_parry(make):
    def damage(first_guard_frame):
        env=make()
        replay(env, {1:A.ATTACK}, dict.fromkeys(range(first_guard_frame,20),A.GUARD),end=21)
        return env.stats()["p1_damage_dealt"]
    assert damage(1)==0
    assert damage(7)>0  # this jab contacts on frame seven


def test_head_on_airborne_bodies_do_not_swap_through_each_other(make):
    controls={1:A.JUMP, **dict.fromkeys(range(2,17), A.MOVE_RIGHT)}
    f=replay(make(gap=50), controls, controls, end=16)
    assert all(p(fr)["y"]>0 and p(fr,1)["y"]>0 for fr in f[1:])
    assert all(p(fr)["x"]<p(fr,1)["x"] for fr in f)


def test_high_jump_still_allows_clear_crossup(make):
    f=replay(make(gap=46),{1:A.JUMP,**dict.fromkeys(range(3,24), A.MOVE_RIGHT)},end=24)
    assert any(p(fr)["y"] > p(fr,1)["y"]+70 and p(fr)["x"]>p(fr,1)["x"] for fr in f)


def test_throw_respects_facing_when_large_box_overlaps_back_target(make):
    # Exaggerated reach isolates the facing gate from ordinary range checks.
    def large(moves):
        moves["throw"]["hitbox"].update(ox=0, w=300)
    env=make(gap=50,mod_moves=large)
    f=replay(env, {1:A.MOVE_LEFT,2:A.THROW},end=35)
    assert at(f,2)["facing"] < 0 and at(f,2)["current_move_name"] == "throw"
    assert env.stats()["p1_damage_dealt"]==0


def test_overlapping_multihit_cast_is_not_a_repeated_skill(make):
    # This controlled fixture gives a single directional skill two or more
    # genuine contact windows. The repeated-cast ban must not reject hit 2.
    def multihit(moves):
        moves["skill_down"].update(startup=5,active=15,total_frames=35,hit_interval=4,
                                knockback_x=0,knockback_y=0,move_vx=0,move_vy=0)
    f=replay(make(mod_moves=multihit),{1:A.SKILL_DOWN},end=30)
    contacts=[n for n in range(1,len(f)) if at(f,n,1)["hp"]<at(f,n-1,1)["hp"]]
    assert len(contacts)>=2 and at(f,contacts[1])["current_move_name"]=="skill_down"


@pytest.mark.parametrize("strong", [False, True])
def test_super_locks_only_current_hit_unless_strong_break(make, strong):
    # Isolate persistence instead of testing a guessed original-game combo route:
    # leave the opponent stunned in reach until the next ordinary jab lands.
    def controlled(moves):
        m=moves["bisha"]
        m.update(move_vx=0,move_vy=0)
        m["projectiles"][0].update(strong_guard_break=strong,hitstun=75,knockback_x=0,knockback_y=0,is_knockdown=False)
    f=replay(make(mod_moves=controlled),{1:A.BISHA,42:A.ATTACK},{50:A.ESCAPE},end=56)
    hits=[n for n in range(1,len(f)) if at(f,n,1)["hp"]<at(f,n-1,1)["hp"]]
    assert len(hits)==2 and at(f,hits[-1])["current_move_name"]=="attack_1"
    assert not at(f,hits[0],1)["can_escape"]
    assert at(f,hits[-1],1)["can_escape"] == (not strong)
    assert (at(f,50,1)["escape_cd"] == 0) == strong


def test_v3_20_logit_onnx_runs_on_matching_env_mask(make,tmp_path):
    # A tiny identity graph using the 84-wide observation + v3 20-wide mask contract.
    # No training, large model, GPU, or network required.
    import onnx
    from onnx import helper, TensorProto
    from bvn_arena import OnnxPolicyBot
    obs=helper.make_tensor_value_info("obs",TensorProto.FLOAT,[1,84])
    mask=helper.make_tensor_value_info("action_mask",TensorProto.FLOAT,[1,20])
    logits=helper.make_tensor_value_info("logits",TensorProto.FLOAT,[1,20])
    g=helper.make_graph([helper.make_node("Identity",["action_mask"],["logits"])],"v3_agent",[obs,mask],[logits])
    model=helper.make_model(g,opset_imports=[helper.make_opsetid("",17)])
    model.ir_version=9
    target=tmp_path/"v3.onnx"
    onnx.save(model,str(target))
    env=make()
    o,_=env.reset()
    legal=env.action_masks()[0]
    a=OnnxPolicyBot(target,mask_invalid_actions=True).act(o,legal)
    assert 0 <= a < 20 and legal[a]

def test_training_override_keeps_normal_hitstun_recovery(make):
    frames = replay(make(rule_overrides={"training_mode": True}), {1: A.ATTACK})
    states = [p(frame, 1)["state"] for frame in frames]
    start = states.index(6)
    assert next(state for state in states[start + 1:] if state != 6) == 0


def test_blocked_ghost_same_frame_dash_works_on_either_player(make):
    # Both neutral and pressed-on-the-same-frame decisions must work regardless
    # of which physical side of the engine performs the ghost.
    attacker = {1: A.ATTACK, 8: A.GHOST_DOWN}
    defender = {**dict.fromkeys(range(1, 8), A.GUARD), 8: A.DASH}
    for atk, defense, i in ((attacker, defender, 1), (defender, attacker, 0)):
        frames = replay(make(), atk, defense, end=12)
        assert at(frames, 7, i)["stun_remaining"] > 0
        assert at(frames, 8, i)["state"] == 3
        assert at(frames, 8, i)["invuln_frames"] > 0


@pytest.mark.parametrize("invuln,expected_damage", [(0, 75), (10, 0)])
def test_throw_checks_target_invulnerability_independent_of_range(make, invuln, expected_damage):
    # Cancel only the defender's horizontal dash motion in this fixture. Both
    # variants therefore occupy exactly the same space during the active grab.
    env = make(
        gap=46, p2="naruto",
        mod_defender=lambda cfg: cfg.update(dash_speed=0, dash_invuln_frames=invuln),
    )
    frames = replay(env, {1: A.THROW}, {6: A.DASH}, end=23)
    assert at(frames, 6, 1)["state"] == 3
    assert env.stats()["p1_damage_dealt"] == pytest.approx(expected_damage)

@pytest.mark.parametrize(
    "frames_to_press,required_swords",
    [
        ([1, 7, 17], ["attack_1", "attack_2"]),
        ([1, 7, 14, 23, 36], ["attack_1", "attack_2", "attack_3", "z_attack_4"]),
    ],
)
def test_sasuke_late_second_or_fourth_tap_spawns_a_fireball(make, frames_to_press, required_swords):
    env = make(p1="sasuke", gap=55, center=1107.5)
    frames = replay(env, dict.fromkeys(frames_to_press, A.ATTACK), end=56)
    moves = [p(fr)["current_move_name"] for fr in frames]
    for mov in required_swords:
        assert mov in moves
    assert "ranged" in moves
    assert moves.index(required_swords[-1]) < moves.index("ranged")
    if required_swords[-1] == "z_attack_4":
        # Sword four knocks down. A valid cancel still launches a fireball,
        # but it must not damage or confirm on a prone target.
        cast = moves.index("ranged")
        assert at(frames, cast, 1)["state"] == 9
        assert frames[48]["projectiles"]
        assert all(p(fr, 1)["hp"] == at(frames, cast, 1)["hp"]
                   and not p(fr)["move_has_hit_or_blocked"] for fr in frames[cast:])
        guarded = replay(make(p1="sasuke", gap=55, center=1107.5),
                         dict.fromkeys(frames_to_press, A.ATTACK), A.GUARD, end=56)
        assert at(guarded, 48)["current_move_name"] == "ranged"
        assert at(guarded, 48)["move_has_hit_or_blocked"]
        assert at(guarded, 48, 1)["state"] == 7
        return
    # At this near-wall spacing the fireball touches on its spawn frame and is
    # retired before replay capture. Assert the owning cast confirms and deals
    # real damage, not that the projectile necessarily lives into another frame.
    cast = moves.index("ranged")
    assert any(
        p(fr)["current_move_name"] == "ranged"
        and p(fr)["move_has_hit_or_blocked"]
        and p(fr, 1)["hp"] < at(frames, cast, 1)["hp"]
        for fr in frames[cast + 1:]
    )


def test_sasuke_held_j_chain_does_not_accidentally_fireball(make):
    env = make(p1="sasuke", gap=55, center=1107.5)
    frames = replay(env, dict.fromkeys(range(1, 43), A.ATTACK), end=42)
    moves = [p(fr)["current_move_name"] for fr in frames]
    assert "z_attack_4" in moves and "ranged" not in moves

@pytest.mark.parametrize("second_start,continues", [(14, True), (15, False)])
def test_contact_on_last_stun_frame_beats_drop_but_not_one_frame_late(make, second_start, continues):
    # First jab lands on frame 7 with 17 stun frames. Make the second contact
    # unambiguous by using a stationary, broad hit region active for just one frame.
    def single_frame(moves):
        move = moves["skill_down"]
        move.update(startup=10, active=1, hit_interval=0, move_vx=0, move_vy=0)
        move["hitbox"].update(ox=0, w=360, h=260)
    frames = replay(make(mod_moves=single_frame), {1: A.ATTACK, second_start: A.SKILL_DOWN}, end=30)
    assert at(frames, 7, 1)["state"] == 6
    assert at(frames, second_start)["current_move_name"] == "skill_down"
    earlier_hp = at(frames, 23, 1)["hp"]
    assert (at(frames, 25, 1)["hp"] < earlier_hp) == continues
    if continues:
        assert at(frames, 24, 1)["combo_hits_taken"] == 2
    else:
        assert at(frames, 24, 1)["knockdown_protected"]


def test_ordinary_guard_break_only_blocks_escape_for_its_own_hit(make):
    def ordinary_break(moves):
        moves["attack_1"].update(breaks_guard=True, no_escape=True, strong_guard_break=False)
    frames = replay(make(mod_moves=ordinary_break), {1: A.ATTACK, 12: A.SKILL_DOWN}, end=30)
    hits = [n for n in range(1, len(frames)) if at(frames, n, 1)["hp"] < at(frames, n-1, 1)["hp"]]
    assert len(hits) == 2
    assert not at(frames, hits[0], 1)["can_escape"]
    assert at(frames, hits[1], 1)["can_escape"]


@pytest.mark.parametrize("attacker", ROSTER)
@pytest.mark.parametrize("defender", ROSTER)
@pytest.mark.parametrize("side", [0, 1])
def test_corner_rethrows_allow_wakeup_and_jump(make, attacker, defender, side):
    pair = (attacker, defender) if side == 0 else (defender, attacker)
    env = make(p1=pair[0], p2=pair[1], center=1145 if side == 0 else 55, gap=46)
    throws = {n: A.THROW for n in range(1, 91)}
    jumps = {n: A.JUMP for n in range(12, 91)}
    inputs = (throws, jumps) if side == 0 else (jumps, throws)
    frames = replay(env, *inputs, end=90)
    target = [p(frame, 1-side) for frame in frames]
    hits = [n for n in range(1, len(target)) if target[n]["hp"] < target[n-1]["hp"]]
    assert hits and hits[0] < 12
    assert all(target[n-1]["state"] not in (9, 10) for n in hits)
    states = [f["state"] for f in target]
    assert states.index(9) < states.index(10) < states.index(2)
    assert len(hits) == 1 or hits[1] > states.index(2)


def test_low_stamina_defender_recovers_before_next_throw():
    # Fixed input stream from the seed-42 wall loop. No opponent state fed to either player.
    env = BvnDualEnv("ichigo", "ichigo", seed=42, map_id="standard_arena",
                     record_replay=True, mirror_p2=True)
    env.reset(42)
    for n in range(1, 301):
        defense = A.DASH if n == 1 or n > 95 else A.MOVE_LEFT if n == 95 else A.MOVE_RIGHT
        env.step(A.MOVE_RIGHT if n <= 203 else A.THROW, defense)
    frames = json.loads(env.export_replay_json("rush", "dash"))["frames"]
    target = [p(frame, 1) for frame in frames]
    down = [f for f in target if f["state"] == 9 and f["on_ground"]]
    assert down and min(f["stamina"] for f in down) < 5
    assert max(f["stamina"] for f in down) >= 10
    assert any(f["state"] == 10 for f in target)
    assert all(b["hp"] == a["hp"] for a, b in zip(target, target[1:]) if a["state"] in (9, 10))
