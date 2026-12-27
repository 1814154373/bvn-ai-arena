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
    # BVN 3.8.8.6 held guard takes 5% chip on blocked attacks (40 + 50 -> 4.5 chip), never a clean hit.
    assert env.stats()["p1_hits_landed"] == 0
    assert env.stats()["p2_blocks"] == 2  # neither attack may have simply missed
    assert p(f[0], 1)["hp"] - p(f[-1], 1)["hp"] == pytest.approx(4.5, abs=0.05)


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
    f = replay(make(gap=260, mod_moves=slow), {1:A.RANGED, 38:A.RANGED}, end=68)
    hits = [n for n in range(1,len(f)) if at(f,n,1)["hp"] < at(f,n-1,1)["hp"]]
    assert hits and hits[0] > 38
    assert at(f,hits[0])["current_move_name"] == "ranged"
    assert not at(f,hits[0])["move_has_hit_or_blocked"]
    assert at(f,hits[0])["can_ghost_step"]  # ordinary free movement is independent of projectile ownership


def test_ghost_distance_and_guardstun_release(make):
    f = replay(make(), {1:A.ATTACK,8:A.GHOST_DOWN}, {**dict.fromkeys(range(1,9), A.GUARD), 9:A.DASH}, end=12)
    assert "p1_ghost_step" in f[8]["events"]
    assert abs(at(f,12)["x"]-at(f,7)["x"]) == pytest.approx(16, abs=1e-3)
    assert at(f,7,1)["stun_remaining"] > 0 and at(f,8,1)["stun_remaining"] == 0
    assert at(f,9,1)["state"] == 3  # defender can dash, not merely change facing


@pytest.mark.parametrize("roster_id,damage",list(zip(ROSTER, [50,50,50,50])))
def test_throw_breaks_guard_only_on_contact(make,roster_id,damage):
    near = make(p1=roster_id,gap=46)
    near_mask = near.action_masks()[0].copy()
    f = replay(near, {1:A.THROW}, A.GUARD, end=54)
    assert near.stats()["p1_damage_dealt"] == pytest.approx(damage)
    # Real BVN 3.8.8.6 D+J throw deals 50 dmg with hurtType=0 (60f Hitstun, no instant KD).
    assert any(p(t,1)["state"] == 6 and p(t,1)["stun_remaining"] >= 50 for t in f)
    far = make(p1=roster_id,gap=480)
    assert np.array_equal(near_mask, far.action_masks()[0]), "current range leaked via mask"
    f = replay(far, {1:A.THROW}, A.GUARD, end=54)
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
    # Real 3.8.8.6 Ichigo S+U (skill_special_down) lands on frame 8 with hurtType=0 (33f hitstun).
    f = replay(make(),{1:A.SKILL_SPECIAL_DOWN,11:A.GHOST_DOWN,12:A.ATTACK,34:A.ATTACK})
    assert all(at(f,n)["state"] == 13 for n in range(11,34))
    assert at(f,34)["current_move_name"] == "attack_1"
    assert at(f,10,1)["hp"] < at(f,0,1)["hp"]
    first = at(f,11,1)["hp"]
    after = [fr for fr in f[12:] if p(fr,1)["hp"]<first]
    assert after, "different follow-up must still connect"
    # Fixed data: ordinary jab deals 40.0 (3.8.8.6 powerRate=1.0), ghost follow-up scales it by 0.70 -> 28.0.
    dmg = first-p(after[0],1)["hp"]
    assert dmg == pytest.approx(28.0)
    assert p(after[0])["qi"] == pytest.approx(at(f,11)["qi"])


def test_repeat_skill_no_more_damage_and_forces_knockdown(make):
    f = replay(make(), {1:A.SKILL_SPECIAL_DOWN,11:A.GHOST_DOWN,12:A.SKILL_SPECIAL_DOWN,34:A.SKILL_SPECIAL_DOWN})
    initial_damage = at(f,0,1)["hp"] - at(f,10,1)["hp"]
    assert initial_damage > 0
    assert at(f,12)["current_move_name"] == "" and at(f,33)["state"] == 13
    assert at(f,34)["current_move_name"] == "skill_special_down"
    assert min(p(t,1)["hp"] for t in f[11:]) == pytest.approx(at(f,10,1)["hp"])
    assert any(p(t,1)["state"] == 9 for t in f[34:48])
    assert "p2_repeated_skill_knockdown" in f[41]["events"]


def test_dropped_combo_enters_knockdown_not_idle(make):
    f = replay(make(), {1:A.ATTACK}, end=68)
    states = [p(fr,1)["state"] for fr in f]
    start=states.index(6) # hitstun
    following=next(state for state in states[start+1:] if state!=6)
    assert following == 9


def test_protected_knockdown_cannot_fast_wake_but_normal_throw_can(make):
    # Lower the combo threshold only in this fixture; real 3.8.8.6 S+J (Launch) opens fast-wake on floor bounce.
    for is_protected in (False,True):
        env = make(rule_overrides={"combo_max_hits":1} if is_protected else {})
        attacker={1:A.ATTACK if is_protected else A.SKILL_DOWN}
        defender={n:A.DASH for n in range(18,90)}
        f = replay(env, attacker, defender, end=95)
        assert any(p(fr,1)["state"] == 9 for fr in f)
        fast = any("p2_fast_wakeup" in fr["events"] for fr in f)
        assert fast == (not is_protected)


def test_atomic_action_and_observation_sizes(make):
    env=make()
    o1,o2=env.reset(seed=21)
    assert o1.shape == o2.shape == (OBS_DIM,) and OBS_DIM==84
    assert len(env.action_masks()[0]) == 21
    # Existing non-ghost controls retain their numbers. v5 adds a second throw at index 20.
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


@pytest.mark.parametrize("qi,can_force", [(100,True),(99,False),(0,False)])
def test_sasuke_can_buy_force_counter_on_second_tap_only(make,qi,can_force):
    f = replay(make(p1="sasuke",gap=500,qi=qi),{1:A.SKILL_SPECIAL_DOWN, 6:A.SKILL_SPECIAL_DOWN},end=30)
    assert at(f,1)["current_move_name"] == "skill_special_down"
    forced = [fr for fr in f if p(fr)["current_move_name"] == "counter_chidori"]
    assert at(f,1)["qi"] == qi
    assert bool(forced) == can_force
    if forced:
        assert p(forced[0])["qi"] == qi - 100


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
    def outcome(first_guard_frame):
        env=make()
        replay(env, {1:A.ATTACK}, dict.fromkeys(range(first_guard_frame,20),A.GUARD),end=21)
        st = env.stats()
        return st["p1_damage_dealt"], st["p1_hits_landed"], st["p2_blocks"]
    dmg1, hits1, blocks1 = outcome(1)
    dmg6, hits6, blocks6 = outcome(6)  # 3.8.8.6 Ichigo jab (startup=5) contacts on frame 6
    assert hits1 == 0 and blocks1 == 1 and dmg1 == pytest.approx(40.0 * 0.05, abs=0.05)
    assert hits6 == 1 and blocks6 == 0 and dmg6 >= 40.0 - 0.01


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
        m["projectiles"][0].update(
            strong_guard_break=strong,hitstun=85,knockback_x=0,knockback_y=0,
            is_knockdown=False,hurt_type="normal",max_hits=1,piercing=False,
        )
    f=replay(make(mod_moves=controlled),{1:A.BISHA,46:A.ATTACK},{55:A.ESCAPE},end=62)
    hits=[n for n in range(1,len(f)) if at(f,n,1)["hp"]<at(f,n-1,1)["hp"]]
    assert len(hits)==2 and at(f,hits[-1])["current_move_name"]=="attack_1"
    assert not at(f,hits[0],1)["can_escape"]
    assert at(f,hits[-1],1)["can_escape"] == (not strong)
    assert (at(f,55,1)["qi"] < at(f,54,1)["qi"]) == (not strong)


def test_v5_21_logit_onnx_runs_on_matching_env_mask(make,tmp_path):
    # A tiny identity graph using the 84-wide observation + v5 21-wide mask contract.
    # No training, large model, GPU, or network required.
    import onnx
    from onnx import helper, TensorProto
    from bvn_arena import OnnxPolicyBot
    obs=helper.make_tensor_value_info("obs",TensorProto.FLOAT,[1,84])
    mask=helper.make_tensor_value_info("action_mask",TensorProto.FLOAT,[1,21])
    logits=helper.make_tensor_value_info("logits",TensorProto.FLOAT,[1,21])
    g=helper.make_graph([helper.make_node("Identity",["action_mask"],["logits"])],"v3_agent",[obs,mask],[logits])
    model=helper.make_model(g,opset_imports=[helper.make_opsetid("",17)])
    model.ir_version=9
    target=tmp_path/"v3.onnx"
    onnx.save(model,str(target))
    env=make()
    o,_=env.reset()
    legal=env.action_masks()[0]
    a=OnnxPolicyBot(target,mask_invalid_actions=True).act(o,legal)
    assert 0 <= a < 21 and legal[a]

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


@pytest.mark.parametrize("invuln,expected_damage", [(0, 50), (10, 0)])
def test_throw_checks_target_invulnerability_independent_of_range(make, invuln, expected_damage):
    # Cancel only the defender's horizontal dash motion in this fixture. Both
    # variants therefore occupy exactly the same space during the active grab.
    env = make(
        gap=46, p2="naruto",
        mod_defender=lambda cfg: cfg.update(dash_speed=0, dash_invuln_frames=invuln),
    )
    frames = replay(env, {1: A.THROW}, {5: A.DASH}, end=48)
    assert at(frames, 5, 1)["state"] == 3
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
        # Real 3.8.8.6 Sasuke J4 (z_attack_4) has hurtType=0 (Hitstun, state==6), so the
        # canceled fireball connects directly into Hitstun and deals full 60 damage.
        cast = moves.index("ranged")
        assert at(frames, cast, 1)["state"] == 6
        assert any(
            p(fr)["current_move_name"] == "ranged"
            and p(fr)["move_has_hit_or_blocked"]
            and p(fr, 1)["hp"] < at(frames, cast, 1)["hp"]
            for fr in frames[cast + 1:]
        )
        guarded = replay(make(p1="sasuke", gap=55, center=1107.5),
                         dict.fromkeys(frames_to_press, A.ATTACK), A.GUARD, end=56)
        assert at(guarded, 46)["current_move_name"] == "ranged"
        assert at(guarded, 46)["move_has_hit_or_blocked"]
        assert at(guarded, 46, 1)["state"] == 7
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

@pytest.mark.parametrize("second_start,continues", [(13, True), (14, False)])
def test_contact_on_last_stun_frame_beats_drop_but_not_one_frame_late(make, second_start, continues):
    # First jab (startup=5) lands on frame 6 with 17 stun frames (last stun frame = 22).
    # Allow attack_1 -> skill_down cancel only in this controlled fixture to test the exact 1f boundary.
    def single_frame(moves):
        moves["attack_1"]["hitstun"] = 17
        moves["attack_1"]["cancel_on_hit"].append("skill_down")
        move = moves["skill_down"]
        move.update(startup=10, active=1, hit_interval=0, move_vx=0, move_vy=0)
        move["hitbox"].update(ox=0, w=360, h=260)
    frames = replay(make(mod_moves=single_frame), {1: A.ATTACK, second_start: A.SKILL_DOWN}, end=30)
    assert at(frames, 6, 1)["state"] == 6
    assert at(frames, second_start)["current_move_name"] == "skill_down"
    earlier_hp = at(frames, 22, 1)["hp"]
    assert (at(frames, 24, 1)["hp"] < earlier_hp) == continues
    if continues:
        assert at(frames, 23, 1)["combo_hits_taken"] == 2
    else:
        assert at(frames, 23, 1)["knockdown_protected"]


def test_ordinary_guard_break_only_blocks_escape_for_its_own_hit(make):
    def ordinary_break(moves):
        moves["attack_1"].update(breaks_guard=True, no_escape=True, strong_guard_break=False)
    frames = replay(make(mod_moves=ordinary_break), {1: A.ATTACK, 10: A.ATTACK}, end=30)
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
    throws = {n: A.THROW for n in range(1, 176)}
    jumps = {n: A.JUMP for n in range(12, 176)}
    inputs = (throws, jumps) if side == 0 else (jumps, throws)
    frames = replay(env, *inputs, end=175)
    target = [p(frame, 1-side) for frame in frames]
    hits = [n for n in range(1, len(target)) if target[n]["hp"] < target[n-1]["hp"]]
    assert hits and 33 < hits[0] < 46
    assert all(target[n-1]["state"] not in (9, 10) for n in hits)
    states = [f["state"] for f in target]
    assert states.index(9) < states.index(10) < states.index(2)
    assert len(hits) == 1 or hits[1] > states.index(2)


def test_low_stamina_defender_recovers_before_next_throw():
    # Fixed input stream from the seed-42 wall loop. No opponent state fed to either player.
    env = BvnDualEnv("ichigo", "ichigo", seed=42, map_id="standard_arena",
                     record_replay=True, mirror_p2=True)
    env.reset(42)
    # Longer measured dash moves the first wall grab to 313 and wakeup to 436.
    for n in range(1, 461):
        defense = A.DASH if n == 1 or n > 95 else A.MOVE_LEFT if n == 95 else A.MOVE_RIGHT
        env.step(A.MOVE_RIGHT if n <= 203 else A.THROW, defense)
    frames = json.loads(env.export_replay_json("rush", "dash"))["frames"]
    target = [p(frame, 1) for frame in frames]
    down = [f for f in target if f["state"] == 9 and f["on_ground"]]
    assert min(f["stamina"] for f in target[200:260]) < 5
    assert target[313]["state"] == 6 and target[436]["state"] == 10
    assert down and max(f["stamina"] for f in down) >= 25
    assert any(f["state"] == 10 for f in target)
    assert all(b["hp"] == a["hp"] for a, b in zip(target, target[1:]) if a["state"] in (9, 10))


@pytest.mark.parametrize(
    "fighter,act,gap,expected_hits",
    [
        ("ichigo", A.BISHA, 70, [100.0, 100.0, 150.0]),
        ("ichigo", A.BISHA, 175, [100.0, 100.0, 150.0]),
        ("ichigo", A.BISHA_UP, 60, [300.0]),
        ("ichigo", A.BISHA_SUPER, 80, [550.0]),
        ("ichigo", A.BISHA_SUPER, 180, [550.0]),
        ("naruto", A.BISHA, 65, [20.0] * 8 + [160.0]),
        ("naruto", A.BISHA, 175, [20.0] * 8 + [160.0]),
        ("naruto", A.BISHA_UP, 60, [20.0] * 5 + [40.0]),
        ("naruto", A.BISHA_SUPER, 75, [10.0, 10.0, 10.0, 30.0] + [50.0] * 8 + [100.0]),
        ("naruto", A.BISHA_SUPER, 175, [10.0, 10.0, 10.0, 30.0] + [50.0] * 8 + [100.0]),
        ("sasuke", A.BISHA, 70, [350.0]),
        ("sasuke", A.BISHA, 175, [350.0]),
        ("sasuke", A.BISHA_UP, 60, [30.0, 30.0, 30.0, 30.0, 50.0, 100.0]),
        ("sasuke", A.BISHA_SUPER, 75, [40.0, 120.0, 80.0, 80.0, 20.0, 20.0, 20.0, 20.0, 20.0, 180.0]),
        ("sasuke", A.BISHA_SUPER, 175, [40.0, 120.0, 80.0, 80.0, 20.0, 20.0, 20.0, 20.0, 20.0, 180.0]),
        ("uryuu", A.BISHA, 80, [300.0]),
        ("uryuu", A.BISHA, 175, [300.0]),
        ("uryuu", A.BISHA_SUPER, 80, [70.0, 70.0, 70.0, 70.0, 270.0]),
        ("uryuu", A.BISHA_SUPER, 175, [70.0, 70.0, 70.0, 70.0, 270.0]),
    ],
)
def test_all_four_fighters_supers_deliver_full_multihit_without_hit1_knockdown(make, fighter, act, gap, expected_hits):
    env = make(p1=fighter, p2="naruto", gap=gap, qi=300)
    frames = replay(env, {1: act}, end=120)
    hits = [
        round(at(frames, n - 1, 1)["hp"] - at(frames, n, 1)["hp"], 2)
        for n in range(1, len(frames))
        if at(frames, n, 1)["hp"] < at(frames, n - 1, 1)["hp"] - 1e-4
    ]
    assert hits == expected_hits, f"{fighter} {act} @ gap={gap}: got {hits}, expected {expected_hits}"
    # Every multi-hit super must keep defender out of Knockdown on hit 1 so all follow-ups connect
    if len(expected_hits) > 1:
        first_hit_frame = next(
            n for n in range(1, len(frames))
            if at(frames, n, 1)["hp"] < at(frames, n - 1, 1)["hp"] - 1e-4
        )
        assert at(frames, first_hit_frame, 1)["state"] != 9


@pytest.mark.parametrize(
    "fighter,cmds,gap,expected_hits,expected_dmg",
    [
        ("ichigo", {1: A.ATTACK, 8: A.ATTACK, 17: A.ATTACK, 27: A.BISHA}, 52, 6, 510.0),
        ("ichigo", {1: A.ATTACK, 8: A.ATTACK, 17: A.ATTACK, 27: A.BISHA_UP}, 52, 4, 460.0),
        ("ichigo", {1: A.SKILL_UP, 20: A.BISHA_UP}, 55, 4, 400.0),
        ("ichigo", {1: A.SKILL_SPECIAL_DOWN, 14: A.BISHA_SUPER}, 55, 2, 660.0),
        ("naruto", {1: A.ATTACK, 8: A.ATTACK, 16: A.ATTACK, 26: A.ATTACK, 36: A.BISHA}, 52, 13, 470.0),
        ("naruto", {1: A.RANGED, 18: A.SKILL_SPECIAL_DOWN, 36: A.SKILL_DOWN}, 58, 9, 300.0),
        ("sasuke", {1: A.ATTACK, 7: A.ATTACK, 14: A.ATTACK, 23: A.ATTACK, 34: A.BISHA}, 52, 5, 520.0),
        ("sasuke", {1: A.SKILL_SPECIAL_UP, 18: A.BISHA}, 52, 8, 390.0),
        ("uryuu", {1: A.ATTACK, 10: A.ATTACK, 24: A.ATTACK, 38: A.BISHA}, 60, 7, 480.0),
        ("uryuu", {1: A.ATTACK, 10: A.ATTACK, 24: A.ATTACK, 38: A.BISHA_SUPER}, 60, 11, 730.0),
    ],
)
def test_all_four_fighters_combo_and_juggle_routes_connect(make, fighter, cmds, gap, expected_hits, expected_dmg):
    env = make(p1=fighter, p2="naruto", gap=gap, qi=300)
    frames = replay(env, cmds, end=120)
    hits = [n for n in range(1, len(frames)) if at(frames, n, 1)["hp"] < at(frames, n - 1, 1)["hp"] - 1e-4]
    dmg = at(frames, 0, 1)["hp"] - at(frames, len(frames) - 1, 1)["hp"]
    assert len(hits) == expected_hits, f"{fighter} combo landed {len(hits)} != {expected_hits} hits"
    assert dmg == pytest.approx(expected_dmg, abs=0.1), f"{fighter} combo dealt {dmg:.1f} != {expected_dmg}"


def test_small_skills_do_not_instantly_knock_down_in_training_mode(make):
    # Exact 3.8.8.6 hurtType=0 ground skills across all 4 fighters keep opponent in Hitstun (never instant KD).
    normal_skills = [
        ("ichigo", A.SKILL_UP, 55, [20.0, 20.0, 60.0]),
        ("ichigo", A.SKILL_SPECIAL_DOWN, 55, [110.0]),
        ("naruto", A.SKILL_UP, 55, [20.0, 10.0]),
        ("naruto", A.RANGED, 75, [20.0, 20.0, 20.0]),
        ("naruto", A.SKILL_SPECIAL_DOWN, 55, [20.0, 20.0, 20.0, 20.0, 20.0]),
        ("sasuke", A.SKILL_DOWN, 55, [20.0, 20.0, 60.0]),
        ("sasuke", A.RANGED, 70, [60.0]),
        ("uryuu", A.SKILL_UP, 55, [20.0, 80.0]),
        ("uryuu", A.SKILL_SPECIAL_DOWN, 65, [20.0, 20.0, 20.0, 20.0]),
    ]
    for fighter, act, gap, exp_hits in normal_skills:
        env = make(p1=fighter, p2="naruto", gap=gap, rule_overrides={"training_mode": True})
        frames = replay(env, {1: act}, end=70)
        hits = [
            round(at(frames, n - 1, 1)["hp"] - at(frames, n, 1)["hp"], 2)
            for n in range(1, len(frames))
            if at(frames, n, 1)["hp"] < at(frames, n - 1, 1)["hp"] - 1e-4
        ]
        assert hits == exp_hits, f"{fighter} {act}: got {hits}, expected {exp_hits}"
        assert any(p(fr, 1)["state"] == 6 for fr in frames), f"{fighter} {act} missed"
        assert not any(p(fr, 1)["state"] == 9 for fr in frames), f"{fighter} {act} caused unexpected KD"

    # Real 3.8.8.6 disabled moves (Ichigo KI, Naruto KI, Uryuu W+I) and 0-dmg mobility (Sasuke W+J, Uryuu S+J).
    for fighter, cmds in [
        ("ichigo", {1: A.JUMP, 10: A.BISHA}),
        ("naruto", {1: A.JUMP, 10: A.BISHA}),
        ("uryuu", {1: A.BISHA_UP}),
        ("sasuke", {1: A.SKILL_UP}),
        ("uryuu", {1: A.SKILL_DOWN}),
    ]:
        env = make(p1=fighter, p2="naruto", gap=55, qi=300, rule_overrides={"training_mode": True})
        frames = replay(env, cmds, end=45)
        assert p(frames[-1], 1)["hp"] == p(frames[0], 1)["hp"], f"{fighter} {cmds} should deal 0 dmg"

    # Real 3.8.8.6 isBreakDef guard stamina drain: 100 stamina holds at 10 (Ichigo/Naruto S+J), <= 90 breaks.
    for fighter, brk_cmds in [
        ("ichigo", {1: A.ATTACK, 9: A.ATTACK, 18: A.SKILL_DOWN}),
        ("naruto", {1: A.RANGED, 30: A.SKILL_DOWN}),
    ]:
        env_hold = make(p1=fighter, p2="ichigo", gap=55, rule_overrides={"training_mode": True})
        f_hold = replay(env_hold, {1: A.SKILL_DOWN}, A.GUARD, end=40)
        assert min(p(fr, 1)["stamina"] for fr in f_hold) == pytest.approx(10.0, abs=0.5)
        assert not any("p2_guard_break" in fr["events"] for fr in f_hold)
        assert p(f_hold[0], 1)["hp"] - p(f_hold[-1], 1)["hp"] == pytest.approx(7.0, abs=0.1)

        # After normal blockstring chips stamina <= 90, S+J's -90 stamina drain breaks guard!
        env_brk = make(p1=fighter, p2="ichigo", gap=55, rule_overrides={"training_mode": True})
        f_brk = replay(env_brk, brk_cmds, A.GUARD, end=60)
        assert any("p2_guard_break" in fr["events"] for fr in f_brk)

    # Real 3.8.8.6 heavy slam moves (hity >= 10): Ichigo KU, Naruto KU, Uryuu KI emit heavy_slam (no bounce).
    for fighter, cmds, gap, exp_dmg in [
        ("ichigo", {1: A.JUMP, 14: A.RANGED}, 70, 120.0),
        ("naruto", {1: A.JUMP, 10: A.RANGED}, 85, 80.0),
        ("uryuu", {1: A.JUMP, 14: A.BISHA}, 75, 280.0),
    ]:
        env = make(p1=fighter, p2="ichigo", gap=gap, qi=300, rule_overrides={"training_mode": True})
        frames = replay(env, cmds, end=90)
        assert p(frames[0], 1)["hp"] - p(frames[-1], 1)["hp"] == pytest.approx(exp_dmg, abs=0.1)
        assert any("p2_heavy_slam" in fr["events"] for fr in frames), f"{fighter} heavy slam missing"
        assert not any("p2_floor_bounce" in fr["events"] for fr in frames), f"{fighter} heavy slam should not bounce"


def test_practice_dummy_live_session_enables_training_mode():
    from pathlib import Path
    from bvn_arena.dashboard_server import ArenaHubService
    svc = ArenaHubService(Path(__file__).resolve().parents[1])
    dummy_res = svc.start_play_session({"p1_fighter": "ichigo", "p2_fighter": "naruto", "p2_spec": "builtin:L0"})
    try:
        sess = svc._play_sessions[dummy_res["session_id"]]
        # Walk close to the dummy, land a jab, then wait for stun recovery.
        for _ in range(120):
            sess["env"].step(int(A.MOVE_RIGHT), int(A.NOOP))
        sess["env"].step(int(A.ATTACK), int(A.NOOP))
        for _ in range(50):
            sess["env"].step(int(A.NOOP), int(A.NOOP))
        rep = json.loads(sess["env"].export_replay_json("p1", "p2"))
        states = [fr["fighters"][1]["state"] for fr in rep["frames"]]
        assert 6 in states, "expected jab to hit practice dummy"
        start = states.index(6)
        assert next(s for s in states[start + 1:] if s != 6) == 0, "builtin:L0 should recover to Idle (training_mode)"
    finally:
        svc.stop_play_session({"session_id": dummy_res["session_id"], "discard": True})


def test_3886_exact_qi_stamina_and_guard_break_formulas(make):
    # 1. Exact 3.8.8.6 attacker & defender qi gain on BOTH clean hit and guarded block (starting from qi=0)
    qi_cases = [
        ("ichigo", A.ATTACK, 55, 6.8, 3.2),
        ("ichigo", A.SKILL_DOWN, 55, 25.0, 11.2),
        ("ichigo", A.RANGED, 80, 17.0, 9.6),
        ("naruto", A.ATTACK, 55, 3.4, 1.6),
        ("naruto", A.RANGED, 75, 11.0, 4.8),
        ("uryuu", A.ATTACK, 65, 3.0, 2.4),
        ("uryuu", A.RANGED, 80, 19.0, 11.2),
    ]
    for fighter, act, gap, exp_q1, exp_q2 in qi_cases:
        for guard_mode in (A.NOOP, A.GUARD):
            env = make(p1=fighter, p2="ichigo" if fighter != "ichigo" else "naruto",
                       gap=gap, qi=0, rule_overrides={"training_mode": True})
            frames = replay(env, {1: act}, guard_mode, end=65)
            assert p(frames[-1], 0)["qi"] == pytest.approx(exp_q1, abs=0.05), (fighter, act, guard_mode)
            assert p(frames[-1], 1)["qi"] == pytest.approx(exp_q2, abs=0.05), (fighter, act, guard_mode)

    # 2. Skill cast +5.0 qi on whiff (sasuke W+J, uryuu S+J, naruto W+J far)
    for fighter, act in [("sasuke", A.SKILL_UP), ("uryuu", A.SKILL_DOWN), ("naruto", A.SKILL_UP)]:
        env = make(p1=fighter, p2="ichigo", gap=350, qi=0, rule_overrides={"training_mode": True})
        frames = replay(env, {1: act}, end=30)
        assert p(frames[-1], 0)["qi"] == pytest.approx(5.0, abs=0.05), (fighter, act)

    # 3. Exact 3.8.8.6 dash stamina cost = 20.0 (100 -> 80), 48f delay, +1.0/f standing recovery
    env_dash = make(p1="ichigo", p2="naruto", gap=300, qi=0, rule_overrides={"training_mode": True})
    f_dash = replay(env_dash, {2: A.DASH}, end=70)
    assert min(p(fr, 0)["stamina"] for fr in f_dash) == pytest.approx(80.0, abs=0.05)
    assert p(f_dash[49], 0)["stamina"] == pytest.approx(80.0, abs=0.05)
    assert p(f_dash[51], 0)["stamina"] == pytest.approx(82.0, abs=0.05)

    # 4. Real 3.8.8.6 uryuu S+I vs full 100-stamina guard (start both at 250 qi with fixture qi_cost=250 >= 100):
    #    4x70 chip (3.5 each, -14 sp each -> 44 sp, +5.6 qi each -> +22.4) +
    #    hit 5 (270, needs 50 > 44 -> breaks! 10% dmg = 27 -> total 41.0 dmg, +20.0 cap qi -> +42.4, 96f overload pause)
    env_ug = make(
        p1="uryuu", p2="ichigo", gap=80, qi=250,
        rule_overrides={"training_mode": True},
        mod_moves=lambda mv: mv["bisha_super"].update(qi_cost=250.0),
    )
    f_ug = replay(env_ug, {1: A.BISHA_SUPER}, {n: A.GUARD for n in range(1, 70)}, end=180)
    assert p(f_ug[0], 1)["hp"] - p(f_ug[-1], 1)["hp"] == pytest.approx(41.0, abs=0.1)
    assert p(f_ug[-1], 1)["qi"] - p(f_ug[0], 1)["qi"] == pytest.approx(42.4, abs=0.1)
    assert p(f_ug[-1], 0)["qi"] == pytest.approx(0.0, abs=0.05)
    assert any("p2_guard_break" in fr["events"] for fr in f_ug)
    brk_frame = next(fr["frame"] for fr in f_ug if "p2_guard_break" in fr["events"])
    assert p(f_ug[brk_frame + 90], 1)["stamina"] == pytest.approx(0.0, abs=0.05)
    assert p(f_ug[brk_frame + 97], 1)["stamina"] == pytest.approx(0.6, abs=0.01)

    # 5. Defender qi single-hit 20.0 cap on ichigo S+I (550 dmg -> +20.0 qi, not +44.0)
    env_cap = make(
        p1="ichigo", p2="naruto", gap=80, qi=250,
        rule_overrides={"training_mode": True},
        mod_moves=lambda mv: mv["bisha_super"].update(qi_cost=250.0),
    )
    f_cap = replay(env_cap, {1: A.BISHA_SUPER}, end=60)
    assert p(f_cap[0], 1)["hp"] - p(f_cap[-1], 1)["hp"] == pytest.approx(550.0, abs=0.1)
    assert p(f_cap[-1], 1)["qi"] - p(f_cap[0], 1)["qi"] == pytest.approx(20.0, abs=0.05)
    assert p(f_cap[-1], 0)["qi"] == pytest.approx(0.0, abs=0.05)


def test_bo3_round_qi_carryover_in_tournament_and_live_play():
    from pathlib import Path
    import time
    from bvn_arena import TournamentRunner, create_baseline_bot
    from bvn_arena.dashboard_server import ArenaHubService

    # 1. TournamentRunner BO3 carries each contestant's end-of-round qi across side-swapped rounds
    runner = TournamentRunner(
        bots=[create_baseline_bot("L2"), create_baseline_bot("L3")],
        fighters=("ichigo",),
        seeds_per_pair=1,
        isolated=False,
    )
    res = runner.run()
    by_series: dict[int, list[dict]] = {}
    for m in res["matches"]:
        by_series.setdefault(m["series_id"], []).append(m)
    checked_transitions = 0
    for rounds in by_series.values():
        rounds.sort(key=lambda r: r["round_number"])
        assert rounds[0]["p1_qi_start"] == pytest.approx(0.0, abs=1e-3)
        assert rounds[0]["p2_qi_start"] == pytest.approx(0.0, abs=1e-3)
        for prev_r, next_r in zip(rounds, rounds[1:]):
            # Sides swap every round: previous P1 becomes next P2 and vice versa
            assert next_r["p1_qi_start"] == pytest.approx(prev_r["p2_qi_end"], abs=0.05)
            assert next_r["p2_qi_start"] == pytest.approx(prev_r["p1_qi_end"], abs=0.05)
            checked_transitions += 1
    assert checked_transitions >= 2

    # 2. Live human-vs-AI play session defaults to BO3 (wins_needed=2) and carries over qi into Round 2
    svc = ArenaHubService(Path(__file__).resolve().parents[1])
    dummy = svc.start_play_session({"p1_fighter": "ichigo", "p2_fighter": "naruto", "p2_spec": "builtin:L0"})
    try:
        assert dummy["wins_needed"] == 1
    finally:
        svc.stop_play_session({"session_id": dummy["session_id"], "discard": True})

    live = svc.start_play_session({
        "p1_fighter": "ichigo",
        "p2_fighter": "naruto",
        "p2_spec": "builtin:L1_SPAM_ATTACK",
        "map_id": "standard_arena",
        "seed": 7,
    })
    sid = live["session_id"]
    try:
        assert [f["qi"] for f in live["replay"]["frames"][0]["fighters"]] == [0, 0]
        assert live["wins_needed"] == 2
        assert live["round_number"] == 1
        assert live["series_score"] == [0, 0]
        sess = svc._play_sessions[sid]
        # Skip wall-clock ready gate for deterministic unit test
        sess["start_after"] = time.monotonic() - 1.0
        # Play Round 1 until KO
        r1_done_resp = None
        for step_idx in range(2500):
            act = int(A.MOVE_RIGHT if step_idx % 9 < 4 else (A.BISHA if step_idx % 9 == 4 else A.ATTACK))
            resp = svc.step_play_session({"session_id": sid, "action": act, "steps": 2})
            if resp.get("round_done"):
                r1_done_resp = resp
                break
        assert r1_done_resp is not None, "Round 1 should finish by KO"
        assert r1_done_resp["done"] is False, "BO3 must continue after Round 1"
        assert r1_done_resp["round_number"] == 2
        assert sum(r1_done_resp["series_score"]) == 1
        carry_q1, carry_q2 = r1_done_resp["carry_qi"]
        r2_f0 = r1_done_resp["next_replay"]["frames"][0]["fighters"]
        assert r2_f0[0]["hp"] == pytest.approx(2000.0, abs=0.1)
        assert r2_f0[1]["hp"] == pytest.approx(2000.0, abs=0.1)
        assert r2_f0[0]["qi"] == pytest.approx(carry_q1, abs=0.1)
        assert r2_f0[1]["qi"] == pytest.approx(carry_q2, abs=0.1)

        # Skip Round 2 transition gate and finish BO3
        sess["start_after"] = time.monotonic() - 1.0
        final_resp = None
        for round_attempt in range(2):
            for step_idx in range(2500):
                act = int(A.MOVE_RIGHT if step_idx % 9 < 4 else (A.BISHA if step_idx % 9 == 4 else A.ATTACK))
                resp = svc.step_play_session({"session_id": sid, "action": act, "steps": 2})
                if resp.get("done"):
                    final_resp = resp
                    break
                if resp.get("round_done"):
                    sess["start_after"] = time.monotonic() - 1.0
                    break
            if final_resp is not None:
                break
        assert final_resp is not None and final_resp["series_done"] is True
        assert max(final_resp["series_score"]) == 2
        assert final_resp["replay"] is not None
    finally:
        svc.stop_play_session({"session_id": sid, "discard": True})


@pytest.mark.parametrize("auto_reset", [True, False])
def test_vec_watchdog_is_per_episode(auto_reset):
    from bvn_arena.env import BvnVecEnv
    from bvn_arena.constants import RULES

    env = BvnVecEnv(num_envs=1, auto_reset=auto_reset)
    for _ in range(2):
        env.reset_all()
        for tick in range(RULES["stall_watchdog_frames"]):
            _, _, done, winner, _, _ = env.step_batch([0], [0])
            assert bool(done[0]) == (tick + 1 == RULES["stall_watchdog_frames"])
            assert winner[0] == (0 if done[0] else -1)
        assert bool(env.step_batch([0], [0])[2][0]) == (not auto_reset)


@pytest.mark.parametrize("fighter", ROSTER)
@pytest.mark.parametrize("seat", [0, 1])
def test_bot_mask_reaches_entire_move_table(make, fighter, seat):
    env = make(p1=fighter, p2=fighter, gap=52, qi=300)
    table = json.loads((default_data_dir() / "fighters" / f"{fighter}.json").read_text(encoding="utf8"))["moves"]
    seen = set()

    def play(actions):
        env.reset()
        for act in actions:
            assert env.action_masks()[seat][act], (fighter, seat, actions, act)
            env.step(*((act, 0) if seat == 0 else (0, act)))
            name = json.loads(env.current_snapshot_json())["fighters"][seat]["current_move_name"]
            if name:
                seen.add(name)

    disabled = {"ichigo": {"air_bisha"}, "naruto": {"air_bisha"},
                "uryuu": {"bisha_up"}, "sasuke": set()}[fighter]
    assert {k for k, v in table.items() if not v.get("enabled", True)} == disabled
    for act in [*range(7, 17), 20]:
        if act == 15 and "bisha_up" in disabled:
            env.reset()
            assert not env.action_masks()[seat][act]
        else:
            play([act])
    for act in (7, 10, 14):
        if act == 14 and "air_bisha" in disabled:
            play([3])
            assert not env.action_masks()[seat][act]
        else:
            play([3, act])
    combo = {"ichigo": [1, 8, 17], "naruto": [1, 8, 16, 26],
             "sasuke": [1, 7, 14, 23], "uryuu": [1, 10, 24]}[fighter]
    play([7 if t in combo else 0 for t in range(1, combo[-1] + 1)])
    if fighter == "sasuke":
        play([11, 0, 0, 0, 11])
    assert seen == set(table) - disabled


@pytest.mark.parametrize("fighter,damage,gaps", [
    ("ichigo", [150], []), ("naruto", [20]*6, [8]*5),
    ("sasuke", [150], []), ("uryuu", [20,150], [26]),
])
def test_v5_throw_skill_native_hit_sequence(make, fighter, damage, gaps):
    frames = replay(make(p1=fighter, gap=46), {1:A.THROW_SKILL}, A.GUARD, end=120)
    hits = [(n, at(frames,n-1,1)["hp"]-at(frames,n,1)["hp"])
            for n in range(1,len(frames)) if at(frames,n-1,1)["hp"]>at(frames,n,1)["hp"]]
    assert [d for _,d in hits] == damage
    assert [b[0]-a[0] for a,b in zip(hits,hits[1:])] == gaps


@pytest.mark.parametrize("fighter,restores", [("naruto",True),("sasuke",True),("ichigo",False),("uryuu",False)])
def test_v5_escape_resource_and_refund(make, fighter, restores):
    frames = replay(make(p2=fighter,qi=100), {1:A.ATTACK}, {12:A.ESCAPE}, end=14)
    pre, post = at(frames,11,1), at(frames,12,1)
    assert post["qi"] == pytest.approx(pre["qi"] - 100)
    assert post["stamina"] == (100 if restores else 0)
    assert post["hp"] == (at(frames,0,1)["hp"] if restores else pre["hp"])
    assert post["escape_cd"] == 0


@pytest.mark.parametrize("case,action,axis", [
    ("std_dash0", A.DASH, "x"), ("std_rise", A.GHOST_RISE, "y"),
    ("std_g100", A.GHOST_DOWN, "x"),
])
def test_ichigo_measured_motion_at_each_sample(make, case, action, axis):
    import gzip
    from pathlib import Path
    from zipfile import ZipFile

    root = Path(__file__).resolve().parents[1]
    with ZipFile(root / "audit/native3886-20261227/observations.zip") as archive:
        trace = json.loads(gzip.decompress(archive.read(f"cases/{case}.json.gz")))
    assert trace["ready"]["p1"] == "ichigo"
    samples = trace["samples"]
    start = next(i for i, sample in enumerate(samples) if not sample["p1"]["allowHit"])
    assert start == 2
    # Match the cast frame, not the original keyboard callback latency.
    # Wide spacing excludes the arena's separate body pushout rules.
    window = samples[start:55]
    frames = replay(make(center=800, gap=500), {1: action}, end=len(window))
    sign = 1 if axis == "x" else -1
    for offset, sample in enumerate(window, 1):
        expected = sign * (sample["p1"][axis] - samples[start]["p1"][axis])
        assert at(frames, offset)[axis] - at(frames, 0)[axis] == pytest.approx(expected, abs=0.11)
        assert (at(frames, offset)["invuln_frames"] > 0) == (not sample["p1"]["allowHit"])


def test_simultaneous_sasuke_super_defers_both_costs_before_meter_gains():
    env = BvnDualEnv("sasuke", "sasuke", seed=12, map_id="standard_arena", mirror_p2=True)
    env.reset(12, 300, 300)
    for n in range(20):
        action = A.BISHA_SUPER if n == 0 else A.NOOP
        left, right, *_ = env.step(action, action)
        np.testing.assert_allclose(left, right, atol=1e-5)
    stats = env.stats()
    assert stats["p1_hp"] == stats["p2_hp"] == 1960
    assert stats["p1_qi"] == stats["p2_qi"] == pytest.approx(3.2)


def test_mirrored_platform_edge_after_fractional_movement():
    import random
    rng = random.Random(42)
    env = BvnDualEnv("naruto", "naruto", seed=42, map_id="shumatsu_no_tani", mirror_p2=True)
    env.reset(42, 300, 300)
    for n in range(753):
        masks = env.action_masks()
        np.testing.assert_array_equal(*masks)
        choices = np.flatnonzero(masks[0]).tolist()
        if 2 in choices:
            choices.extend([2] * 10)
        action = rng.choice(choices)
        left, right, *_ = env.step(action, action)
        np.testing.assert_allclose(left, right, atol=1e-4)
        if n == 751:
            assert left[OBS_INDEX["self_on_ground"]] == 1
        if n == 752:
            assert left[OBS_INDEX["self_on_ground"]] == 0
