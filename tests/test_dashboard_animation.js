// Exercises the actual dashboard animation-selection code, with no third-party media.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const root = path.resolve(__dirname, "..");
const script = fs.readFileSync(path.join(root, "viewer/dashboard.html"), "utf8")
  .match(/<script>([\s\S]+?)<\/script>/)[1];
// Parse the whole embedded script to catch JS syntax errors, without starting its DOM/audio.
new vm.Script(script);
const standalone = fs.readFileSync(path.join(root, "viewer/index.html"), "utf8");
function actionNames(source) {
  return JSON.parse(source.match(/const ACTION_NAMES = (\[[^;]+\]);/)[1]);
}
assert.deepEqual(actionNames(standalone), actionNames(script));
assert.equal(actionNames(script).length, 21);
const actionLabel = standalone.match(/const actName = ([^;]+);/)[1];
for (const [ruleset_id, last_action, expected] of [
  ["sports_v2", 17, "GHOST (legacy)"], ["sports_v5", 17, "GHOST_RISE"],
  ["sports_v5", 20, "THROW_SKILL"],
]) {
  const ctx = {replay: {ruleset_id}, f: {last_action}, ACTION_NAMES: actionNames(script)};
  assert.equal(vm.runInNewContext(actionLabel, ctx), expected);
}

// Use the production keyboard decoder without the browser timer. Each request
// contains two simulation frames, and taps can be shorter than the request.
const keyboard = vm.createContext({});
vm.runInContext(script.slice(script.indexOf("const liveKeys = new Set();"),
                            script.indexOf("function stopLiveDuelUI(")) +
                "\nthis.release = code => liveKeys.delete(code);", keyboard);
function chord(keys, fighter = {}, target = undefined) {
  keyboard.clearLiveKeys();
  for (const code of keys) keyboard.pressLiveKey(code);
  return Array.from(keyboard.readHumanActions(fighter, target));
}
for (const [combo, action] of Object.entries({
  A:1, D:2, W:0, S:5, K:3, SK:4, L:6, J:7, SJ:8, WJ:9,
  U:10, SU:11, WU:12, ADJ:7, ADU:10, I:14, WI:15, SI:16,
  P:18, O:0, H:0, ADSJ:8, ADWJ:9,
})) {
  assert.equal(chord([...combo].map(c => "Key" + c))[0], action, combo);
}
assert.deepEqual(chord(["Space"]), [0,0]);
assert.deepEqual(chord(["KeyK"]), [3,0]);
assert.deepEqual(Array.from(keyboard.readHumanActions()), [0,0]);
assert.deepEqual(chord(["KeyS","KeyK"], {state:4}), [4,4]);
// Atomic requests: bare L never turns into a ghost, even during contact.
assert.deepEqual(chord(["KeyL"], {state:5,can_ghost_step:true}),[6,0]);
assert.deepEqual(chord(["KeyL","KeyW"], {state:0,can_ghost_step:true}),[17,0]);
assert.deepEqual(chord(["KeyS","KeyL"], {state:4}),[19,5]);
assert.deepEqual(chord(["KeyS","KeyL"], {state:7}),[6,6]); // defensive dash on release, not ghost
assert.deepEqual(chord(["KeyS","KeyW","KeyL"]),[5,5]);     // conflicting directions
keyboard.clearLiveKeys(); keyboard.pressLiveKey("KeyL"); keyboard.release("KeyL"); keyboard.pressLiveKey("KeyW");
assert.deepEqual(Array.from(keyboard.readHumanActions({can_ghost_step:true})),[6,0]);
assert.deepEqual(chord(["Numpad3"], {can_ghost_step:true,last_action:3}),[6,0]);
for (const can of [true,false]) {
  const f={state:5,cast_id:1,state_frame:2,can_ghost_step:can};
  assert.deepEqual(chord(["KeyW","KeyL"], f),[17,0]);
  assert.deepEqual(chord(["KeyS","KeyL"], f),[19,5]);
  // No input from the past is resurrected when a hit is confirmed later.
  assert.deepEqual(Array.from(keyboard.readHumanActions({...f,can_ghost_step:true})),[5,5]);
}
for (const [dir,aim] of [["KeyW",3],["ArrowDown",4]]) {
  for (const name of ["air_attack","air_ranged","air_bisha"]) {
    const f = {roster_index:3,state:5,current_move_name:name,move_remaining_frames:12};
    assert.deepEqual(chord([dir], f), [aim,aim]);
    assert.deepEqual(chord([dir], {...f,move_remaining_frames:1}), [aim,dir==="KeyW"?0:5]);
  }
}
const p1 = {on_ground:true, state:0, x:50, y:0, facing:1, hurtbox:{x1:26,x2:74}};
const p2 = {...p1,x:97,facing:-1,hurtbox:{x1:75,x2:119}};
for (const [key, fallback] of [["KeyJ",7], ["KeyU",10]]) {
  assert.equal(chord(["KeyD",key],p1,p2)[0],key==="KeyJ" ? 13 : 20);
  assert.equal(chord(["KeyA",key],p2,p1)[0],key==="KeyJ" ? 13 : 20);
  assert.equal(chord([key],p1,p2)[0],fallback);
  for (const overrides of [{y:1},{invuln_frames:1},{state:6},{state:9},{state:10},{on_ground:false},{hurtbox:{x1:76,x2:120}}]) {
    assert.equal(chord(["KeyD",key],p1,{...p2,...overrides})[0],fallback);
  }
  assert.equal(chord(["KeyD",key],{...p1,facing:-1},p2)[0],fallback);
}
assert.equal(chord(["KeyD","KeyW","KeyJ"],p1,p2)[0],9);
for (const [key, air, cancel] of [["KeyJ",7,9],["KeyU",10,12],["KeyI",14,15]]) {
  assert.equal(chord(["KeyW",key],{state:2,on_ground:false})[0],air);
  assert.equal(chord(["KeyW",key],{state:5,on_ground:false})[0],cancel);
}
assert.equal(chord(["KeyS","KeyK"],{state:2,on_ground:false})[0],3);
assert.deepEqual(chord(["KeyW","KeyL"], {can_ghost_step:true}), [17,0]);
assert.deepEqual(chord(["KeyS","KeyL"], {can_ghost_step:true}), [19,5]);
assert.deepEqual(chord(["ArrowDown","Numpad2"]), [4,5]);
assert.deepEqual(chord(["NumpadAdd"]), [18,0]);
keyboard.clearLiveKeys();
for (const code of ["KeyW","KeyJ"]) keyboard.pressLiveKey(code);
for (const code of ["KeyJ","KeyW"]) keyboard.release(code);
assert.deepEqual(Array.from(keyboard.readHumanActions()), [9,0]);
assert.deepEqual(Array.from(keyboard.readHumanActions()), [0,0]);
// Lightweight 5-6 frame combo buffer replays late-recovery offensive taps until cast_id advances.
keyboard.clearLiveKeys();
keyboard.pressLiveKey("KeyI"); keyboard.release("KeyI");
assert.deepEqual(Array.from(keyboard.readHumanActions({state:5,cast_id:4,move_remaining_frames:4})), [14,14]);
assert.deepEqual(Array.from(keyboard.readHumanActions({state:5,cast_id:4,move_remaining_frames:2})), [14,14]);
assert.deepEqual(Array.from(keyboard.readHumanActions({state:0,cast_id:4,move_remaining_frames:0})), [14,0]);
assert.deepEqual(Array.from(keyboard.readHumanActions({state:0,cast_id:4,move_remaining_frames:0})), [0,0]);
// Once the engine starts the buffered move (cast_id increments), buffer cancels cleanly with zero double-fire.
keyboard.clearLiveKeys();
keyboard.pressLiveKey("KeyU"); keyboard.release("KeyU");
assert.deepEqual(Array.from(keyboard.readHumanActions({state:5,cast_id:7,move_remaining_frames:5})), [10,10]);
assert.deepEqual(Array.from(keyboard.readHumanActions({state:5,cast_id:8,move_remaining_frames:24})), [0,0]);
console.log("Keyboard checks passed: movement, taps, chords, guard release, combo buffer and ghost cancels.");
const begin = script.indexOf("const MOVE_TOTAL_FRAMES = {");
const end = script.indexOf("const BISHA_CALLOUTS = {", begin);
const fnBegin = script.indexOf("function pickAnimAndFrame(");
const fnEnd = script.indexOf("function drawFighterSprite(", fnBegin);
assert(begin >= 0 && end > begin && fnBegin >= 0 && fnEnd > fnBegin);

const frames = ["idle", "first", "blade start", "blade mid", "blade end",
  "air", "fireball", "counter", "super", "dedicated fourth"];
const bvnAssets = { fighters: { test: {
  frames,
  anims: {
    idle: [0], attack_1: [1], attack_3: [2, 3, 4], attack_air: [5],
    skill_ranged: [6], skill_special: [7], bisha: [8],
  },
}}};
const context = vm.createContext({ bvnAssets });
vm.runInContext(script.slice(begin,end) + script.slice(fnBegin,fnEnd), context);
let checks = 0;
function check(move, expected, stateFrame=10, remaining=15, fighterId="test") {
  const f = {state:5, current_move_name:move, state_frame:stateFrame};
  if (remaining !== null) f.move_remaining_frames = remaining;
  assert.equal(context.pickAnimAndFrame(f,{fighter_id:fighterId},60,false), expected,move);
  checks++;
}
check("z_attack_4","blade mid");
check("z_attack_4","blade end",24,1);
check("air_attack","air");
check("ranged","fireball");
check("air_ranged","fireball");
check("skill_special_down","counter");
check("skill_special_up","counter");
check("counter_chidori","counter");
check("air_bisha","super");
check("attack_1","first");
check("z_attack_4","blade mid",10,null);
bvnAssets.fighters.test.anims.z_attack_4 = [9];
check("z_attack_4","dedicated fourth");
check("attack_1",null,10,15,"missing");
assert.equal(context.pickAnimAndFrame({state:0,state_frame:1},{fighter_id:"test"},60,false),"idle");
checks++;

// Existing local atlas metadata may be checked if available; no media is read or copied.
for (const [fid, move, alias] of [["sasuke","z_attack_4","attack_3"],["uryuu","air_attack","attack_air"]]) {
  const filename = path.join(root,"viewer/assets/fighters",fid+".json");
  if (!fs.existsSync(filename)) continue;
  const atlas = JSON.parse(fs.readFileSync(filename,"utf8"));
  bvnAssets.fighters[fid] = atlas;
  const f = {state:5,current_move_name:move,state_frame:0,move_remaining_frames:25};
  const seq = atlas.anims[move]?.length ? atlas.anims[move] : atlas.anims[alias];
  assert(seq?.length,"missing local attack animation "+fid);
  assert.deepEqual(context.pickAnimAndFrame(f,{fighter_id:fid},0,false),atlas.frames[seq[0]]);
  checks++;
}
console.log("Dashboard animation checks passed: "+checks+" (source-only assertions plus optional local metadata).");
