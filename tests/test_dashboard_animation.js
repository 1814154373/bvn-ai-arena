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
