"""Post-game measurements only. Never fed into the controller."""
from collections import Counter


def measure(frames, stats, side, inputs):
    own, enemy = f"p{side+1}_", f"p{2-side}_"
    prev = frames[0]["fighters"][side]
    row = Counter(games=1, frames=len(frames)-1, blocks=stats[own+"blocks"],
                  hit=stats[enemy+"hits_landed"], initial=prev["qi"], peak=prev["qi"],
                  spent=0., gained=0., shots=0, slipped=0, guard=0, wake=0,
                  wake_hit=0, reply=0, overload=0, breaks=0)
    seen, passed, positions = set(), set(), {}
    moves, actions = Counter(), Counter()
    wake_until = reply_until = -1
    for i, frame in enumerate(frames[1:], 1):
        f = frame["fighters"][side]
        actions[inputs[i-1][side]] += 1  # P2 frame.last_action is already mirrored
        row["guard"] += f["state"] == 4
        row["breaks"] += f["state"] == 8 and prev["state"] != 8
        row["overload"] += int(f["stamina_overload"])
        row["peak"] = max(row["peak"], f["qi"])
        change = f["qi"] - prev["qi"]
        row["spent"] += max(-change,0)
        row["gained"] += max(change,0)
        key = (f["cast_id"], f["current_move_name"])
        if key[1] and key not in seen:
            moves[key[1]] += 1
            seen.add(key)
        if prev["state"] == 9 and f["state"] != 9:
            row["wake"] += 1
            wake_until = i+29
        if own+"block" in frame["events"]:
            reply_until = i+30
        if i <= wake_until and own+"hit" in frame["events"]:
            row["wake_hit"] += 1
            wake_until = -1
        if i <= reply_until and enemy+"hit" in frame["events"]:
            row["reply"] += 1
            reply_until = -1
        for shot in frame["projectiles"]:
            if shot["owner"] == side:
                continue
            k = shot["id"]
            dx = (shot["x"]-f["x"]) * shot["vx"]
            if positions.get(k,0) < 0 <= dx and k not in passed:
                passed.add(k)
                if (not f["on_ground"] or f["invuln_frames"]>0) and f["hp"] >= prev["hp"]:
                    row["slipped"] += 1
            positions[k] = dx
        prev = f
    row["shots"] = len(positions)
    return dict(stats=dict(row), moves=dict(moves), inputs=dict(actions))
