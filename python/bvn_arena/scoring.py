"""Bradley-Terry ratings with fixed anchors, block-bootstrap 95% CIs, statistical ties,
subset filtering/rescoring, 4x4 fighter matchup heatmaps, and AI tactical profiles.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Sequence

from .constants import ROSTER

SCALE = 400.0 / math.log(10.0)


def _tally_by_stratum(
    rows: Sequence[dict[str, Any]],
) -> dict[Any, dict[tuple[str, str], list[float]]]:
    by_stratum: dict[Any, dict[tuple[str, str], list[float]]] = defaultdict(
        lambda: defaultdict(lambda: [0.0, 0.0])
    )
    for r in rows:
        a = str(r["a"])
        b = str(r["b"])
        s = float(r["score"])
        if a == b:
            continue
        if a > b:
            a, b, s = b, a, 1.0 - s
        cell = by_stratum[r.get("stratum", 0)][(a, b)]
        cell[0] += 1.0
        cell[1] += s
    return by_stratum


def _merge_strata(
    by_stratum: dict[Any, dict[tuple[str, str], list[float]]],
    keys: Sequence[Any],
) -> dict[tuple[str, str], list[float]]:
    total: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for k in keys:
        for pair, (g, w) in by_stratum[k].items():
            cell = total[pair]
            cell[0] += g
            cell[1] += w
    return total


def _connected_components(
    games: dict[tuple[str, str], tuple[float, float]],
    active: list[str],
) -> list[list[str]]:
    parent = {n: n for n in active}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in games:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    groups: dict[str, list[str]] = defaultdict(list)
    for n in active:
        groups[find(n)].append(n)
    return list(groups.values())


def fit_bradley_terry(
    pairs: dict[tuple[str, str], Sequence[float]],
    names: Sequence[str],
    *,
    anchor: str | None = None,
    base_elo: float = 1500.0,
    virtual: float = 1.0,
    start: dict[str, float] | None = None,
    tol: float = 1e-8,
    max_iter: int = 20000,
) -> dict[str, float | None]:
    """Order-invariant Bradley-Terry MLE fit with virtual draw regularization.

    - When `anchor` is given and present in the active graph, ratings are anchored so
      `anchor = 0.0` (400 points = 10:1 expected win ratio).
    - When `anchor is None`, active ratings are mean-centered around `base_elo` (1500.0).
    """
    games: dict[tuple[str, str], tuple[float, float]] = {}
    for (a, b), gw in pairs.items():
        g, w = float(gw[0]), float(gw[1])
        if g > 0.0 and a != b:
            games[(a, b)] = (g + virtual, w + virtual * 0.5)

    active = sorted({n for pair in games for n in pair})
    out: dict[str, float | None] = {n: None for n in names}
    if not active:
        return out

    # Solve each connected component independently so arbitrary bot filtering never crashes
    log_strength: dict[str, float] = {}
    for comp in _connected_components(games, active):
        comp_set = set(comp)
        wins = dict.fromkeys(comp, 0.0)
        edges: list[tuple[str, str, float]] = []
        for (a, b), (g, w) in games.items():
            if a in comp_set and b in comp_set:
                wins[a] += w
                wins[b] += g - w
                edges.append((a, b, g))
        p = {n: math.exp((start or {}).get(n, 0.0)) for n in comp}
        for _ in range(max_iter):
            denom = dict.fromkeys(comp, 0.0)
            for a, b, g in edges:
                v = g / (p[a] + p[b])
                denom[a] += v
                denom[b] += v
            nxt = {n: wins[n] / max(denom[n], 1e-12) for n in comp}
            mean_log = sum(math.log(max(v, 1e-12)) for v in nxt.values()) / len(comp)
            scale = math.exp(-mean_log)
            delta = 0.0
            for n in comp:
                nxt[n] *= scale
                delta = max(delta, abs(math.log(max(nxt[n], 1e-12) / max(p[n], 1e-12))))
            p = nxt
            if delta < tol:
                break
        for n in comp:
            log_strength[n] = math.log(max(p[n], 1e-12))

    if anchor is not None and anchor in log_strength:
        origin = log_strength[anchor]
        for n in active:
            out[n] = SCALE * (log_strength[n] - origin)
    else:
        mean_all = sum(log_strength[n] for n in active) / len(active)
        for n in active:
            out[n] = base_elo + SCALE * (log_strength[n] - mean_all)
    return out


def compute_bt_with_ci(
    rows: Sequence[dict[str, Any]],
    names: Sequence[str],
    *,
    anchor: str | None = None,
    base_elo: float = 1500.0,
    bootstrap: int = 400,
    seed: int = 0,
    virtual: float = 1.0,
) -> dict[str, Any]:
    """Fit BT ratings, block-bootstrap 95% CIs, adjacent pairwise diff CIs, and statistical tie groups."""
    by_stratum = _tally_by_stratum(rows)
    strata_keys = sorted(by_stratum.keys(), key=lambda x: str(x))

    # If all records landed in a single stratum, fall back to per-record blocks so CI is still informative
    if len(strata_keys) < 2 and len(rows) >= 4:
        split_rows = [dict(r, stratum=idx) for idx, r in enumerate(rows)]
        by_stratum = _tally_by_stratum(split_rows)
        strata_keys = sorted(by_stratum.keys())

    point = fit_bradley_terry(
        _merge_strata(by_stratum, strata_keys),
        names,
        anchor=anchor,
        base_elo=base_elo,
        virtual=virtual,
    )
    active_sorted = sorted(
        [n for n in names if point.get(n) is not None],
        key=lambda n: (-float(point[n]), n),
    )
    adj_pairs = [(active_sorted[i], active_sorted[i + 1]) for i in range(max(0, len(active_sorted) - 1))]

    origin_offset = 0.0 if (anchor is not None and anchor in active_sorted) else base_elo
    start = {
        n: (float(point[n]) - origin_offset) / SCALE
        for n in active_sorted
    }

    # Group strata by leading layer (e.g. map_id) for stratified resampling when strata are tuples
    layer_groups: dict[Any, list[Any]] = defaultdict(list)
    for k in strata_keys:
        layer = k[0] if isinstance(k, tuple) and len(k) >= 2 else None
        layer_groups[layer].append(k)

    rng = random.Random(seed)
    samples: dict[Any, list[float]] = defaultdict(list)
    done_boot = 0
    n_boot = bootstrap if len(strata_keys) >= 2 else 0
    for _ in range(n_boot):
        picked: list[Any] = []
        for group in layer_groups.values():
            picked.extend(rng.choices(group, k=len(group)))
        est = fit_bradley_terry(
            _merge_strata(by_stratum, picked),
            names,
            anchor=anchor,
            base_elo=base_elo,
            virtual=virtual,
            start=start,
            tol=1e-6,
            max_iter=2000,
        )
        if anchor is not None and est.get(anchor) is None:
            continue
        done_boot += 1
        for n in active_sorted:
            if est.get(n) is not None:
                samples[n].append(float(est[n]))
        for a, b in adj_pairs:
            if est.get(a) is not None and est.get(b) is not None:
                samples[(a, b)].append(float(est[a]) - float(est[b]))

    def ci_bounds(key: Any, val: float) -> tuple[float | None, float | None]:
        arr = sorted(samples.get(key, ()))
        if len(arr) < 20:
            return None, None
        lo = arr[int(0.025 * (len(arr) - 1))]
        hi = arr[int(math.ceil(0.975 * (len(arr) - 1)))]
        return round(min(lo, val), 1), round(max(hi, val), 1)

    ratings_out: dict[str, dict[str, float | None]] = {}
    for n in names:
        v = point.get(n)
        if v is None:
            ratings_out[n] = {"rating": None, "low": None, "high": None}
        else:
            rv = round(float(v), 1)
            lo, hi = ci_bounds(n, rv)
            ratings_out[n] = {"rating": rv, "low": lo, "high": hi}

    diffs_out: dict[tuple[str, str], dict[str, float | None]] = {}
    for a, b in adj_pairs:
        d = round(float(point[a]) - float(point[b]), 1)
        lo, hi = ci_bounds((a, b), d)
        diffs_out[(a, b)] = {"diff": d, "low": lo, "high": hi}

    # Statistical tie grouping via direct adjacent-difference 95% CI (meow-ai-arena methodology)
    tie_groups: list[list[str]] = []
    for n in active_sorted:
        if tie_groups:
            prev = tie_groups[-1][-1]
            diff_info = diffs_out.get((prev, n))
            if diff_info and diff_info["low"] is not None and diff_info["low"] <= 0.0:
                tie_groups[-1].append(n)
                continue
        tie_groups.append([n])

    stat_rank_map: dict[str, int] = {}
    tie_group_map: dict[str, int] = {}
    cursor = 1
    for g_idx, group in enumerate(tie_groups, start=1):
        for n in group:
            stat_rank_map[n] = cursor
            tie_group_map[n] = g_idx
        cursor += len(group)

    return {
        "ratings": ratings_out,
        "diffs": {f"{a}__vs__{b}": v for (a, b), v in diffs_out.items()},
        "tie_groups": tie_groups,
        "stat_rank": stat_rank_map,
        "tie_group_id": tie_group_map,
        "bootstrap_samples": done_boot,
        "anchor": anchor if (anchor in active_sorted) else None,
    }


def compute_4x4_fighter_matrix(
    matches: Sequence[dict[str, Any]],
    fighters: Sequence[str] = ROSTER,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute fighter-vs-fighter round win-rate matrix across all decided matches."""
    counts: dict[str, dict[str, list[int]]] = {
        f1: {f2: [0, 0, 0] for f2 in fighters} for f1 in fighters
    }
    for m in matches:
        w = int(m.get("winner", 0))
        reason = str(m.get("finish_reason", ""))
        if w not in (1, 2) and reason != "double_ko":
            continue
        f1 = str(m.get("p1_fighter", ""))
        f2 = str(m.get("p2_fighter", ""))
        if f1 not in counts or f2 not in counts:
            continue
        if w == 1:
            counts[f1][f2][0] += 1
            counts[f2][f1][1] += 1
        elif w == 2:
            counts[f1][f2][1] += 1
            counts[f2][f1][0] += 1
        else:
            counts[f1][f2][2] += 1
            counts[f2][f1][2] += 1

    out: dict[str, dict[str, dict[str, Any]]] = {}
    for f1 in fighters:
        out[f1] = {}
        for f2 in fighters:
            wins, losses, draws = counts[f1][f2]
            games = wins + losses + draws
            rate = round((wins + 0.5 * draws) / games * 100.0, 1) if games > 0 else None
            out[f1][f2] = {
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "games": games,
                "score_rate": rate,
            }
    return out


def compute_tactical_profiles(
    matches: Sequence[dict[str, Any]],
    bot_names: Sequence[str],
) -> dict[str, dict[str, float]]:
    """Compute per-bot tactical profile stats (raw per-round averages + 0..100 normalized axes)."""
    agg: dict[str, dict[str, float]] = {
        b: {
            "rounds": 0.0,
            "damage": 0.0,
            "max_combo_sum": 0.0,
            "blocks": 0.0,
            "ghost_steps": 0.0,
            "escapes": 0.0,
            "counters": 0.0,
            "guard_breaks": 0.0,
            "ko_kills": 0.0,
        }
        for b in bot_names
    }
    for m in matches:
        for side in (1, 2):
            b = str(m.get(f"p{side}_bot", ""))
            if b not in agg:
                continue
            d = agg[b]
            d["rounds"] += 1.0
            d["damage"] += float(m.get(f"p{side}_damage_dealt", 0.0))
            d["max_combo_sum"] += float(m.get(f"p{side}_max_combo", 0))
            d["blocks"] += float(m.get(f"p{side}_blocks", 0))
            d["ghost_steps"] += float(m.get(f"p{side}_ghost_steps", 0))
            d["escapes"] += float(m.get(f"p{side}_escapes", 0))
            d["counters"] += float(m.get(f"p{side}_counters", 0))
            d["guard_breaks"] += float(m.get(f"p{side}_guard_breaks", 0))
            if bool(m.get(f"p{side}_ko_kill", False)):
                d["ko_kills"] += 1.0

    raw: dict[str, dict[str, float]] = {}
    for b in bot_names:
        d = agg[b]
        r = max(1.0, d["rounds"])
        raw[b] = {
            "avg_damage": round(d["damage"] / r, 1),
            "avg_combo": round(d["max_combo_sum"] / r, 2),
            "blocks_per_round": round(d["blocks"] / r, 2),
            "ghost_per_round": round(d["ghost_steps"] / r, 2),
            "escapes_per_round": round(d["escapes"] / r, 2),
            "counters_per_round": round(d["counters"] / r, 2),
            "guard_breaks_per_round": round(d["guard_breaks"] / r, 2),
            "ko_rate": round(d["ko_kills"] / r * 100.0, 1),
        }

    # Normalize 5 axes to 0..100 across active bots for crisp chart comparison
    axes = (
        ("offense", "avg_damage"),
        ("combo", "avg_combo"),
        ("defense", "blocks_per_round"),
        ("mobility", "ghost_per_round"),
        ("survival", "escapes_per_round"),
    )
    maxima = {
        axis: max([raw[b][field] for b in bot_names] + [1e-6])
        for axis, field in axes
    }
    for b in bot_names:
        for axis, field in axes:
            raw[b][f"norm_{axis}"] = round(min(100.0, raw[b][field] / maxima[axis] * 100.0), 1)
    return raw


STRONG = "strong_rl_benchmark"


def rank_final_elo(rows, series):
    """Replay a stable mixed schedule so execution order and worker count do not affect Elo."""
    import random
    ratings = {row["bot"]: 0.0 for row in rows}
    if STRONG not in ratings:
        raise ValueError("总榜必须保留强基准")
    # Resume may allocate new series IDs. Fixture identity remains stable.
    games = sorted(series, key=lambda g: tuple(g.get(k, "") for k in
                   ("map_id", "seed", "p1_bot", "p2_bot", "p1_fighter", "p2_fighter")))
    random.Random(42).shuffle(games)
    edges = {name: set() for name in ratings}
    for game in games:
        if game["winner"] not in (1, 2):
            continue
        a, b = game["p1_bot"], game["p2_bot"]
        edges[a].add(b)
        edges[b].add(a)
        expected = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))
        delta = 16 * (float(game["winner"] == 1) - expected)
        ratings[a] += delta
        ratings[b] -= delta
    connected, pending = {STRONG}, [STRONG]
    while pending:
        for name in edges[pending.pop()] - connected:
            connected.add(name)
            pending.append(name)
    for row in rows:
        bot = row["bot"]
        row["elo"] = round(ratings[bot] - ratings[STRONG], 1) if bot in connected else None
        row["elo_anchor"] = STRONG
    rows.sort(key=lambda r: (r["elo"] is None, -(r["elo"] or 0), r["bot"]))
    for i, row in enumerate(rows):
        row["rank"] = (None if row["elo"] is None or not edges[STRONG] else
                       rows[i-1]["rank"] if i and rows[i-1]["elo"] == row["elo"] else i+1)


def rank_leaderboard(rows: list[dict[str, Any]]) -> None:
    """Rank all scheduled results. An unresolved BO3 cannot erase a loss from the denominator."""
    def key(row):
        return (-row["score_rate"], row.get("unresolved_series", 0), -row["bt_elo"])

    rows.sort(key=lambda row: (*key(row), row["bot"]))
    for i, row in enumerate(rows):
        row["rank"] = rows[i-1]["rank"] if i and key(row) == key(rows[i-1]) else i + 1


def rescore_tournament_payload(
    raw: dict[str, Any],
    *,
    include_bots: Sequence[str] | None = None,
    exclude_bots: Sequence[str] | None = None,
    anchor: str | None = None,
    bootstrap: int = 400,
    seed: int = 0,
) -> dict[str, Any]:
    """Filter a tournament archive to any bot subset and recompute full rankings, BT-Elo + 95% CI,
    statistical tie groups, H2H matrix, 4x4 fighter matchup heatmap, and tactical profiles.
    """
    orig_lb = raw.get("leaderboard", [])
    all_bots = [str(r["bot"]) for r in orig_lb]
    if not all_bots:
        seen: set[str] = set()
        for m in raw.get("matches", []):
            for k in ("p1_bot", "p2_bot"):
                b = str(m.get(k, ""))
                if b and b not in seen:
                    seen.add(b)
                    all_bots.append(b)

    include_set = set(include_bots) if include_bots else set(all_bots)
    exclude_set = set(exclude_bots) if exclude_bots else set()
    kept_bots = [b for b in all_bots if b in include_set and b not in exclude_set]
    kept_set = set(kept_bots)

    orig_matches = raw.get("matches", [])
    filtered_matches = [
        m
        for m in orig_matches
        if str(m.get("p1_bot", "")) in kept_set and str(m.get("p2_bot", "")) in kept_set
    ]
    if raw.get("rating_system") == "elo":
        anchor = STRONG
    orig_series = raw.get("series")
    has_series = isinstance(orig_series, list)
    filtered_series = (
        [
            s
            for s in orig_series
            if str(s.get("p1_bot", "")) in kept_set and str(s.get("p2_bot", "")) in kept_set
        ]
        if has_series
        else []
    )

    fighters = tuple(raw.get("fighters") or ROSTER)

    # Build BT rows stratified by (map_id, seed)
    bt_rows: list[dict[str, Any]] = []
    if has_series:
        series_map_lookup: dict[int, str] = {}
        for m in filtered_matches:
            sid = m.get("series_id")
            if sid is not None and sid not in series_map_lookup:
                series_map_lookup[int(sid)] = str(m.get("map_id") or "standard_arena")
        for s in filtered_series:
            w = int(s.get("winner", 0))
            if w not in (1, 2):
                continue
            sid = s.get("series_id")
            mid = str(s.get("map_id") or series_map_lookup.get(int(sid), "standard_arena") if sid is not None else "standard_arena")
            bt_rows.append(
                {
                    "stratum": (mid, int(s.get("seed", 0))),
                    "a": str(s["p1_bot"]),
                    "b": str(s["p2_bot"]),
                    "score": 1.0 if w == 1 else 0.0,
                }
            )
    else:
        for m in filtered_matches:
            w = int(m.get("winner", 0))
            reason = str(m.get("finish_reason", ""))
            if w not in (1, 2) and reason != "double_ko":
                continue
            bt_rows.append(
                {
                    "stratum": (str(m.get("map_id") or "standard_arena"), int(m.get("seed", 0))),
                    "a": str(m["p1_bot"]),
                    "b": str(m["p2_bot"]),
                    "score": 1.0 if w == 1 else (0.0 if w == 2 else 0.5),
                }
            )

    bt_res = compute_bt_with_ci(
        bt_rows,
        kept_bots,
        anchor=anchor,
        base_elo=1500.0,
        bootstrap=bootstrap,
        seed=seed,
    )

    # Also compute anchored ratings relative to COM_VeryHard (or COM_Hell) if present and no explicit anchor was set
    auto_anchor = anchor
    if auto_anchor is None:
        for cand in ("COM_VeryHard", "COM_Hell"):
            if cand in kept_set:
                auto_anchor = cand
                break
    anchored_res = (
        bt_res
        if (auto_anchor is not None and auto_anchor == anchor)
        else (
            compute_bt_with_ci(
                bt_rows,
                kept_bots,
                anchor=auto_anchor,
                base_elo=0.0,
                bootstrap=bootstrap,
                seed=seed,
            )
            if auto_anchor is not None
            else None
        )
    )

    # Aggregate series/round stats per kept bot
    orig_row_by_bot = {str(r["bot"]): r for r in orig_lb}
    stats_by_bot: dict[str, dict[str, Any]] = {
        b: {
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "unresolved_series": 0,
            "rounds": 0,
            "round_wins": 0, "round_losses": 0, "round_draws": 0,
            "hp_rem": 0.0, "hits": 0, "blocks": 0,
            "ko_kills": 0,
            "ko_deaths": 0,
            "timeout_wins": 0,
            "dmg_sum": 0.0,
            "hp_lost_sum": 0.0,
            "max_combo": 0,
            "ghost_steps": 0,
            "escapes": 0,
            "counters": 0,
            "guard_breaks": 0,
            "timeouts": 0,
            "illegal_actions": 0,
            "dqs": 0,
            "lat_avg_sum": 0.0,
            "lat_p99_max": 0.0,
            "fighter_scores": {f: [] for f in fighters},
        }
        for b in kept_bots
    }

    h2h_counts: dict[str, dict[str, list[float]]] = {
        a: {b: [0.0, 0.0] for b in kept_bots} for a in kept_bots
    }

    if has_series:
        for s in filtered_series:
            a, b = str(s["p1_bot"]), str(s["p2_bot"])
            w = int(s.get("winner", 0))
            if w == 1:
                stats_by_bot[a]["wins"] += 1
                stats_by_bot[b]["losses"] += 1
                h2h_counts[a][b][0] += 1.0
                h2h_counts[a][b][1] += 1.0
                h2h_counts[b][a][1] += 1.0
            elif w == 2:
                stats_by_bot[b]["wins"] += 1
                stats_by_bot[a]["losses"] += 1
                h2h_counts[b][a][0] += 1.0
                h2h_counts[a][b][1] += 1.0
                h2h_counts[b][a][1] += 1.0
            else:
                stats_by_bot[a]["unresolved_series"] += 1
                stats_by_bot[b]["unresolved_series"] += 1

    for m in filtered_matches:
        w = int(m.get("winner", 0))
        reason = str(m.get("finish_reason", ""))
        for side, opp_side in ((1, 2), (2, 1)):
            b = str(m.get(f"p{side}_bot", ""))
            opp = str(m.get(f"p{opp_side}_bot", ""))
            st = stats_by_bot[b]
            st["rounds"] += 1
            st["hp_rem"] += float(m.get(f"p{side}_hp_rem_pct", 0))
            st["hits"] += int(m.get(f"p{side}_hits_landed", 0))
            st["blocks"] += int(m.get(f"p{side}_blocks", 0))
            st["dmg_sum"] += float(m.get(f"p{side}_damage_dealt", 0.0))
            st["hp_lost_sum"] += float(m.get(f"p{side}_hp_lost", 0.0))
            st["max_combo"] = max(st["max_combo"], int(m.get(f"p{side}_max_combo", 0)))
            st["ghost_steps"] += int(m.get(f"p{side}_ghost_steps", 0))
            st["escapes"] += int(m.get(f"p{side}_escapes", 0))
            st["counters"] += int(m.get(f"p{side}_counters", 0))
            st["guard_breaks"] += int(m.get(f"p{side}_guard_breaks", 0))
            st["timeouts"] += int(m.get(f"p{side}_timeouts", 0))
            st["illegal_actions"] += int(m.get(f"p{side}_illegal_actions", 0))
            if bool(m.get(f"p{side}_dq", False)):
                st["dqs"] += 1
            st["lat_avg_sum"] += float(m.get(f"p{side}_avg_ms", 0.0))
            st["lat_p99_max"] = max(st["lat_p99_max"], float(m.get(f"p{side}_p99_ms", 0.0)))
            if bool(m.get(f"p{side}_ko_kill", False)):
                st["ko_kills"] += 1
            if bool(m.get(f"p{opp_side}_ko_kill", False)):
                st["ko_deaths"] += 1
            if w == side and reason == "timeout":
                st["timeout_wins"] += 1

            decided_round = w in (1, 2) or reason == "double_ko"
            if decided_round:
                st["round_wins" if w == side else "round_draws" if w == 0 else "round_losses"] += 1
                sc = 1.0 if w == side else (0.5 if w == 0 else 0.0)
                fid = str(m.get(f"p{side}_fighter", ""))
                if fid in st["fighter_scores"]:
                    st["fighter_scores"][fid].append(sc)
                if not has_series:
                    if w == side:
                        st["wins"] += 1
                    elif w == 0:
                        st["draws"] += 1
                    else:
                        st["losses"] += 1
                    h2h_counts[b][opp][0] += sc
                    h2h_counts[b][opp][1] += 1.0

    tactical_profiles = compute_tactical_profiles(filtered_matches, kept_bots)
    fighter_matrix = compute_4x4_fighter_matrix(filtered_matches, fighters=fighters)

    new_lb: list[dict[str, Any]] = []
    for b in kept_bots:
        st = stats_by_bot[b]
        orig_r = orig_row_by_bot.get(b, {})
        decided = st["wins"] + st["losses"] + st["draws"]
        score_rate = round((st["wins"] + 0.5 * st["draws"]) / max(1, decided + st["unresolved_series"]) * 100.0, 2)
        rounds = max(1, st["rounds"])
        avg_dmg = round(st["dmg_sum"] / rounds, 1)
        avg_lost = round(st["hp_lost_sum"] / rounds, 1)
        per_f = {
            f: round(sum(v) / len(v) * 100.0, 1) if v else None
            for f, v in st["fighter_scores"].items()
        }
        valid_f = [v for v in per_f.values() if v is not None]
        weakest = min(valid_f) if valid_f else None

        bt_entry = bt_res["ratings"].get(b, {})
        bt_val = bt_entry.get("rating")
        if bt_val is None:
            bt_val = 0.0 if (bt_res["anchor"] is not None) else 1500.0

        anc_entry = anchored_res["ratings"].get(b, {}) if anchored_res else {}
        new_row = dict(orig_r)
        if len(kept_bots) != len(all_bots):
            new_row.pop("decision_calls", None)  # per-call samples are not archived
        scored = st["round_wins"] + st["round_draws"] + st["round_losses"]
        new_row.update(
            {
                "bot": b,
                "wins": st["wins"],
                "losses": st["losses"],
                "draws": st["draws"],
                "unresolved_series": st["unresolved_series"],
                "score_rate": score_rate,
                "win_rate": score_rate,
                "bt_elo": bt_val,
                "elo": bt_val,
                "round_wins": st["round_wins"],
                "round_losses": st["round_losses"],
                "round_draws": st["round_draws"],
                "unresolved_rounds": st["rounds"] - scored,
                "round_score_rate": round(100 * (st["round_wins"] + 0.5 * st["round_draws"]) / max(1, scored), 2),
                "avg_hp_rem_pct": round(st["hp_rem"] / rounds, 1),
                "total_hits_landed": st["hits"],
                "total_blocks": st["blocks"],
                "best_combo": st["max_combo"],
                "dq_count": st["dqs"],
                "bt_ci_low": bt_entry.get("low"),
                "bt_ci_high": bt_entry.get("high"),
                "stat_rank": bt_res["stat_rank"].get(b),
                "tie_group": bt_res["tie_group_id"].get(b),
                "anchor_bot": anchored_res["anchor"] if anchored_res else None,
                "anchored_elo": anc_entry.get("rating"),
                "anchored_ci_low": anc_entry.get("low"),
                "anchored_ci_high": anc_entry.get("high"),
                "ko_kills": st["ko_kills"],
                "ko_deaths": st["ko_deaths"],
                "kd_ratio": round(st["ko_kills"] / max(1, st["ko_deaths"]), 2),
                "timeout_wins": st["timeout_wins"],
                "total_damage_dealt": round(st["dmg_sum"], 1),
                "total_hp_lost": round(st["hp_lost_sum"], 1),
                "avg_damage": avg_dmg,
                "avg_hp_lost": avg_lost,
                "net_hp_diff": round(avg_dmg - avg_lost, 1),
                "max_combo": st["max_combo"],
                "total_ghost_steps": st["ghost_steps"],
                "total_escapes": st["escapes"],
                "total_counters": st["counters"],
                "total_guard_breaks": st["guard_breaks"],
                "timeouts": st["timeouts"],
                "illegal_actions": st["illegal_actions"],
                "dqs": st["dqs"],
                "avg_latency_ms": round(st["lat_avg_sum"] / rounds, 3),
                "p99_latency_ms": round(st["lat_p99_max"], 3),
                "per_fighter_wr": per_f,
                "weakest_fighter_wr": weakest,
                "tactical_profile": tactical_profiles.get(b, {}),
            }
        )
        new_lb.append(new_row)

    if raw.get("rating_system") == "elo":
        rank_final_elo(new_lb, filtered_series)
    else:
        rank_leaderboard(new_lb)

    h2h_matrix: dict[str, dict[str, float]] = {}
    for a in kept_bots:
        h2h_matrix[a] = {}
        for b in kept_bots:
            if a == b:
                h2h_matrix[a][b] = -1.0
            else:
                pts, g = h2h_counts[a][b]
                h2h_matrix[a][b] = round(pts / g * 100.0, 1) if g > 0 else -1.0

    out = dict(raw)
    out["leaderboard"] = new_lb
    out["h2h_matrix"] = h2h_matrix
    if "entrants" in raw:
        out["entrants"] = [e for e in raw["entrants"] if e["name"] in kept_set]
    out["matches"] = filtered_matches
    if has_series:
        out["series"] = filtered_series
        out["total_series"] = len(filtered_series)
    out["total_matches"] = len(filtered_matches)
    out["total_ko_kills"] = sum(st["ko_kills"] for st in stats_by_bot.values())
    out["ko_rate"] = round(100 * out["total_ko_kills"] / max(1, len(filtered_matches)), 1)
    out["bt_stats"] = {
        "anchor": bt_res["anchor"],
        "bootstrap_samples": bt_res["bootstrap_samples"],
        "tie_groups": bt_res["tie_groups"],
        "adjacent_diffs": bt_res["diffs"],
    }
    out["fighter_matchup_matrix"] = fighter_matrix
    out["tactical_profiles"] = tactical_profiles
    out["filter_meta"] = {
        "all_bots": all_bots,
        "included_bots": kept_bots,
        "excluded_bots": [b for b in all_bots if b not in kept_set],
        "anchor": bt_res["anchor"],
        "filtered": len(kept_bots) < len(all_bots),
    }
    leaders = [row for row in new_lb if row.get("rank") == 1]
    final = raw.get("status") != "aborted" and (
        not has_series or any(item.get("winner") for item in filtered_series)
    )
    champions = leaders if final else []
    out["champion_names"] = [row["bot"] for row in champions]
    out["champion"] = ("、".join(out["champion_names"]) or "—") if final else "未决"
    return out
