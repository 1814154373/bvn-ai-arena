from __future__ import annotations

import argparse
from contextlib import nullcontext
import gzip
import hashlib
import tempfile
import inspect
import json
import math
import os
import re
import shutil
import threading
import time
import urllib.parse
import uuid
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .seat_catalog import catalog, seats, freeze, directory
from . import event_registry as events
from .arena import TournamentRunner, _fighter_max_hp_map, play_match
from .bot_api import historical_submission_reason, load_bot_from_spec, validate_strict_action
from .budget import verify_training_receipt
from .constants import (
    DEFAULT_OBS_DELAY_FRAMES,
    FIGHTER_NAMES,
    NUM_ACTIONS,
    ROSTER,
    competition_rules,
    default_data_dir,
    list_available_maps,
    resolve_map_pool,
)
from .env import BvnDualEnv
from .replay import expand_replay
from .coverage_stats import measure
from .season_review import review, input_summary
from . import benchmarks
from collections import Counter
from .scoring import (
    STRONG,
    compute_4x4_fighter_matrix,
    compute_tactical_profiles,
    rescore_tournament_payload,
)

# Wall-clock warmup for humans only. Never feed countdown/idle frames to the engine.
LIVE_READY_COUNTDOWN_MS = 3000
LIVE_ROUND_TRANSITION_MS = 1800

# The built-in catalog is a superset of the scripts in any individual season.
BUILTIN_SPECS = [
    ("COM_VeryHard", "builtin:VERY_HARD", "原版非常困难改造（15帧合规延迟 + 通用规则状态机）"),
    ("COM_Hell", "builtin:HELL", "原版地狱难度改造（15帧合规延迟 + 四角色专属战术）"),
]

# Legacy internal built-in specs kept strictly for backward-compatible API/tests & archived replays.
_LEGACY_BUILTIN_SPECS = {
    "L3_Tactical": "builtin:L3",
    "L2_Aggressive": "builtin:L2",
    "L1_SpamAttack": "builtin:L1_SPAM_ATTACK",
    "L1_SpamRanged": "builtin:L1_SPAM_RANGED",
    "L1_Random": "builtin:L1",
    "L0_Dummy": "builtin:L0",
}
_ALL_ALLOWED_BUILTIN_SPECS = {spec for _, spec, _ in BUILTIN_SPECS} | set(_LEGACY_BUILTIN_SPECS.values())


def _integer_option(req: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    value = req.get(key, default)
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{key} must be an integer between {lo} and {hi}")
    return value


def _base_bot_name(name: str) -> str:
    return re.sub(r"#\d+$", "", name)


class ArenaHubService:
    """Backend data & replay service powering both the native desktop .exe and browser dashboard."""

    def __init__(self, project_root: Path | None = None) -> None:
        if project_root is not None:
            self.root = Path(project_root).resolve()
            self.data_dir = self.root / "data"
            self.viewer_dir = self.root / "viewer"
        else:
            self.data_dir = default_data_dir()
            resources = self.data_dir.parent
            self.viewer_dir = resources / "viewer"
            # Keep writes out of site-packages. A source checkout still uses its own
            # submissions/results; an installed wheel has a stable per-user workspace.
            packaged = resources == Path(__file__).resolve().parent / "_resources"
            default_home = Path.home() / ".bvn-ai-arena" if packaged else resources
            self.root = Path(os.environ.get("BVN_ARENA_HOME", default_home)).expanduser().resolve()
        self.submissions_dir = self.root / "submissions"
        self.results_dir = self.root / "results"
        self._analysis_lock = threading.Lock()
        self._analysis = {}
        self.rules = competition_rules(self.data_dir)
        self.max_hp_map = _fighter_max_hp_map(self.data_dir)

        self._jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = threading.Lock()
        self._stops: dict[str, threading.Event] = {}
        self._play_sessions: dict[str, dict[str, Any]] = {}
        self._play_lock = threading.Lock()

    def _bot_spec_lookup(self) -> dict[str, str]:
        mapping: dict[str, str] = dict(_LEGACY_BUILTIN_SPECS)
        mapping.update({name: spec for name, spec, _ in BUILTIN_SPECS})
        if self.submissions_dir.is_dir():
            for child in sorted(self.submissions_dir.iterdir()):
                if not child.is_dir():
                    continue
                rel = f"submissions/{child.name}"
                mapping[child.name] = rel
                manifest_p = child / "manifest.json"
                if manifest_p.is_file():
                    try:
                        m = json.loads(manifest_p.read_text(encoding="utf-8"))
                        if m.get("name"):
                            mapping[str(m["name"])] = rel
                    except Exception:
                        pass
        return mapping

    def _normalize_tournament_payload(self, t_id: str, raw: dict[str, Any]) -> dict[str, Any]:
        spec_map = self._bot_spec_lookup()
        for ent in raw.get("entrants", []):
            if ent.get("name") and ent.get("spec"):
                spec_map[str(ent["name"])] = str(ent["spec"])

        replay_root = self._board(self.results_dir / t_id).parent.relative_to(self.root)
        matches = raw.get("matches", [])
        norm_matches: list[dict[str, Any]] = []
        agg_extra: dict[str, dict[str, Any]] = {}

        def get_extra(bname: str) -> dict[str, Any]:
            if bname not in agg_extra:
                agg_extra[bname] = {
                    "games": 0,
                    "ko_kills": 0,
                    "ko_deaths": 0,
                    "timeout_wins": 0,
                    "dmg_sum": 0.0,
                    "hp_lost_sum": 0.0,
                    "hits_sum": 0,
                    "blocks_sum": 0,
                    "ghost_steps_sum": 0,
                    "escapes_sum": 0,
                    "counters_sum": 0,
                    "guard_breaks_sum": 0,
                }
            return agg_extra[bname]

        total_kos = 0
        ko_rounds = 0
        for idx, m in enumerate(matches):
            mm = dict(m)
            mm["match_index"] = idx
            if raw.get("series") is not None and mm.get("replay_path"):
                mm["replay_path"] = (replay_root / mm["replay_path"]).as_posix()

            f1 = str(mm.get("p1_fighter", "ichigo"))
            f2 = str(mm.get("p2_fighter", "naruto"))
            mhp1 = self.max_hp_map.get(f1, 1000.0)
            mhp2 = self.max_hp_map.get(f2, 1000.0)
            if raw.get("ruleset") not in {"sports_v2", "sports_v3", "sports_v4", self.rules["ruleset_id"]}:
                mhp1 /= self.rules["hp_multiplier"]
                mhp2 /= self.rules["hp_multiplier"]
            p1_hp = float(mm.get("p1_hp", 0.0))
            p2_hp = float(mm.get("p2_hp", 0.0))
            mm.setdefault("p1_hp_lost", round(max(0.0, mhp1 - p1_hp), 1))
            mm.setdefault("p2_hp_lost", round(max(0.0, mhp2 - p2_hp), 1))
            mm.setdefault("p1_hp_rem_pct", round(p1_hp / mhp1 * 100.0, 1))
            mm.setdefault("p2_hp_rem_pct", round(p2_hp / mhp2 * 100.0, 1))
            reason = str(mm.get("finish_reason", ""))
            winner = int(mm.get("winner", 0))
            p1_ko = bool(mm.get("p1_ko_kill", (winner == 1 and reason == "ko") or reason == "double_ko"))
            p2_ko = bool(mm.get("p2_ko_kill", (winner == 2 and reason == "ko") or reason == "double_ko"))
            mm["p1_ko_kill"] = p1_ko
            mm["p2_ko_kill"] = p2_ko
            if p1_ko or p2_ko:
                ko_rounds += 1
                total_kos += int(p1_ko) + int(p2_ko)

            p1_name = str(mm.get("p1_bot", "P1"))
            p2_name = str(mm.get("p2_bot", "P2"))
            if not mm.get("p1_bot_spec"):
                mm["p1_bot_spec"] = spec_map.get(p1_name) or spec_map.get(_base_bot_name(p1_name))
            if not mm.get("p2_bot_spec"):
                mm["p2_bot_spec"] = spec_map.get(p2_name) or spec_map.get(_base_bot_name(p2_name))

            for bname, ko_k, ko_d, dmg, hp_l, side in (
                (p1_name, p1_ko, p2_ko, float(mm.get("p1_damage_dealt", 0.0)), float(mm["p1_hp_lost"]), 1),
                (p2_name, p2_ko, p1_ko, float(mm.get("p2_damage_dealt", 0.0)), float(mm["p2_hp_lost"]), 2),
            ):
                ex = get_extra(bname)
                ex["games"] += 1
                ex["ko_kills"] += int(ko_k)
                ex["ko_deaths"] += int(ko_d)
                if winner == side and reason == "timeout":
                    ex["timeout_wins"] += 1
                ex["dmg_sum"] += dmg
                ex["hp_lost_sum"] += hp_l
                ex["hits_sum"] += int(mm.get(f"p{side}_hits_landed", 0))
                ex["blocks_sum"] += int(mm.get(f"p{side}_blocks", 0))
                ex["ghost_steps_sum"] += int(mm.get(f"p{side}_ghost_steps", 0))
                ex["escapes_sum"] += int(mm.get(f"p{side}_escapes", 0))
                ex["counters_sum"] += int(mm.get(f"p{side}_counters", 0))
                ex["guard_breaks_sum"] += int(mm.get(f"p{side}_guard_breaks", 0))

            norm_matches.append(mm)

        lb_out: list[dict[str, Any]] = []
        for row in raw.get("leaderboard", []):
            r = dict(row)
            bname = str(r.get("bot", ""))
            ex = agg_extra.get(bname, {})
            g = max(1, int(ex.get("games", r.get("wins", 0) + r.get("losses", 0) + r.get("draws", 0))))
            r.setdefault("score_rate", r.get("win_rate", 0.0))
            r.setdefault("bt_elo", r.get("elo", 1500.0))
            r.setdefault("ko_kills", ex.get("ko_kills", 0))
            r.setdefault("ko_deaths", ex.get("ko_deaths", 0))
            r.setdefault("kd_ratio", round(r["ko_kills"] / max(1, r["ko_deaths"]), 2))
            r.setdefault("timeout_wins", ex.get("timeout_wins", 0))
            r.setdefault("total_damage_dealt", round(ex.get("dmg_sum", 0.0), 1))
            r.setdefault("total_hp_lost", round(ex.get("hp_lost_sum", 0.0), 1))
            r.setdefault("avg_hp_lost", round(ex.get("hp_lost_sum", 0.0) / g, 1))
            r.setdefault("net_hp_diff", round(float(r.get("avg_damage", 0.0)) - float(r["avg_hp_lost"]), 1))
            r.setdefault("total_ghost_steps", ex.get("ghost_steps_sum", 0))
            r.setdefault("total_escapes", ex.get("escapes_sum", 0))
            r.setdefault("total_counters", ex.get("counters_sum", 0))
            r.setdefault("total_guard_breaks", ex.get("guard_breaks_sum", 0))
            r.setdefault("p99_latency_ms", r.get("avg_latency_ms", 0.0))
            r.setdefault("weakest_fighter_wr", None)
            r.setdefault("per_fighter_wr", {})
            r["spec"] = spec_map.get(bname) or spec_map.get(_base_bot_name(bname))
            lb_out.append(r)

        out = dict(raw)
        out["id"] = t_id
        out["total_ko_kills"] = total_kos
        out["ko_rate"] = round(ko_rounds / max(1, len(norm_matches)) * 100.0, 1)
        out["leaderboard"] = lb_out
        leaders = [row for row in lb_out if row.get("rank") == 1]
        # Historical archives may rely on their existing ordered list instead of a rank key.
        if not leaders and "series" not in raw and not any("rank" in row for row in lb_out):
            leaders = lb_out[:1]
        final = raw.get("status") != "aborted" and (
            "series" not in raw or any(item.get("winner") for item in raw["series"])
        )
        champions = leaders if final else []
        out["champion_names"] = [row["bot"] for row in champions]
        out["champion"] = ("、".join(out["champion_names"]) or "—") if final else "未决"
        out["matches"] = norm_matches
        if "fighter_matchup_matrix" not in out:
            out["fighter_matchup_matrix"] = compute_4x4_fighter_matrix(
                norm_matches, fighters=tuple(raw.get("fighters") or ROSTER)
            )
        if "tactical_profiles" not in out:
            out["tactical_profiles"] = compute_tactical_profiles(
                norm_matches, [row["bot"] for row in lb_out]
            )
        out.setdefault(
            "filter_meta",
            {
                "all_bots": [row["bot"] for row in lb_out],
                "included_bots": [row["bot"] for row in lb_out],
                "excluded_bots": [],
                "anchor": (out.get("bt_stats") or {}).get("anchor"),
                "filtered": False,
            },
        )
        return out

    def _board(self, child):
        direct = child/"leaderboard.json"
        if direct.is_file():
            return direct
        # Preserve the archived folder and all byte-level identities.
        record = events.run_record(self.root, child.name)
        if not child.name.startswith(("cup_", "h2h_")) and not (record and record.get("kind")=="independent_study"):
            return direct
        nested = child/"_matches"
        return nested/"leaderboard.json" if directory(nested) else direct

    def list_tournaments(self, event_id=None) -> dict[str, Any]:
        if event_id:
            events.resolve_event(self.root,event_id)
        tournaments: list[dict[str, Any]] = []
        unfinished = []
        if self.results_dir.is_dir():
            for child in self.results_dir.iterdir():
                if not child.is_dir():
                    continue
                event_of_run = events.event_of_run(self.root,child.name)
                if event_id and event_of_run and event_of_run != event_id:
                    continue
                lb_file = self._board(child)
                record=events.run_record(self.root,child.name)
                if (record and record["kind"]=="league" and record["status"]!="finished") or (directory(child) and (child/"league.pending").is_file() and not (record and record["status"]=="finished")):
                    if not event_id or event_id == event_of_run:
                        unfinished.append(child.name)
                    continue
                if not lb_file.is_file():
                    continue
                try:
                    events.validate_board(self.root,child.name)
                    raw = json.loads(lb_file.read_text(encoding="utf-8"))
                    # Unranked cups carry their owner in the board, not the frozen Elo registry.
                    event_of_run = event_of_run or raw.get("event_id")
                    if event_id and event_of_run != event_id:
                        continue
                    norm = self._normalize_tournament_payload(child.name, raw)
                    lb = norm.get("leaderboard", [])
                    champ = norm["champion"]
                    if record and record.get("kind")=="independent_study":
                        champ = "、".join(record.get("model_labels",{}).get(n,n) for n in norm["champion_names"]) or champ
                    # Never attach the first entrant's provisional stats to an undecided event.
                    champ_wr = next((row["score_rate"] for row in lb
                                     if row["bot"] in norm["champion_names"]), None)
                    mtime = lb_file.stat().st_mtime
                    tournaments.append(
                        {
                            "id": child.name,
                            "event_id": event_of_run, "kind":record["kind"] if record else "practice",
                            "display_name": record.get("display_name") if record else None,
                            "mtime": mtime,
                            "updated_at": datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M"),
                            "track": norm.get("track", "open"),
                            "obs_delay_frames": norm.get("obs_delay_frames", DEFAULT_OBS_DELAY_FRAMES),
                            "entrants_count": len(lb),
                            "total_matches": norm.get("total_matches", len(norm.get("matches", []))),
                            "total_ko_kills": norm.get("total_ko_kills", 0),
                            "ko_rate": norm.get("ko_rate", 0.0),
                            "champion": champ,
                            "champion_score_rate": champ_wr,
                        }
                    )
                except Exception:
                    continue
        reg=events.read_registry(self.root)
        if reg:
            for e in reg["events"].values():
                if event_id and e["event_id"]!=event_id:continue
                for r in e["runs"].values():
                    if r.get("kind")=="league" and r.get("status")!="finished" and r["tournament_id"] not in unfinished and not any(t["id"]==r["tournament_id"] for t in tournaments):
                        unfinished.append(r["tournament_id"])
        tournaments.sort(key=lambda x: x["mtime"], reverse=True)

        standalone_replays: list[dict[str, Any]] = []
        if self.results_dir.is_dir() and not event_id:
            replays = (p for p in self.results_dir.iterdir()
                       if p.is_file() and p.name.endswith((".replay.json", ".replay.json.gz")))
            for rp in sorted(replays, key=lambda p: p.stat().st_mtime, reverse=True):
                standalone_replays.append(
                    {
                        "name": rp.name,
                        "replay_path": str(rp.relative_to(self.root)).replace("\\", "/"),
                        "updated_at": datetime.fromtimestamp(rp.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                    }
                )
        return {"event_id":event_id, "tournaments": tournaments, "standalone_replays": standalone_replays, "unfinished": sorted(unfinished)}

    def get_tournament(
        self,
        t_id: str,
        *,
        exclude_bots: list[str] | None = None,
        include_bots: list[str] | None = None,
        anchor: str | None = None,
        bootstrap: int = 300,
    ) -> dict[str, Any]:
        if not t_id or ":" in t_id or "/" in t_id or "\\" in t_id or Path(t_id).name != t_id or t_id in (".", ".."):
            raise FileNotFoundError(f"Tournament '{t_id}' not found")
        lb_file = self._board(self.results_dir / t_id)
        if not lb_file.is_file():
            raise FileNotFoundError(f"Tournament '{t_id}' not found")
        record = events.validate_board(self.root,t_id)
        raw = json.loads(lb_file.read_text(encoding="utf-8"))
        norm = self._normalize_tournament_payload(t_id, raw)
        norm["event_id"] = events.event_of_run(self.root,t_id) or raw.get("event_id")
        if record and record.get("kind")=="independent_study":
            norm.update(kind=record["kind"],display_name=record["display_name"],model_labels=record["model_labels"])
        if exclude_bots or include_bots or anchor:
            rescored = rescore_tournament_payload(
                norm,
                include_bots=include_bots,
                exclude_bots=exclude_bots,
                anchor=anchor,
                bootstrap=bootstrap,
            )
            rescored["id"] = t_id
            rescored["event_id"] = norm["event_id"]
            for key in ("kind","display_name","model_labels"):
                if key in norm:
                    rescored[key]=norm[key]
            # Keep this display percentage in the same unit as the main overview.
            # The referee and score archive still retain both kills for double KO.
            shown=rescored.get("matches",[])
            ko_rounds=sum(bool(r.get("p1_ko_kill") or r.get("p2_ko_kill")) for r in shown)
            rescored["ko_rate"]=round(100.0*ko_rounds/max(1,len(shown)),1)
            norm = rescored
        norm["review"] = review(norm)
        return norm

    def input_stats(self, t_id):
        board = self.get_tournament(t_id)
        def read(m):
            return json.loads(self._read_archive(m["replay_path"], m["replay_sha256"]))
        return input_summary(board["matches"], read)

    def _read_archive(self, rp, expected_digest):
        candidate = (self.root / str(rp)).resolve()
        if not candidate.is_relative_to(self.results_dir.resolve()) or not candidate.name.endswith(
            (".replay.json", ".replay.json.gz")
        ):
            raise ValueError("Invalid replay path")
        if not candidate.is_file():
            raise ValueError("Original replay unavailable")
        blob = candidate.read_bytes()
        if expected_digest and hashlib.sha256(blob).hexdigest() != expected_digest:
            raise ValueError("Official replay digest mismatch")
        text = (gzip.decompress(blob) if candidate.suffix == ".gz" else blob).decode("utf-8")
        return text

    def coverage(self, t_id):
        matches = self.get_tournament(t_id)["matches"]
        groups = {}
        skipped = 0
        enabled = {f: sorted(k for k, v in json.loads(
            (self.data_dir/"fighters"/(f+".json")).read_text("utf8"))["moves"].items()
            if v.get("enabled", True)) for f in ROSTER}
        for m in matches:
            digest = m.get("replay_sha256")
            if not digest or not m.get("replay_path"):
                skipped += 1
                continue
            replay = json.loads(self._read_archive(m["replay_path"], digest))
            with self._analysis_lock:
                if digest not in self._analysis:
                    legal = [[0]*NUM_ACTIONS for _ in range(2)]
                    replay.pop("frames", None)
                    full = expand_replay(replay, data_dir=self.data_dir, legal_counts=legal)
                    if len(full["frames"]) != len(full["actions"])+1:
                        raise ValueError("Incomplete replay")
                    rows = []
                    for i in range(2):
                        player = full[f"p{i+1}"]
                        row = measure(full["frames"],full["stats"],i,full["actions"])
                        row["legal"] = dict(enumerate(legal[i]))
                        rows.append((player["bot_name"], player["fighter_id"], row))
                    if len(self._analysis)>=8192:
                        self._analysis.pop(next(iter(self._analysis)))
                    self._analysis[digest] = rows
                for bot, fighter, info in self._analysis[digest]:
                    group = groups.setdefault((bot,fighter), {k:Counter() for k in info})
                    peak = max(group["stats"]["peak"], info["stats"]["peak"])
                    for key, values in info.items():
                        group[key].update(values)
                    group["stats"]["peak"] = peak
        return dict(games=len(matches)-skipped, skipped=skipped, enabled=enabled,
                    rows=[dict(bot=b,fighter=f,**v) for (b,f),v in sorted(groups.items())])

    def list_maps(self) -> dict[str, Any]:
        return {"maps": list_available_maps(self.data_dir, include_hidden=True)}

    def _lineup(self, event):
        if event is not None:
            return benchmarks.lineup(event)
        return benchmarks.CURRENT if (self.submissions_dir / benchmarks.MEDIUM).exists() else benchmarks.LEGACY

    def list_bots(self, event_id=None) -> dict[str, Any]:
        event = events.resolve_event(self.root,event_id)
        event_id = event["event_id"] if event else None
        # Aggregate career stats across all stored tournaments
        career: dict[str, dict[str, Any]] = {}

        def get_career(base_name: str) -> dict[str, Any]:
            if base_name not in career:
                career[base_name] = {
                    "tournaments": set(),
                    "games": 0,
                    "wins": 0,
                    "losses": 0,
                    "draws": 0,
                    "ko_kills": 0,
                    "ko_deaths": 0,
                    "timeout_wins": 0,
                    "total_damage_dealt": 0.0,
                    "total_hp_lost": 0.0,
                    "best_combo": 0,
                    "total_ghost_steps": 0,
                    "total_escapes": 0,
                    "total_counters": 0,
                    "total_guard_breaks": 0,
                    "fighter_scores": {f: [] for f in ROSTER},
                    "recent_matches": [],
                }
            return career[base_name]

        if self.results_dir.is_dir():
            for child in sorted(self.results_dir.iterdir()):
                record=events.run_record(self.root,child.name)
                if record and record["kind"]=="independent_study":
                    continue  # independent comparison must not contaminate official career
                if event_id and events.event_of_run(self.root,child.name)!=event_id:
                    continue
                lb_file = self._board(child)
                if (child/"league.pending").is_file() or not lb_file.is_file():
                    continue
                try:
                    events.validate_board(self.root,child.name)
                    t_data = self._normalize_tournament_payload(
                        child.name, json.loads(lb_file.read_text(encoding="utf-8"))
                    )
                except Exception:
                    continue
                if t_data.get("ruleset") != self.rules["ruleset_id"]:
                    continue
                for m in t_data["matches"]:
                    if not m.get("winner") and m.get("finish_reason") != "double_ko":
                        continue
                    winner = int(m.get("winner", 0))
                    reason = str(m.get("finish_reason", ""))
                    for side, opp_side in ((1, 2), (2, 1)):
                        bname = _base_bot_name(str(m.get(f"p{side}_bot", "")))
                        c = get_career(bname)
                        c["tournaments"].add(child.name)
                        c["games"] += 1
                        if winner == 0:
                            c["draws"] += 1
                            sc = 0.5
                        elif winner == side:
                            c["wins"] += 1
                            sc = 1.0
                            if reason == "timeout":
                                c["timeout_wins"] += 1
                        else:
                            c["losses"] += 1
                            sc = 0.0
                        c["ko_kills"] += int(bool(m.get(f"p{side}_ko_kill", False)))
                        c["ko_deaths"] += int(bool(m.get(f"p{opp_side}_ko_kill", False)))
                        c["total_damage_dealt"] += float(m.get(f"p{side}_damage_dealt", 0.0))
                        c["total_hp_lost"] += float(m.get(f"p{side}_hp_lost", 0.0))
                        c["best_combo"] = max(c["best_combo"], int(m.get(f"p{side}_max_combo", 0)))
                        c["total_ghost_steps"] += int(m.get(f"p{side}_ghost_steps", 0))
                        c["total_escapes"] += int(m.get(f"p{side}_escapes", 0))
                        c["total_counters"] += int(m.get(f"p{side}_counters", 0))
                        c["total_guard_breaks"] += int(m.get(f"p{side}_guard_breaks", 0))
                        fid = str(m.get(f"p{side}_fighter", ""))
                        if fid in c["fighter_scores"]:
                            c["fighter_scores"][fid].append(sc)

        def pack_career(name: str) -> dict[str, Any]:
            c = career.get(name)
            if not c or c["games"] == 0:
                return {
                    "tournaments_played": 0,
                    "games": 0,
                    "wins": 0,
                    "losses": 0,
                    "draws": 0,
                    "score_rate": 0.0,
                    "ko_kills": 0,
                    "ko_deaths": 0,
                    "kd_ratio": 0.0,
                    "timeout_wins": 0,
                    "total_damage_dealt": 0.0,
                    "total_hp_lost": 0.0,
                    "avg_damage": 0.0,
                    "avg_hp_lost": 0.0,
                    "net_hp_diff": 0.0,
                    "best_combo": 0,
                    "total_ghost_steps": 0,
                    "total_escapes": 0,
                    "total_counters": 0,
                    "total_guard_breaks": 0,
                    "per_fighter_wr": {f: None for f in ROSTER},
                }
            g = c["games"]
            avg_dmg = c["total_damage_dealt"] / g
            avg_lost = c["total_hp_lost"] / g
            per_f = {
                f: round(sum(v) / len(v) * 100.0, 1) if v else None
                for f, v in c["fighter_scores"].items()
            }
            return {
                "tournaments_played": len(c["tournaments"]),
                "games": g,
                "wins": c["wins"],
                "losses": c["losses"],
                "draws": c["draws"],
                "score_rate": round((c["wins"] + 0.5 * c["draws"]) / g * 100.0, 1),
                "ko_kills": c["ko_kills"],
                "ko_deaths": c["ko_deaths"],
                "kd_ratio": round(c["ko_kills"] / max(1, c["ko_deaths"]), 2),
                "timeout_wins": c["timeout_wins"],
                "total_damage_dealt": round(c["total_damage_dealt"], 1),
                "total_hp_lost": round(c["total_hp_lost"], 1),
                "avg_damage": round(avg_dmg, 1),
                "avg_hp_lost": round(avg_lost, 1),
                "net_hp_diff": round(avg_dmg - avg_lost, 1),
                "best_combo": c["best_combo"],
                "total_ghost_steps": c["total_ghost_steps"],
                "total_escapes": c["total_escapes"],
                "total_counters": c["total_counters"],
                "total_guard_breaks": c["total_guard_breaks"],
                "per_fighter_wr": per_f,
            }

        lineup = self._lineup(event)
        tiers = {ref.name: ref.tier for ref in lineup}
        learned = [ref.name for ref in lineup if ref.learned]
        submissions: list[dict[str, Any]] = []
        if event or self.submissions_dir.is_dir():
            candidates = ([events._root(self.root)/event_id/name for name in learned]
                          if event else sorted(self.submissions_dir.iterdir()))
            for child in candidates:
                if not child.is_dir():
                    continue
                if historical_submission_reason(child):
                    continue
                rel_spec = f"submissions/{child.name}"
                manifest: dict[str, Any] = {}
                if (child / "manifest.json").is_file():
                    try:
                        manifest = json.loads((child / "manifest.json").read_text(encoding="utf-8"))
                    except Exception:
                        pass
                receipt: dict[str, Any] = {}
                if (child / "training_receipt.json").is_file():
                    try:
                        receipt = json.loads((child / "training_receipt.json").read_text(encoding="utf-8"))
                    except Exception:
                        pass
                if not isinstance(manifest, dict) or not isinstance(receipt, dict):
                    continue
                notes_md = ""
                for nf in ("NOTES.md", "README.md"):
                    if (child / nf).is_file():
                        notes_md = (child / nf).read_text(encoding="utf-8", errors="replace")
                        break

                is_onnx = manifest.get("type") == "onnx"
                receipt_valid = False
                receipt_msg = "非 ONNX 提交（开放赛道）"
                if is_onnx:
                    try:
                        verify_training_receipt(
                            str(child),
                            data_dir=self.data_dir,
                        )
                        if child.name in learned:
                            benchmarks.verify_names(child, child.name)
                            if event and events._model_hashes(child) != benchmarks.frozen_models(event)[child.name]:
                                raise ValueError("该基准与本届冻结版本不符")
                        receipt_valid = True
                        receipt_msg = "纯 RL 凭证 & SHA-256 校验通过"
                    except ValueError as exc:
                        receipt_msg = str(exc)

                evo_curve: list[dict[str, Any]] = []
                evo_file = child / "evolution_curve.json"
                if evo_file.is_file():
                    try:
                        evo_curve = list(json.loads(evo_file.read_text(encoding="utf-8")).get("curve", []))
                    except Exception:
                        pass

                bot_name = str(manifest.get("name") or child.name)
                if child.name in learned and not receipt_valid:
                    continue
                submissions.append(
                    {
                        "id": child.name,
                        "name": bot_name,
                        "spec": rel_spec,
                        "kind": "submission",
                        "benchmark_tier": tiers.get(child.name) if child.name in learned else None,
                        "track": "pure_rl" if receipt_valid else "open",
                        "arch": str(manifest.get("arch") or ("onnx" if is_onnx else "python")),
                        "receipt_valid": receipt_valid,
                        "receipt_message": receipt_msg,
                        "training_env_steps": receipt.get("total_env_steps"),
                        "training_wall_sec": receipt.get("wall_seconds"),
                        "training_curve": receipt.get("curve", []),
                        "evolution_curve": evo_curve,
                        "training_meta": receipt.get("meta", {}),
                        "notes_md": notes_md,
                        "career": pack_career(bot_name),
                    }
                )

        training = list(catalog(self.root, self.data_dir,event_id))
        for t in training:
            if not t["ready"]:
                continue
            name = t["name"]
            submissions.append(dict(id=name, name=name, spec="seat:"+name, kind="submission",
                benchmark_tier=None, track="pure_rl", arch=str(t.get("arch","onnx")),
                receipt_valid=True, league_eligible=t["league_eligible"], event_id=t.get("event_id"), harness=t.get("harness"), model_label=t.get("model_label"), receipt_message="已冻结，收据和权重校验通过",
                training_env_steps=t.get("steps"), training_wall_sec=t.get("seconds"),
                training_curve=t["history"][-1]["curve"] if t["history"] else [],
                training_meta=t["meta"], evolution_curve=[], notes_md=t["notes"], career=pack_career(name)))
        builtins: list[dict[str, Any]] = []
        ready = {s["id"] for s in submissions if s["benchmark_tier"]}
        for bname, spec, desc in BUILTIN_SPECS:
            if bname not in tiers:
                continue
            tier_lbl = tiers[bname]
            builtins.append(
                {
                    "id": bname,
                    "name": bname,
                    "spec": spec,
                    "kind": "builtin",
                    "benchmark_tier": tier_lbl,
                    "track": "open",
                    "arch": "scripted",
                    "receipt_valid": False,
                    "receipt_message": desc,
                    "training_env_steps": None,
                    "training_wall_sec": None,
                    "training_curve": [],
                    "evolution_curve": [],
                    "training_meta": {},
                    "notes_md": f"### {bname}（{tier_lbl}）\n\n{desc}",
                    "career": pack_career(bname),
                }
            )

        return {
            "event_id": event_id,
            "training": training,
            "submissions": submissions,
            "builtins": builtins,
            "strong_benchmark_ready": STRONG in ready,
            "benchmarks_ready": all(name in ready for name in learned),
            "missing_benchmarks": [tiers[name] for name in learned if name not in ready],
        }

    def get_or_generate_replay(self, req: dict[str, Any]) -> str:
        if "friendly_id" in req:
            key=req["friendly_id"]
            if not isinstance(key,str) or not re.fullmatch("[0-9a-f]{32}",key):
                raise ValueError("无效友谊赛")
            folder=self.results_dir/"friendlies"/key
            meta=json.loads((folder/"result.json").read_text("utf8"))
            return self._read_archive(folder/"match.replay.json.gz",meta["replay_sha256"])
        rp = req.get("replay_path")
        expected_digest = None
        if "tournament_id" in req:
            tournament = self.get_tournament(str(req["tournament_id"]))
            index = req.get("match_index")
            if type(index) is not int or not 0 <= index < len(tournament["matches"]):
                raise ValueError("Invalid archived match index")
            record = tournament["matches"][index]
            rp = record.get("replay_path")
            if not rp:
                raise ValueError("Original replay unavailable")
            expected_digest = record.get("replay_sha256")
            if "series" in tournament and not expected_digest:
                raise ValueError("Missing official replay digest")
        if rp:
            text = self._read_archive(rp, expected_digest)
            parsed_rep = json.loads(text)
            if parsed_rep.get("format_version") == "bvn_replay_compact_v1" and "frames" not in parsed_rep:
                parsed_rep = expand_replay(parsed_rep, data_dir=self.data_dir)
                return json.dumps(parsed_rep, ensure_ascii=False, separators=(",", ":"))
            return text
        if req.get("archived"):
            raise ValueError("Original replay unavailable")
        # Exhibitions use the same subprocess referee; never re-run an archived match.
        f1, f2 = str(req.get("p1_fighter", "ichigo")), str(req.get("p2_fighter", "naruto"))
        delay = _integer_option(req, "obs_delay_frames", DEFAULT_OBS_DELAY_FRAMES, 0, 60)
        seed = _integer_option(req, "seed", 1, 0, (1 << 64) - 1)
        map_id = str(req.get("map_id") or "").strip() or None
        if map_id is not None:
            resolve_map_pool(map_id, data_dir=self.data_dir)
        if f1 not in ROSTER or f2 not in ROSTER:
            raise ValueError("Invalid exhibition fighter or observation delay")
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp) / "match.replay.json"
            event = events.resolve_event(self.root,req.get("event_id"))
            p1_resolved, p1_public = self._practice_spec(str(req.get("p1_spec", "")),event)
            p2_resolved, p2_public = self._practice_spec(str(req.get("p2_spec", "")),event)
            play_match(p1_resolved, p2_resolved, f1, f2,
                       seed, delay, isolated=True,
                       replay_output_path=replay, data_dir=self.data_dir,
                       spec_labels={p1_resolved: p1_public, p2_resolved: p2_public},
                       map_id=map_id)
            return replay.read_text(encoding="utf-8")

    def _practice_spec(self, spec, event):
        if event:
            folder = events.assert_assets(self.root,event,self.data_dir)
            for ref in self._lineup(event):
                if ref.learned and spec == ref.spec:
                    return str(folder / ref.name), spec
            if spec not in _ALL_ALLOWED_BUILTIN_SPECS:
                entry = event["entrants"].get(spec.removeprefix("seat:"))
                if not spec.startswith("seat:") or not entry or entry["state"]!="created" or events.is_qa(spec[5:]):
                    raise ValueError("请使用本届选手，跨届对战请使用友谊赛")
        return self._resolve_spec_pair(spec)

    def preflight(self, event_id):
        event = events.resolve_event(self.root,event_id)
        if not event:
            raise ValueError("请选择赛季")
        errors, notes, eligible = [], [], []
        try:
            events.assert_assets(self.root,event,self.data_dir)
        except (ValueError,OSError) as exc:
            errors.append(str(exc))
        records = {x["name"]:x for x in catalog(self.root,self.data_dir,event["event_id"])}
        hashes = {v["policy.onnx"]: k for k,v in benchmarks.frozen_models(event).items()}
        for sid,entry in event["entrants"].items():
            if events.is_qa(sid) or entry["state"] in ("withdrawn","failed"):
                notes.append(sid+" 已排除")
                continue
            row = records.get(sid)
            if entry["state"]=="pending" or (row and row.get("left")):
                errors.append(sid+" 准备或训练中")
            elif not row:
                errors.append(sid+" 身份、目录或时钟异常")
            elif row["status"]=="尚未开始":
                notes.append(sid+" 未开始，开赛时撤回")
            elif not row["league_eligible"]:
                notes.append(sid+" 未入选 · "+row["status"])
            else:
                digest = row.get("hash")
                if digest and digest in hashes:
                    errors.append(sid+" 与 "+hashes[digest]+" 模型权重重复")
                if digest:
                    hashes[digest]=sid
                eligible.append(sid)
        if not eligible:
            errors.append("没有合格的截止提交")
        for run in event["runs"].values():
            if run.get("status")=="finished":
                try:
                    events.validate_board(self.root,run["tournament_id"])
                except (ValueError,OSError) as exc:
                    errors.append("历史归档异常 · "+str(exc))
        if event.get("legacy_history"):
            notes.append("历史公开对抗只读")
        if any(r["kind"]=="league" for r in event["runs"].values()):
            notes.append("总赛已登记，不能重复开赛")
        return dict(event_id=event["event_id"],errors=errors,notes=notes,eligible=sorted(eligible))

    def friendly(self, req):
        # Two explicit owners, independent of the currently selected season and standings.
        specs=[]
        owners=[]
        for i in (1,2):
            eid = events._season_id(req.get(f"event{i}"))
            owner = events.resolve_event(self.root,eid)
            sid = events._seat_id(req.get(f"seat{i}"))
            path, public = self._practice_spec("seat:"+sid,owner)
            owners.append(dict(event_id=eid,seat_id=sid,sha256=events._digest(Path(path)/"policy.onnx")))
            specs.append((path,public))
        if owners[0]["event_id"]==owners[1]["event_id"]:
            raise ValueError("友谊赛请选择不同届的两名选手")
        fighters=[req.get(f"p{i}_fighter") for i in (1,2)]
        if any(f not in ROSTER for f in fighters):
            raise ValueError("无效角色")
        seed=_integer_option(req,"seed",42,0,(1<<53)-1)
        arena=str(req.get("map_id","seireitei"))
        if arena not in resolve_map_pool("all",data_dir=self.data_dir):
            raise ValueError("无效地图")
        dest=self.results_dir/"friendlies"
        dest.mkdir(exist_ok=True)
        key=uuid.uuid4().hex
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            rp=Path(tmp)/"match.replay.json"
            play_match(specs[0][0],specs[1][0],*fighters,seed,DEFAULT_OBS_DELAY_FRAMES,
                       isolated=True,replay_output_path=rp,data_dir=self.data_dir,
                       spec_labels=dict(specs),map_id=arena)
            blob=rp.read_bytes()
            replay=json.loads(blob)
            data=gzip.compress(blob,compresslevel=3)
            (Path(tmp)/"match.replay.json.gz").write_bytes(data)
            rp.unlink()
            meta=dict(id=key,players=owners,seed=seed,map_id=arena,fighters=fighters,
                      winner=replay["stats"]["winner"],created=time.time(),
                      replay_sha256=hashlib.sha256(data).hexdigest())
            (Path(tmp)/"result.json").write_text(json.dumps(meta),encoding="utf8")
            Path(tmp).rename(dest/key)
        return replay

    def friendlies(self):
        records=[]
        for path in (self.results_dir/"friendlies").glob("*/result.json"):
            if re.fullmatch("[0-9a-f]{32}",path.parent.name):
                try:
                    entry=json.loads(path.read_text("utf8"))
                    if entry["id"]==path.parent.name and isinstance(entry["created"],(int,float)):
                        records.append(entry)
                except (OSError,ValueError,KeyError,TypeError):
                    continue
        return sorted(records,key=lambda r:r["created"],reverse=True)

    def _resolve_spec_pair(self, spec: str) -> tuple[str, str]:
        if spec in _ALL_ALLOWED_BUILTIN_SPECS:
            return spec, spec
        if spec.startswith("seat:"):
            for work, left in seats(self.root,all_events=True):
                if spec == "seat:"+work.name and left == 0:
                    target, _, _ = freeze(self.root, work, self.data_dir)
                    return str(target), spec
            raise ValueError("席位尚未截止或不存在")
        p = (self.root / spec).resolve()
        if p.parent != self.submissions_dir.resolve() or not p.is_dir():
            raise ValueError("Choose an installed submission or listed built-in bot")
        if reason := historical_submission_reason(p):
            raise ValueError(reason)
        return str(p), f"submissions/{p.name}"

    def _resolve_spec(self, spec: str) -> str:
        return self._resolve_spec_pair(spec)[0]

    def start_tournament_job(self, req: dict[str, Any]) -> dict[str, Any]:
        req = dict(req)
        resume = req.pop("resume", False)
        if type(resume) is not bool:
            raise ValueError("resume 需要布尔值")
        if resume:
            name = str(req.get("name", ""))
            if not re.fullmatch(r"[a-zA-Z0-9_\-一-鿿]+", name) or name.startswith("_") or name.endswith("_"):
                raise ValueError("无效赛事名称")
            saved = self.results_dir/name
            marker=saved/"league.pending"
            registered=events.run_record(self.root,name)
            if events.read_registry(self.root) is not None:
                selected = events.resolve_event(self.root,req.get("event_id"))
                if not registered or registered["event_id"] != selected["event_id"] or registered["kind"]!="league":
                    raise ValueError("不能恢复其他赛季或未登记的总赛")
            if registered and registered.get("status")=="finished":
                raise ValueError("本届总赛已完成，不重复计分")
            if registered and registered.get("request"):
                req=registered["request"]
                if marker.is_file() and json.loads(marker.read_text("utf8"))!=req:
                    raise ValueError("恢复标志与注册表冻结请求不符，拒绝改名单/赛制")
            elif directory(saved) and marker.is_file() and registered is None:
                req=json.loads(marker.read_text("utf8"))  # pre-registry legacy only
            else:
                raise ValueError("找不到未完成总赛")
            if registered and self._board(saved).is_file():
                data=json.loads(self._board(saved).read_text("utf8"))
                if data.get("status")=="finished":
                    events.finish_run(self.root,registered["event_id"],name)
                    marker.unlink(missing_ok=True)
                    job=dict(job_id="completed-"+name,tournament_id=name,event_id=registered["event_id"],league=True,status="done")
                    with self._jobs_lock:self._jobs[job["job_id"]]=job
                    return job
            if req.get("name") != name or req.get("track") != "league":
                raise ValueError("无效总赛配置")
        unknown = set(req) - {"name", "bots", "track", "seeds", "fighters", "maps", "workers", "replay_mode", "anchor","event_id"}
        if unknown:
            raise ValueError("Unsupported tournament option(s); official rules are fixed: "
                             + ", ".join(sorted(unknown)))
        bots = [str(b) for b in req.get("bots", [])]
        league = req.get("track") == "league"
        event = events.resolve_event(self.root,req.get("event_id"))
        event_id=event["event_id"] if event else None
        event_assets=events.assert_assets(self.root,event,self.data_dir) if event else None
        lineup = self._lineup(event)
        refs = [ref.spec for ref in lineup]
        model_specs = {ref.spec:ref.name for ref in lineup if ref.learned}
        if league:
            if event:
                if not resume and event["registration"]=="open" and event_id!=events.read_registry(self.root)["active_event_id"]:
                    raise ValueError("请先激活该届或封存报名")
                if event.get("legacy_history"):
                    raise ValueError("历史公开对抗不可以用新版裁判重赛")
                supplied=[b for b in bots if b.startswith("seat:")]
                if any(b not in refs and (not b.startswith("seat:") or b[5:] not in event["entrants"]) for b in bots):
                    raise ValueError("不能将其它赛事或非本届席位加入总赛")
                if resume:
                    prior=event["runs"].get(req.get("name"))
                    if not prior or prior["kind"]!="league":raise ValueError("恢复的比赛不属于该赛事")
                    wanted=prior["roster"]
                else:
                    report = self.preflight(event_id)
                    if report["errors"]:
                        raise ValueError("开赛检查未通过 · "+" / ".join(report["errors"]))
                    wanted=report["eligible"]
                if supplied and sorted(supplied)!=sorted("seat:"+n for n in wanted):
                    raise ValueError("总赛名单由本届有效提交自动生成，不支持手动遗漏")
                bots=["seat:"+n for n in wanted]
            elif events.read_registry(self.root) is not None:
                raise ValueError("请选择具体赛事")
            entrants = [b for b in bots if b not in refs]
            if not entrants or not all(b.startswith("seat:") for b in entrants):
                raise ValueError("总榜至少需要一名已截止并通过收据校验的参赛 AI")
            bots = entrants + refs
        if len(set(bots)) != len(bots):
            raise ValueError("参赛名单重复")
        if len(bots) < 2:
            raise ValueError("请至少选择 2 个参赛 Bot")
        name_raw = str(req.get("name") or f"{event_id+'_' if event_id else ''}cup_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        safe_name = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", name_raw).strip("_") or "cup_run"
        seeds = _integer_option(req, "seeds", 1, 1, 10)
        workers = _integer_option(req, "workers", 1, 1, 8)
        track = str(req.get("track", "open"))
        fighters = tuple(req.get("fighters") or ROSTER)
        maps_spec = req.get("maps")
        resolved_maps = resolve_map_pool(maps_spec, data_dir=self.data_dir) if maps_spec else None
        replay_mode = str(req.get("replay_mode") or "compact")
        if replay_mode not in {"full", "compact", "none"}:
            raise ValueError("Invalid replay_mode")
        anchor = str(req["anchor"]).strip() if req.get("anchor") else None

        if league:
            track, anchor = "open", STRONG
            all_maps=resolve_map_pool("all", data_dir=self.data_dir)
            if event and (seeds!=1 or set(fighters)!=set(ROSTER) or (resolved_maps and set(resolved_maps)!=set(all_maps))):
                raise ValueError("本届正式联赛固定全图、四角色、每对每图一个种子")
            if event:
                fighters=ROSTER
                seeds=1
            resolved_maps = resolved_maps or all_maps
        if track not in {"open", "pure_rl"} or not fighters or any(f not in ROSTER for f in fighters):
            raise ValueError("Invalid track or fighters")
        if len(set(fighters)) != len(fighters):
            raise ValueError("Roster contains duplicate fighters")
        out_dir = self.results_dir / safe_name
        if not resume and out_dir.exists() and any(out_dir.iterdir()):
            raise ValueError("Tournament output directory must be empty")
        if event and not league:
            if events.run_record(self.root,safe_name):
                raise ValueError("名称已由正式赛事保留")
            if anchor==STRONG:
                raise ValueError("普通比赛不能冒用总赛 Elo")
            for b in bots:
                if b not in _ALL_ALLOWED_BUILTIN_SPECS and b not in model_specs and not b.startswith("seat:"):
                    raise ValueError("请选择本届已登记的模型")
                if b.startswith("seat:") and (events.is_qa(b[5:]) or event["entrants"].get(b[5:],{}).get("state")!="created"):
                    raise ValueError("席位不属于本届有效名单")
        resolved_pairs = [(str(event_assets / model_specs[b]), b) if event_assets and b in model_specs
                          else self._resolve_spec_pair(b) for b in bots]
        if event and league:
            hashes={b[5:]:events._model_hashes(Path(r)) for r,b in resolved_pairs if b.startswith("seat:")}
            if resume and any(hashes[n]!=event["entrants"][n].get("frozen_submission") for n in hashes):
                raise ValueError("恢复比赛时模型发生变化")
        resolved_bots = [r for r, _ in resolved_pairs]
        if league:
            for resolved, public in resolved_pairs:
                if not public.startswith("builtin:"):
                    verify_training_receipt(resolved, data_dir=self.data_dir)
        spec_labels = {r: pub for r, pub in resolved_pairs}
        job_id = uuid.uuid4().hex[:10]
        job = {
            "job_id": job_id,
            "tournament_id": safe_name,
            "event_id": event_id,
            "league": league,
            "status": "running",
            "started_at": time.time(),
            "error": None,
        }
        stop = threading.Event()
        with self._jobs_lock:
            if any(j["status"] == "running" for j in self._jobs.values()):
                raise ValueError("已有赛事在运行，请等待结束")
            if league and event and not resume:
                events.bind_run(self.root,event_id,safe_name,wanted,hashes,request=dict(req,name=safe_name,event_id=event_id,bots=bots))
            self._jobs[job_id] = job
            self._stops[job_id] = stop

        def progress(state):
            with self._jobs_lock:
                self._jobs[job_id]["live"] = state

        def _worker() -> None:
            acquired=False
            try:
                with (events.run_lease(self.root,safe_name) if league and event else nullcontext()):
                    acquired=True
                    if league and not (out_dir/"league.pending").exists():
                        out_dir.mkdir(parents=True, exist_ok=True)
                        with (out_dir/"league.pending").open("x", encoding="utf8") as handle:
                            json.dump(dict(req,name=safe_name,event_id=event_id,bots=bots), handle, ensure_ascii=False)
                    if league:
                        import subprocess
                        import sys
                        for resolved, public in resolved_pairs:
                            if public.startswith("builtin:"):
                                continue
                            if stop.is_set():
                                with self._jobs_lock:
                                    job["status"] = "aborted"
                                return
                            job["phase"] = "验收 " + public
                            check = subprocess.run([sys.executable, "-I", "-m", "bvn_arena.cli", "validate",
                                                    resolved, "--track", "pure_rl"], capture_output=True,
                                                   timeout=120, encoding="utf8", errors="replace",
                                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                            if check.returncode:
                                raise ValueError(f"{public} 验收失败 {(check.stderr or check.stdout)[-400:]}")
                    job["phase"] = "恢复已完成对局" if resume else "启动裁判"
                    runner = TournamentRunner(
                        resume=bool(resume),
                        bots=resolved_bots,
                        fighters=fighters,
                        seeds_per_pair=seeds,
                        track=track,
                        isolated=True,
                        output_dir=self.results_dir / safe_name,
                        save_replays=6,
                        data_dir=self.data_dir,
                        spec_labels=spec_labels,
                        maps=resolved_maps,
                        workers=workers,
                        replay_mode=replay_mode,
                        anchor=anchor,
                        event_id=event_id,
                    )
                    result = runner.run(progress=progress, abort=stop.is_set)
                    if league and result["status"] == "finished":
                        if event:
                            events.finish_run(self.root,event_id,safe_name)
                        (out_dir/"league.pending").unlink(missing_ok=True)
                    elif league and event:
                        events.mark_run(self.root,event_id,safe_name,"aborted")
                    with self._jobs_lock:
                        self._jobs[job_id]["status"] = "aborted" if result["status"] == "aborted" else "done"
                        self._jobs[job_id]["finished_at"] = time.time()
            except Exception as exc:
                if acquired and league and event:
                    events.mark_run(self.root,event_id,safe_name,"error")
                with self._jobs_lock:
                    self._jobs[job_id]["status"] = "error"
                    self._jobs[job_id]["error"] = str(exc)
            finally:
                with self._jobs_lock:
                    self._stops.pop(job_id, None)

        threading.Thread(target=_worker, daemon=True).start()
        return job

    # ==================== REAL-TIME PLAY VS AI ====================
    def _prune_stale_play_sessions(self) -> None:
        now = time.time()
        stale = [sid for sid, s in self._play_sessions.items() if now - s["last_used"] > 600.0]
        for sid in stale:
            self._play_sessions.pop(sid, None)

    def start_play_session(self, req: dict[str, Any]) -> dict[str, Any]:
        f1 = str(req.get("p1_fighter", "ichigo"))
        f2 = str(req.get("p2_fighter", "naruto"))
        if f1 not in ROSTER or f2 not in ROSTER:
            raise ValueError("Invalid fighter selection")
        seed = _integer_option(req, "seed", 42, 0, (1 << 64) - 1)
        delay = _integer_option(req, "obs_delay_frames", DEFAULT_OBS_DELAY_FRAMES, 0, 60)
        map_id = str(req.get("map_id") or "seireitei").strip()
        resolve_map_pool(map_id, data_dir=self.data_dir)
        event = events.resolve_event(self.root,req.get("event_id"))
        p2_resolved, _ = self._practice_spec(str(req.get("p2_spec", self._lineup(event)[0].spec)),event)
        ai_bot = load_bot_from_spec(p2_resolved)
        sig = inspect.signature(ai_bot.act)
        params = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        accepts_mask = len(params) >= 2 or any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )

        is_practice_dummy = p2_resolved.strip().lower() == "builtin:l0"
        wins_needed = 1 if is_practice_dummy else _integer_option(req, "series_wins", 2, 1, 5)
        initial_qi = _integer_option(req, "initial_qi", 100 if is_practice_dummy else int(self.rules["initial_qi"]), 0, 300)
        # The native constructor reads the entire bundle eagerly. Keep local
        # keyboard duels separate from the competition rules and receipt hashes.
        with tempfile.TemporaryDirectory(prefix="bvn-live-") as tmp:
            root = Path(tmp)
            (root / "rules").mkdir()
            rules = dict(
                self.rules,
                ruleset_id="arena_live_v2",
                initial_qi=initial_qi,
                training_mode=is_practice_dummy,
            )
            (root / "rules/sports_v1.json").write_text(json.dumps(rules), encoding="utf-8")
            for folder in ("fighters", "maps"):
                for source in (self.data_dir / folder).rglob("*.json"):
                    dest = root / source.relative_to(self.data_dir)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, dest)
            env = BvnDualEnv(
                p1_fighter=f1, p2_fighter=f2, data_dir=root, obs_delay_frames=delay,
                mirror_p2=True, record_replay=True, seed=seed, map_id=map_id,
            )
        o1, o2 = env.reset(seed=seed)
        ai_bot.reset(f2, f1, side=1, seed=seed)
        initial_replay = json.loads(env.export_replay_json("真人玩家 (P1)", ai_bot.name))
        sid = uuid.uuid4().hex[:12]
        with self._play_lock:
            self._prune_stale_play_sessions()
            self._play_sessions[sid] = {
                "env": env,
                "bot": ai_bot,
                "p1_fighter": f1,
                "p2_fighter": f2,
                "seed": seed,
                "wins_needed": wins_needed,
                "round_number": 1,
                "series_score": [0, 0],
                "carry_qi": [float(initial_qi), float(initial_qi)],
                "watchdog": None if is_practice_dummy else self.rules["stall_watchdog_frames"],
                "last_damage": 0,
                "round_replays": [],
                "accepts_mask": accepts_mask,
                "obs_p2": o2,
                "done": False,
                "last_used": time.time(),
                "start_after": None,  # monotonic; unset until the player confirms readiness
            }
        return {
            "session_id": sid,
            "replay": initial_replay,
            "phase": "waiting_ready",
            "round_number": 1,
            "wins_needed": wins_needed,
            "series_score": [0, 0],
        }

    @staticmethod
    def _play_gate(sess: dict[str, Any]) -> dict[str, Any]:
        deadline = sess["start_after"]
        if deadline is None:
            return {"phase": "waiting_ready", "remaining_ms": None}
        ms = max(0, math.ceil((deadline - time.monotonic()) * 1000))
        return {"phase": "countdown" if ms else "playing", "remaining_ms": ms}

    def ready_play_session(self, req: dict[str, Any]) -> dict[str, Any]:
        """Idempotent. Waiting, decoding, and countdown are NOT game frames."""
        sid = str(req.get("session_id", ""))
        with self._play_lock:
            sess = self._play_sessions.get(sid)
            if sess is None:
                raise ValueError("Play session expired or not found")
            sess["last_used"] = time.time()
            if sess["start_after"] is None:
                sess["start_after"] = time.monotonic() + LIVE_READY_COUNTDOWN_MS / 1000
            return {**self._play_gate(sess), "countdown_ms": LIVE_READY_COUNTDOWN_MS}

    def step_play_session(self, req: dict[str, Any]) -> dict[str, Any]:
        sid = str(req.get("session_id", ""))
        action = _integer_option(req, "action", 0, 0, NUM_ACTIONS - 1)
        steps = _integer_option(req, "steps", 2, 1, 6)
        # A keyboard tap may last just one frame. Legacy callers repeat one action.
        second = _integer_option(req, "second_action", action, 0, NUM_ACTIONS - 1)
        if "second_action" in req and steps != 2:
            raise ValueError("second_action requires two steps")
        with self._play_lock:
            sess = self._play_sessions.get(sid)
            if sess is None:
                raise FileNotFoundError("Play session expired or not found")
            sess["last_used"] = time.time()
            env: BvnDualEnv = sess["env"]
            gate = self._play_gate(sess)
            if gate["phase"] != "playing":
                # Crucially do not call bot.act(), env.step(), or enqueue the rejected input.
                return {**gate, "frames": [], "done": False}
            bot = sess["bot"]
            frames: list[dict[str, Any]] = []
            done = bool(sess["done"])
            # The same 3/4 input steers Uryuu's active air shot but jumps from
            # neutral. Physics (including landing on a platform) can end the
            # shot between two frames of one human input packet.
            aim_cast = None
            if steps == 2 and action == second and action in (3, 4):
                first = json.loads(env.current_snapshot_json())["fighters"][0]
                if first["roster_index"] == 3 and first["state"] == 5 and first["current_move_name"] in (
                    "air_attack", "air_ranged", "air_bisha"
                ):
                    aim_cast = first["cast_id"]
            stalled = False
            for frame_index in range(steps):
                if done:
                    break
                _, m2 = env.action_masks()
                a2 = bot.act(sess["obs_p2"], m2) if sess["accepts_mask"] else bot.act(sess["obs_p2"])
                ok, a2, error = validate_strict_action(a2)
                if not ok:
                    self._play_sessions.pop(sid, None)
                    raise ValueError(f"Invalid live AI action: {error}")
                human_action = action if frame_index == 0 else second
                if frame_index and aim_cast is not None:
                    now = frames[-1]["fighters"][0]
                    if now["state"] != 5 or now["cast_id"] != aim_cast:
                        human_action = 0
                _, o2, _, _, done, info = env.step(human_action, a2)
                if info["damage_dealt_p1"] or info["damage_dealt_p2"]:
                    sess["last_damage"] = info["frame"]
                if not done and sess["watchdog"] and info["frame"] - sess["last_damage"] >= sess["watchdog"]:
                    done = stalled = True
                sess["obs_p2"] = o2
                frames.append(json.loads(env.current_snapshot_json()))

            st = env.stats()
            wins_needed = int(sess.get("wins_needed", 1))
            cur_round = int(sess.get("round_number", 1))
            score = sess.setdefault("series_score", [0, 0])

            if not done:
                return {
                    "frames": frames,
                    "done": False,
                    "round_done": False,
                    "round_number": cur_round,
                    "wins_needed": wins_needed,
                    "series_score": list(score),
                    "stats": st,
                }

            # Round finished: record round score & end-of-round qi for BO3 carryover
            round_winner = 0 if stalled else int(st.get("winner", 0))
            if round_winner == 1:
                score[0] += 1
            elif round_winner == 2:
                score[1] += 1
            carry_qi = [float(st["p1_qi"]), float(st["p2_qi"])]
            sess["carry_qi"] = carry_qi
            series_done = stalled or max(score) >= wins_needed or cur_round >= 2 * wins_needed - 1

            if not series_done:
                sess["round_replays"].append(json.loads(env.export_replay_json("真人玩家 (P1)", bot.name)))
                next_round = cur_round + 1
                sess["round_number"] = next_round
                sess["last_damage"] = 0
                next_seed = int(sess["seed"]) + next_round - 1
                _, o2 = env.reset(
                    seed=next_seed,
                    initial_qi_p1=carry_qi[0],
                    initial_qi_p2=carry_qi[1],
                )
                bot.reset(sess["p2_fighter"], sess["p1_fighter"], side=1, seed=next_seed)
                sess["obs_p2"] = o2
                sess["done"] = False
                sess["start_after"] = time.monotonic() + LIVE_ROUND_TRANSITION_MS / 1000
                next_replay = json.loads(env.export_replay_json("真人玩家 (P1)", bot.name))
                return {
                    "frames": frames,
                    "done": False,
                    "round_done": True,
                    "round_winner": round_winner,
                    "round_number": next_round,
                    "wins_needed": wins_needed,
                    "series_score": list(score),
                    "carry_qi": carry_qi,
                    "countdown_ms": LIVE_ROUND_TRANSITION_MS,
                    "next_replay": next_replay,
                    "stats": st,
                }

            sess["done"] = True
            series_winner = score.index(wins_needed) + 1 if wins_needed in score else 0
            final_replay = json.loads(env.export_replay_json("真人玩家 (P1)", bot.name))
            if stalled:
                st.update(winner=0, finish_reason="technical_abort_no_damage")
                final_replay["stats"].update(winner=0, finish_reason="technical_abort_no_damage")
            out: dict[str, Any] = {
                "frames": frames,
                "done": True,
                "round_done": True,
                "series_done": True,
                "round_winner": round_winner,
                "series_winner": series_winner,
                "round_number": cur_round,
                "wins_needed": wins_needed,
                "series_score": list(score),
                "carry_qi": carry_qi,
                "stats": st,
                "replay": final_replay,
            }
            self._play_sessions.pop(sid, None)
            return out

    def stop_play_session(self, req: dict[str, Any]) -> dict[str, Any]:
        sid = str(req.get("session_id", ""))
        with self._play_lock:
            sess = self._play_sessions.pop(sid, None)
            if sess is None or req.get("discard") is True:
                return {"stopped": True}
            env: BvnDualEnv = sess["env"]
            bot = sess["bot"]
            return {
                "stopped": True,
                "replay": json.loads(env.export_replay_json("真人玩家 (P1)", bot.name)),
            }

    def stop_job(self, job_id):
        with self._jobs_lock:
            stop = self._stops.get(job_id)
            if stop is None:
                raise ValueError("No running job for that ID")
            stop.set()
            return {"status": "stopping"}

    def get_job_status(self, job_id: str) -> dict[str, Any]:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if not job:
                raise FileNotFoundError(f"Unknown job_id: {job_id}")
            return dict(job)

    def list_active_jobs(self) -> list[dict[str, Any]]:
        with self._jobs_lock:
            return [dict(j) for j in self._jobs.values() if j.get("status") == "running"]


def make_handler(service: ArenaHubService):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # keep desktop stderr quiet

        def _send_bytes(
            self,
            code: int,
            body: bytes,
            content_type: str,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, body, "application/json; charset=utf-8")

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise ValueError(f"Invalid JSON request body: {exc}") from exc
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object")
            return data

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                if path in ("/", "/index.html", "/dashboard.html"):
                    html_path = service.viewer_dir / "dashboard.html"
                    self._send_bytes(
                        HTTPStatus.OK,
                        html_path.read_bytes(),
                        "text/html; charset=utf-8",
                    )
                    return
                if path.startswith("/assets/"):
                    rel = urllib.parse.unquote(path[len("/assets/"):]).lstrip("/")
                    assets_root = (service.viewer_dir / "assets").resolve()
                    target = (assets_root / rel).resolve()
                    try:
                        target.relative_to(assets_root)
                    except ValueError:
                        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden asset path"})
                        return
                    if not target.is_file():
                        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Asset not found: {rel}"})
                        return
                    ext = target.suffix.lower()
                    ctype = {
                        ".png": "image/png",
                        ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg",
                        ".mp3": "audio/mpeg",
                        ".wav": "audio/wav",
                        ".json": "application/json; charset=utf-8",
                    }.get(ext, "application/octet-stream")
                    self._send_bytes(
                        HTTPStatus.OK,
                        target.read_bytes(),
                        ctype,
                        cache_control="public, max-age=3600",
                    )
                    return
                if path == "/api/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {"ok": True, "project_root": str(service.root), "roster": list(ROSTER)},
                    )
                    return
                if path == "/api/events":
                    self._send_json(HTTPStatus.OK, events.summary(service.root))
                    return
                if path == "/api/preflight":
                    eid=urllib.parse.parse_qs(parsed.query).get("event_id",[None])[0]
                    self._send_json(HTTPStatus.OK,service.preflight(eid))
                    return
                if path == "/api/friendlies":
                    self._send_json(HTTPStatus.OK,service.friendlies())
                    return
                if path == "/api/training":
                    event=events.resolve_event(service.root,urllib.parse.parse_qs(parsed.query).get("event_id",[None])[0])
                    eid=event["event_id"] if event else None
                    self._send_json(HTTPStatus.OK, {"event_id":eid,"training": list(catalog(service.root, service.data_dir,eid))})
                    return
                if path == "/api/bots":
                    self._send_json(HTTPStatus.OK, service.list_bots(urllib.parse.parse_qs(parsed.query).get("event_id",[None])[0]))
                    return
                if path == "/api/maps":
                    self._send_json(HTTPStatus.OK, service.list_maps())
                    return
                if path.startswith("/api/input-stats/"):
                    self._send_json(HTTPStatus.OK, service.input_stats(urllib.parse.unquote(path.removeprefix("/api/input-stats/"))))
                    return
                if path.startswith("/api/coverage/"):
                    self._send_json(HTTPStatus.OK, service.coverage(urllib.parse.unquote(path[14:])))
                    return
                if path == "/api/tournaments":
                    self._send_json(HTTPStatus.OK, service.list_tournaments(urllib.parse.parse_qs(parsed.query).get("event_id",[None])[0]))
                    return
                if path.startswith("/api/tournaments/"):
                    t_id = urllib.parse.unquote(path.split("/api/tournaments/", 1)[1])
                    qs = urllib.parse.parse_qs(parsed.query)
                    exclude_raw = qs.get("exclude", [])
                    exclude_bots = [x for item in exclude_raw for x in item.split(",") if x.strip()]
                    only_raw = qs.get("only", [])
                    include_bots = [x for item in only_raw for x in item.split(",") if x.strip()]
                    anchor = (qs.get("anchor", [""])[0] or "").strip() or None
                    boot_str = (qs.get("bootstrap", ["300"])[0] or "300").strip()
                    boot = max(0, min(2000, int(boot_str))) if boot_str.isdigit() else 300
                    self._send_json(
                        HTTPStatus.OK,
                        service.get_tournament(
                            t_id,
                            exclude_bots=exclude_bots or None,
                            include_bots=include_bots or None,
                            anchor=anchor,
                            bootstrap=boot,
                        ),
                    )
                    return
                if path == "/api/tournament/active":
                    self._send_json(HTTPStatus.OK, {"jobs": service.list_active_jobs()})
                    return
                if path.startswith("/api/tournament/status/"):
                    job_id = urllib.parse.unquote(path.split("/api/tournament/status/", 1)[1])
                    self._send_json(HTTPStatus.OK, service.get_job_status(job_id))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json_body()
                if path in ("/api/replay", "/api/exhibition"):
                    replay_json = service.get_or_generate_replay(body)
                    self._send_bytes(
                        HTTPStatus.OK,
                        replay_json.encode("utf-8"),
                        "application/json; charset=utf-8",
                    )
                    return
                if path == "/api/events":
                    events.mutate(service.root,body.get("action"),body.get("event_id"),data_dir=service.data_dir,
                        seat_id=body.get("seat_id"),model_label=body.get("model_label"),model_version=body.get("model_version"),conversation_id=body.get("conversation_id"))
                    self._send_json(HTTPStatus.OK,events.summary(service.root))
                    return
                if path == "/api/friendly":
                    self._send_json(HTTPStatus.OK,service.friendly(body))
                    return
                if path == "/api/tournament/stop":
                    self._send_json(HTTPStatus.OK, service.stop_job(str(body.get("job_id", ""))))
                    return
                if path == "/api/tournament/run":
                    job = service.start_tournament_job(body)
                    self._send_json(HTTPStatus.OK, job)
                    return
                if path == "/api/play/start":
                    # Reject stale dashboards before allocating a bot or a playable room.
                    if body.get("input_protocol") != 3:
                        raise ValueError("对战页面仍使用旧版输入规则。请关闭旧窗口，重新打开更新后的竞技场。")
                    self._send_json(HTTPStatus.OK, service.start_play_session(body))
                    return
                if path == "/api/play/ready":
                    self._send_json(HTTPStatus.OK, service.ready_play_session(body))
                    return
                if path == "/api/play/step":
                    self._send_json(HTTPStatus.OK, service.step_play_session(body))
                    return
                if path == "/api/play/stop":
                    self._send_json(HTTPStatus.OK, service.stop_play_session(body))
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return DashboardHandler


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    project_root: Path | None = None,
) -> None:
    service = ArenaHubService(project_root=project_root)
    server = ThreadingHTTPServer((host, port), make_handler(service))
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"[BVN AI Arena Hub] Listening at {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    p = argparse.ArgumentParser(description="BVN AI Arena Local Esports Hub Server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--project-root", type=Path, default=None)
    p.add_argument("--open", action="store_true")
    args = p.parse_args()
    run_server(host=args.host, port=args.port, open_browser=args.open, project_root=args.project_root)


if __name__ == "__main__":
    main()
