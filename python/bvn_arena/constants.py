import json
from enum import IntEnum
from pathlib import Path

OBS_DIM = 84
NUM_ACTIONS = 21
ROSTER = ("ichigo", "naruto", "sasuke", "uryuu")

# Two official public training/open maps from original BVN; remaining 6 stay in data/maps/hidden/
# for official blind competition reveal.
PUBLIC_MAPS = ("shumatsu_no_tani", "seireitei")
HIDDEN_MAPS = ("las_noches", "konoha_mura", "konoha_roof", "karakura", "uchiha_mura", "snowfield")
ALL_MAPS = PUBLIC_MAPS + HIDDEN_MAPS
DEFAULT_MAP_ID = "standard_arena"

MAP_NAMES = {
    "standard_arena": "标准竞技场",
    "shumatsu_no_tani": "终结之谷",
    "seireitei": "瀞灵廷",
    "las_noches": "虚夜宫",
    "konoha_mura": "木叶村",
    "konoha_roof": "木叶屋顶",
    "karakura": "空座町",
    "uchiha_mura": "宇智波村",
    "snowfield": "雪原",
}

FIGHTER_NAMES = {
    "ichigo": "黑崎·一护",
    "naruto": "漩涡·鸣人",
    "sasuke": "宇智波·佐助",
    "uryuu": "石田·雨龙",
}


class Action(IntEnum):
    NOOP = 0
    MOVE_LEFT = 1
    MOVE_RIGHT = 2
    JUMP = 3
    JUMP_DOWN = 4
    GUARD = 5
    DASH = 6
    ATTACK = 7
    SKILL_DOWN = 8
    SKILL_UP = 9
    RANGED = 10
    SKILL_SPECIAL_DOWN = 11
    SKILL_SPECIAL_UP = 12
    THROW = 13
    BISHA = 14
    BISHA_UP = 15
    BISHA_SUPER = 16
    GHOST_RISE = 17
    ESCAPE = 18
    GHOST_DOWN = 19
    THROW_SKILL = 20


ACTION_NAMES = [a.name for a in Action]

# Canonical feature indices for the 84-dim observation vector (horizontally mirrored for P2).
# Self features (4..31) are 0-frame delay; Opponent features (32..59) and enemy projectiles
# are delayed by obs_delay_frames (default 15 frames = 0.25s).
OBS_INDEX = {
    "time_remaining_ratio": 0,
    "obs_delay_sec": 1,
    "rel_dx": 2,
    "rel_dy": 3,
    # Self (0-frame delay)
    "self_x": 4,
    "self_y": 5,
    "self_vx": 6,
    "self_vy": 7,
    "self_facing": 8,
    "self_hp_ratio": 9,
    "self_stamina_ratio": 10,
    "self_stamina_overload": 11,
    "self_qi_ratio": 12,
    "self_can_ghost_step": 13,
    "self_can_escape": 14,
    "self_escape_cd_ratio": 15,
    "self_on_ground": 16,
    "self_jumps_left": 17,
    "self_state": 18,
    "self_state_frame": 19,
    "self_stun_remaining": 20,
    "self_invuln_frames": 21,
    "self_in_counter": 22,
    "self_move_id": 23,
    "self_move_rem": 24,
    "self_move_connected": 25,
    "self_combo_hits_taken": 26,
    "self_combo_stun_meter": 27,
    "self_id_onehot_start": 28,  # 28..31
    # Opponent (delayed by 0.25s = 15 frames)
    "opp_x": 32,
    "opp_y": 33,
    "opp_vx": 34,
    "opp_vy": 35,
    "opp_facing": 36,
    "opp_hp_ratio": 37,
    "opp_stamina_ratio": 38,
    "opp_stamina_overload": 39,
    "opp_qi_ratio": 40,
    "opp_can_ghost_step": 41,
    "opp_can_escape": 42,
    "opp_escape_cd_ratio": 43,
    "opp_on_ground": 44,
    "opp_jumps_left": 45,
    "opp_state": 46,
    "opp_state_frame": 47,
    "opp_stun_remaining": 48,
    "opp_invuln_frames": 49,
    "opp_in_counter": 50,
    "opp_move_id": 51,
    "opp_move_rem": 52,
    "opp_move_connected": 53,
    "opp_combo_hits_taken": 54,
    "opp_combo_stun_meter": 55,
    "opp_id_onehot_start": 56,  # 56..59
    # Projectiles: 4 slots x 6 floats [active, is_enemy, rel_dx, rel_dy, vx, vy]
    "proj_start": 60,  # 60..83
}


def default_data_dir() -> Path:
    """Resolve canonical data from this installation, never from the caller's working directory."""
    module_dir = Path(__file__).resolve().parent
    # Maturin editable/source layout: <checkout>/python/bvn_arena/constants.py.
    # Prefer the checkout over any stale _resources mirror dropped by maturin develop.
    checkout = module_dir.parent.parent
    if (
        module_dir.parent.name == "python"
        and (checkout / "pyproject.toml").is_file()
        and (checkout / "data" / "rules" / "sports_v1.json").is_file()
    ):
        return checkout / "data"
    packaged = module_dir / "_resources" / "data"
    if (packaged / "rules" / "sports_v1.json").is_file():
        return packaged
    raise FileNotFoundError("bvn-ai-arena installation is missing its packaged rules; reinstall it.")


def competition_rules(data_dir=None):
    root = Path(data_dir) if data_dir else default_data_dir()
    return json.loads((root / "rules" / "sports_v1.json").read_text(encoding="utf-8"))


def list_available_maps(data_dir=None, *, include_hidden: bool = False) -> list[dict]:
    """Return metadata dicts for available maps (public maps always first, hidden only when requested)."""
    root = Path(data_dir) if data_dir else default_data_dir()
    maps_dir = root / "maps"
    seen: set[str] = set()
    out: list[dict] = []
    ordered: list[tuple[Path, str]] = [
        (maps_dir / f"{mid}.json", "public") for mid in PUBLIC_MAPS
    ]
    if include_hidden:
        ordered.extend((maps_dir / "hidden" / f"{mid}.json", "hidden") for mid in HIDDEN_MAPS)
    # Include legacy standard_arena only if explicitly present and not already listed
    if (maps_dir / f"{DEFAULT_MAP_ID}.json").is_file():
        ordered.append((maps_dir / f"{DEFAULT_MAP_ID}.json", "legacy"))
    for path, pool in ordered:
        if not path.is_file():
            continue
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        mid = str(cfg["map_id"])
        if mid in seen:
            continue
        seen.add(mid)
        out.append(
            {
                "map_id": mid,
                "name": str(cfg.get("name") or MAP_NAMES.get(mid, mid)),
                "short_name": MAP_NAMES.get(mid, mid),
                "pool": pool,
                "width": float(cfg["width"]),
                "ceiling_y": float(cfg["ceiling_y"]),
                "platforms_count": len(cfg.get("platforms", [])),
            }
        )
    return out


def resolve_map_pool(spec: str | list[str] | tuple[str, ...] | None, data_dir=None) -> tuple[str, ...]:
    """Resolve map pool specification ('public', 'hidden', 'all', or comma-separated IDs)."""
    root = Path(data_dir) if data_dir else default_data_dir()
    maps_dir = root / "maps"
    available_public = tuple(mid for mid in PUBLIC_MAPS if (maps_dir / f"{mid}.json").is_file())
    available_hidden = tuple(mid for mid in HIDDEN_MAPS if (maps_dir / "hidden" / f"{mid}.json").is_file())
    if spec is None or spec == "" or spec == "default":
        return available_public if available_public else (DEFAULT_MAP_ID,)
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key == "public":
            if not available_public:
                raise ValueError("No public maps found in data/maps/")
            return available_public
        if key == "hidden":
            if not available_hidden:
                raise ValueError("No hidden competition maps found in data/maps/hidden/")
            return available_hidden
        if key == "all":
            combined = available_public + available_hidden
            if not combined:
                raise ValueError("No maps found")
            return combined
        raw = [part.strip() for part in spec.split(",") if part.strip()]
    else:
        raw = [str(part).strip() for part in spec if str(part).strip()]
    if not raw:
        raise ValueError("Map pool cannot be empty")
    if len(set(raw)) != len(raw):
        raise ValueError("Map pool contains duplicate map IDs")
    valid = set(available_public) | set(available_hidden)
    if (maps_dir / f"{DEFAULT_MAP_ID}.json").is_file():
        valid.add(DEFAULT_MAP_ID)
    for mid in raw:
        if mid not in valid:
            raise ValueError(f"Unknown or unavailable map_id '{mid}'. Available: {sorted(valid)}")
    return tuple(raw)


RULES = competition_rules()
DEFAULT_OBS_DELAY_FRAMES = RULES["obs_delay_frames"]
DECISION_TIMEOUT_MS = RULES["decision_timeout_ms"]
