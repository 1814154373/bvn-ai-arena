"""Strong-Benchmark Masked-PPO (GRU + TBPTT) Trainer for BVN AI Arena `sports_v5`.

Single continuous BudgetedVecEnv training session with:
  * Dense KO-aligned reward shaping (net damage, optional spacing, anti-stall, time cost,
    terminal win/loss/draw terms) with curriculum annealing of the shaping terms.
  * 3-stage automatic curriculum:
      Stage 1  fundamentals vs L1_SPAM_ATTACK / L1_SPAM_RANGED / L2 / VERY_HARD
      Stage 2  mid-tier assault vs HELL / L3 / VERY_HARD / L1_SPAM_ATTACK + early self-play
      Stage 3  PFSP historical self-play league + anti-forgetting anchors
  * Recurrent GRU actor-critic (hidden 256) trained with TBPTT (seq_len 32) and strict
    episode-boundary hidden-state resets.
  * Periodic small-sample evaluation and an optional full final matrix.
  * Native single-file ONNX export (external_data=False) + manifest + official receipt.

Run through the official job wrapper from the repository root, e.g.:

  .\\.venv\\Scripts\\python.exe -m bvn_arena.training_job --log-dir results/train_strong_benchmark -- ^
      .\\.venv\\Scripts\\python.exe starter_kit/train_strong_benchmark.py ^
      --name strong_rl_benchmark --out-dir submissions ^
      --artifacts-dir results/train_strong_benchmark ^
      --num-envs 64 --rollout-len 256 --total-steps 10485760 --seed 20261227
"""

from __future__ import annotations

import time

_COMMAND_STARTED = time.perf_counter() if __name__ == "__main__" else None

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import sys
from collections import deque
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from bvn_arena import (
    DEFAULT_OBS_DELAY_FRAMES,
    NUM_ACTIONS,
    RULES,
    OBS_DIM,
    OBS_INDEX,
    ROSTER,
    BudgetedVecEnv,
    BvnDualEnv,
    BvnVecEnv,
    SandboxedBotWrapper,
    TrainingBudgetExhausted,
    load_bot_from_spec,
)
if __name__ == "__main__" and not __package__:
    from drills import compile_drills, Signals
else:
    from starter_kit.drills import compile_drills, Signals

from bvn_arena.bot_api import submission_identity
from bvn_arena.budget import compute_file_sha256


# --------------------------------------------------------------------------- #
# Seeding / network
# --------------------------------------------------------------------------- #
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed & 0xFFFFFFFF)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def read_head(layer, features, obs, split):
    output = layer(features)
    if not split:
        return output
    start = OBS_INDEX["self_id_onehot_start"]
    identity = obs[..., start:start + len(ROSTER)]
    return (output.unflatten(-1, (len(ROSTER), -1)) * identity.unsqueeze(-1)).sum(-2)


class GruActorCritic(nn.Module):
    """GRU actor-critic with a LayerNorm/Tanh encoder. Compatible with OnnxPolicyBot."""

    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden: int = 256, split=False) -> None:
        super().__init__()
        self.hidden_size = hidden
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.split = split
        heads = len(ROSTER) if split else 1
        self.actor = nn.Linear(hidden, num_actions * heads)
        self.critic = nn.Linear(hidden, heads)
        # Small orthogonal-ish init for stable PPO.
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_size, device=device, dtype=torch.float32)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h is None:
            h = self.init_hidden(x.shape[0], x.device)
        enc = self.encoder(x).unsqueeze(1)
        out, h_next = self.gru(enc, h)
        feat = out.squeeze(1)
        return (read_head(self.actor, feat, x, self.split),
                read_head(self.critic, feat, x, self.split).squeeze(-1), h_next)

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Fuse contiguous recurrent steps. A terminal frame resets only its own
        # row before the following frame, including inside padded TBPTT chunks.
        x = self.encoder(obs_seq)
        cuts = (done_seq[:, :-1] > 0.5).any(dim=0).nonzero().flatten().tolist()
        parts, h, start = [], h_init, 0
        for end in [i + 1 for i in cuts] + [x.shape[1]]:
            out, h = self.gru(x[:, start:end].contiguous(), h)
            parts.append(out)
            if end < x.shape[1]:
                h = h.masked_fill((done_seq[:, end-1] > 0.5)[None, :, None], 0.)
            start = end
        features = torch.cat(parts, dim=1)
        return (read_head(self.actor, features, obs_seq, self.split),
                read_head(self.critic, features, obs_seq, self.split).squeeze(-1))


def apply_action_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -torch.inf)


# --------------------------------------------------------------------------- #
# ONNX export (single-file, embedded weights)
# --------------------------------------------------------------------------- #
class GruActorOnnx(nn.Module):
    def __init__(self, m: GruActorCritic) -> None:
        super().__init__()
        self.encoder = m.encoder
        self.gru = m.gru
        self.actor = m.actor
        self.split = m.split

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.encoder(obs).unsqueeze(1)
        out, h_out = self.gru(enc, h_in)
        return read_head(self.actor, out.squeeze(1), obs, self.split), h_out


def export_onnx(
    state_dict: dict[str, torch.Tensor],
    out_dir: Path,
    bot_name: str,
    hidden: int,
    deterministic: bool,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = GruActorCritic(OBS_DIM, NUM_ACTIONS, hidden=hidden, split=state_dict["actor.weight"].shape[0] != NUM_ACTIONS)
    model.load_state_dict({k: v.cpu() for k, v in state_dict.items()})
    model.eval()
    wrapper = GruActorOnnx(model).eval()
    onnx_path = out_dir / "policy.onnx"
    dummy_obs = torch.zeros(1, OBS_DIM, dtype=torch.float32)
    dummy_h = torch.zeros(1, 1, hidden, dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h),
        str(onnx_path),
        input_names=["obs", "h_in"],
        output_names=["logits", "h_out"],
        verbose=False,
        external_data=False,
        opset_version=18,
    )
    # Verify there are no external sidecar files.
    sidecars = [p.name for p in out_dir.iterdir() if p.suffix in (".data", ".onnx.data")]
    if sidecars:
        raise RuntimeError(f"ONNX export produced external data files: {sidecars}")
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": bot_name,
                "type": "onnx",
                "num_actions": NUM_ACTIONS,
                "ruleset_id": RULES["ruleset_id"],
                "model_path": "policy.onnx",
                "deterministic": deterministic,
                "mask_invalid_actions": True,
                "arch": "gru",
                "hidden": hidden,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return onnx_path


# --------------------------------------------------------------------------- #
# PPO update (TBPTT-GRU)
# --------------------------------------------------------------------------- #
def ppo_update_gru_tbptt(
    model: GruActorCritic,
    optimizer: torch.optim.Optimizer,
    obs_buf: np.ndarray,
    mask_buf: np.ndarray,
    act_buf: np.ndarray,
    logp_buf: np.ndarray,
    done_buf: np.ndarray,
    h_buf: np.ndarray,
    adv: np.ndarray,
    ret: np.ndarray,
    device: torch.device,
    args: argparse.Namespace,
    ent_coef: float,
    sampling_bias: torch.Tensor | None = None,
    loss_weights=None,
) -> dict[str, float]:
    t_total, n_envs = act_buf.shape
    if not t_total:
        return {"skipped": 1.0}
    seq_len = min(t_total, int(args.seq_len))
    n_chunks = math.ceil(t_total / seq_len)
    t_use = n_chunks * seq_len
    n_seqs = n_chunks * n_envs

    def to_seqs(arr: np.ndarray) -> torch.Tensor:
        trimmed = arr
        if t_use > t_total:
            trimmed = np.pad(arr, [(0, t_use - t_total)] + [(0, 0)] * (arr.ndim - 1))
        tail_shape = trimmed.shape[2:]
        reshaped = trimmed.reshape(n_chunks, seq_len, n_envs, *tail_shape)
        transposed = np.swapaxes(reshaped, 1, 2).reshape(n_seqs, seq_len, *tail_shape)
        return torch.from_numpy(np.ascontiguousarray(transposed)).to(device)

    s_obs = to_seqs(obs_buf)
    frame_weights = None
    if loss_weights is not None:
        start = OBS_INDEX["self_id_onehot_start"]
        frame_weights = s_obs[..., start:start+len(ROSTER)] @ s_obs.new_tensor(loss_weights)
    s_mask = to_seqs(mask_buf)
    s_act = to_seqs(act_buf)
    s_logp = to_seqs(logp_buf)
    s_done = to_seqs(done_buf)
    s_adv = to_seqs(adv)
    s_ret = to_seqs(ret)
    # Right padding must never contribute to the statistics or any PPO loss.
    valid = to_seqs(np.ones((t_total, n_envs), dtype=bool)) if t_use != t_total else None
    real_adv = s_adv if valid is None else s_adv[valid]
    if args.decision_only:
        decisions = s_mask.sum(-1) > 1
        selected = s_adv[decisions if valid is None else decisions & valid]
        if selected.numel():
            real_adv = selected
    adv_mean = real_adv.mean()
    adv_std = real_adv.std(unbiased=False) + 1e-8
    s_adv = (s_adv - adv_mean) / adv_std

    h_starts = h_buf[:t_use:seq_len].reshape(n_seqs, args.hidden)
    s_h0 = torch.from_numpy(np.ascontiguousarray(h_starts)).to(device)

    mb_seqs = max(8, n_seqs // args.num_minibatches)
    stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clip": 0.0, "batches": 0}
    for _ in range(args.ppo_epochs):
        perm = torch.randperm(n_seqs, device=device)
        for start in range(0, n_seqs, mb_seqs):
            idx = perm[start : start + mb_seqs]
            logits_seq, vals_seq = model.forward_sequence(
                s_obs[idx], s_done[idx], s_h0[idx].unsqueeze(0)
            )
            mask, acts, old_logp, adv_mb, targets = (x[idx] for x in (s_mask, s_act, s_logp, s_adv, s_ret))
            if valid is not None:
                keep = valid[idx]
                logits_seq, vals_seq, mask, acts, old_logp, adv_mb, targets = (
                    x[keep] for x in (logits_seq, vals_seq, mask, acts, old_logp, adv_mb, targets)
                )
            if sampling_bias is not None:
                logits_seq = logits_seq + sampling_bias
            dist = Categorical(logits=apply_action_mask(logits_seq, mask))
            new_logp = dist.log_prob(acts)
            weights = (mask.sum(-1) > 1).float() if args.decision_only else torch.ones_like(new_logp)
            if frame_weights is not None:
                scale = frame_weights[idx]
                if valid is not None:
                    scale = scale[keep]
                weights = weights * scale
            weights = weights / weights.sum().clamp_min(1e-8)
            entropy = (dist.entropy() * weights).sum()

            log_ratio = new_logp - old_logp
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv_mb
            surr2 = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * adv_mb
            pg_loss = -(torch.min(surr1, surr2) * weights).sum()
            errors = (vals_seq - targets) ** 2
            v_loss = 0.5 * (errors.mean() if frame_weights is None else
                            (scale * errors).sum() / scale.sum().clamp_min(1e-8))
            loss = pg_loss + args.vf_coef * v_loss - ent_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            with torch.no_grad():
                approx_kl = (((ratio - 1.0) - log_ratio) * weights).sum().item()
                clip_frac = (((ratio - 1.0).abs() > args.clip_coef) * weights).sum().item()
            stats["pg"] += float(pg_loss.item())
            stats["vf"] += float(v_loss.item())
            stats["ent"] += float(entropy.item())
            stats["kl"] += approx_kl
            stats["clip"] += clip_frac
            stats["batches"] += 1
    nb = max(1, stats["batches"])
    for k in ("pg", "vf", "ent", "kl", "clip"):
        stats[k] /= nb
    return stats


# --------------------------------------------------------------------------- #
# Reward shaping (KO-aligned + dense curriculum-annealed terms)
# --------------------------------------------------------------------------- #
class RewardShaper:
    def __init__(self, num_envs: int) -> None:
        self.n = num_envs
        self.frames_since_damage = np.zeros(num_envs, dtype=np.float32)
        self.max_gap = np.zeros(num_envs, dtype=np.float32)
        self.episode_frames = np.zeros(num_envs, dtype=np.float32)
        self.episode_dmg1 = np.zeros(num_envs, dtype=np.float32)
        self.episode_dmg2 = np.zeros(num_envs, dtype=np.float32)
        self.prev_connected = np.zeros(num_envs, dtype=np.float32)

    def reset_envs(self, idxs: np.ndarray) -> None:
        self.frames_since_damage[idxs] = 0.0
        self.max_gap[idxs] = 0.0
        self.episode_frames[idxs] = 0.0
        self.episode_dmg1[idxs] = 0.0
        self.episode_dmg2[idxs] = 0.0
        self.prev_connected[idxs] = 0.0

    def compute(
        self,
        next_obs: np.ndarray,
        dmg1: np.ndarray,
        dmg2: np.ndarray,
        dones: np.ndarray,
        winners: np.ndarray,
        shape_coef: float,
        connect: float = 1.,
        positional=False,
    ) -> np.ndarray:
        # Core: damage exchange, KO-aligned but asymmetric so trading in our
        # favour is positive and passive survival-only play is not rewarded.
        rew = dmg1 / 100.0 - dmg2 / 250.0
        # Hit-confirm event bonus: reward the act of landing a move (rising edge of
        # self.move_connected, 0-frame self observation) even when damage is decayed.
        connected = (next_obs[:, OBS_INDEX["self_move_connected"]] > 0.5).astype(np.float32)
        rew += 0.30 * connect * connected * (1.0 - self.prev_connected)
        self.prev_connected = connected

        any_dmg = (dmg1 + dmg2) > 0.0
        self.frames_since_damage = np.where(any_dmg, 0.0, self.frames_since_damage + 1.0)
        np.maximum(self.max_gap, self.frames_since_damage, out=self.max_gap)
        self.episode_frames += 1.0
        self.episode_dmg1 += dmg1
        self.episode_dmg2 += dmg2

        if shape_coef > 0.0:
            if positional:
                dist = np.abs(next_obs[:, OBS_INDEX["rel_dx"]])
                is_uryuu = next_obs[:, OBS_INDEX["self_id_onehot_start"] + 3] > 0.5
                rew -= 0.0010 * shape_coef * np.where(~is_uryuu, np.clip(dist - 0.30, 0.0, 1.0), 0.0)
                zone_reward = np.exp(-((dist - 0.38) / 0.16) ** 2)
                rew += 0.0008 * shape_coef * np.where(is_uryuu, zone_reward, 0.0)
                opp_stun = next_obs[:, OBS_INDEX["opp_stun_remaining"]]
                rew += (0.0025 * shape_coef * np.clip(opp_stun, 0.0, 1.0)
                        * np.clip(1.0 - dist / 0.30, 0.0, 1.0) * (~is_uryuu))
            # Tiny time cost to favour decisive KOs.
            rew -= 0.0002 * shape_coef
            # Increasing anti-stall penalty after 240 damage-free frames.
            stall = np.where(self.frames_since_damage > 240.0,
                             np.minimum(1.0 + (self.frames_since_damage - 240.0) / 240.0, 10.0),
                             0.0)
            rew -= 0.0005 * shape_coef * stall

        # Terminal: decisive KO is strictly dominant; an unresolved/draw episode
        # is the worst outcome (it must never be a cheap escape from a loss).
        rew += np.where(dones & (winners == 1), 8.0, 0.0)
        rew += np.where(dones & (winners == 2), -8.0, 0.0)
        rew += np.where(dones & (winners == 0), -10.0, 0.0)
        return rew.astype(np.float32)


# --------------------------------------------------------------------------- #
# In-process deterministic evaluation
# --------------------------------------------------------------------------- #
def evaluate_policy(
    model: GruActorCritic,
    device: torch.device,
    opponents: list[str],
    seeds_per_pair: int = 1,
    use_argmax: bool = True,
    full_matrix: bool = True,
    base_seed: int = 9000,
) -> dict[str, dict]:
    """Batched deterministic evaluation (P1 = our policy) over all opponents at once.

    Runs on a CPU copy of the weights (batch inference on CPU is competitive with
    single-step CUDA here) and steps every evaluation game in parallel through an
    official BvnVecEnv with episode-boundary GRU hidden resets and the 3600-frame
    no-damage stall watchdog.
    """
    was_training = model.training
    eval_model = copy.deepcopy(model).to("cpu").eval()
    # Build the list of evaluation games.
    games: list[dict] = []
    for opp_idx, spec in enumerate(opponents):
        for fi, f1 in enumerate(ROSTER):
            if full_matrix:
                f2_list = list(ROSTER)
            else:
                f2_list = [ROSTER[(fi + opp_idx) % len(ROSTER)]]
            for f2 in f2_list:
                for si in range(seeds_per_pair):
                    games.append({"opp": spec, "opp_idx": opp_idx, "f1": f1, "f2": f2,
                                  "seed": 1000 + ROSTER.index(f1) * 100 + ROSTER.index(f2) * 10 + si})
    n = len(games)
    matchups = [(g["f1"], g["f2"]) for g in games]
    env = BvnVecEnv(num_envs=n, matchups=matchups, obs_delay_frames=DEFAULT_OBS_DELAY_FRAMES,
                    mirror_p2=True, auto_reset=True, base_seed=base_seed)
    o1, o2 = env.reset_all(base_seed=base_seed)
    m1, m2 = env.action_masks_all()
    # One bot wrapper per (opponent spec, game); bots are stateful so no sharing.
    bots: list[SandboxedBotWrapper] = []
    for i, g in enumerate(games):
        bot = SandboxedBotWrapper(load_bot_from_spec(g["opp"]), timeout_ms=float("inf"))
        bot.reset(g["f2"], g["f1"], side=1, seed=int(g["seed"]))
        if bot.disqualified:
            raise ValueError(bot.disqualify_reason)
        bots.append(bot)
    frames = np.zeros(n, dtype=np.int64)
    frames_since_damage = np.zeros(n, dtype=np.int64)
    dmg_for = np.zeros(n, dtype=np.float64)
    dmg_against = np.zeros(n, dtype=np.float64)
    winners = np.full(n, -1, dtype=np.int64)
    finished = np.zeros(n, dtype=bool)
    h = eval_model.init_hidden(n, torch.device("cpu"))
    max_steps = 12000
    with torch.no_grad():
        for _ in range(max_steps):
            logits, _, h_next = eval_model(torch.from_numpy(o1), h)
            masked = apply_action_mask(logits, torch.from_numpy(m1))
            if use_argmax:
                a1 = torch.argmax(masked, dim=-1).numpy().astype(np.int64)
            else:
                a1 = Categorical(logits=masked).sample().numpy().astype(np.int64)
            a2 = np.zeros(n, dtype=np.uint8)
            for i in range(n):
                if not finished[i]:
                    a2[i] = bots[i].act(o2[i], m2[i])
                    if bots[i].disqualified:
                        raise ValueError(bots[i].disqualify_reason)
            o1, o2, dones, w, d1, d2 = env.step_batch(a1, a2)
            m1, m2 = env.action_masks_all()
            done_mask = torch.from_numpy(dones).view(1, n, 1)
            h = h_next.masked_fill(done_mask, 0.0)
            active = ~finished
            frames[active] += 1
            dmg_for[active] += d1[active]
            dmg_against[active] += d2[active]
            had_dmg = (d1 + d2) > 0
            frames_since_damage = np.where(had_dmg, 0, frames_since_damage + 1)
            # Official referee stall watchdog on active games.
            stalled = active & (frames_since_damage >= 3600) & (~dones)
            winners[stalled] = -1
            finished |= stalled | (active & dones)
            winners[active & dones] = w[active & dones]
            if finished.all():
                break
    # Aggregate.
    report: dict[str, dict] = {}
    for opp_idx, spec in enumerate(opponents):
        idxs = [i for i, g in enumerate(games) if g["opp_idx"] == opp_idx]
        per_fighter = {f: {"games": 0, "wins": 0, "losses": 0, "draws": 0, "unresolved": 0, "frames": 0} for f in ROSTER}
        wins = losses = draws = unresolved = 0
        total_frames = 0
        total_dmg_for = 0.0
        total_dmg_against = 0.0
        for i in idxs:
            g = games[i]
            win = int(winners[i])
            total_frames += int(frames[i])
            total_dmg_for += float(dmg_for[i])
            total_dmg_against += float(dmg_against[i])
            pf = per_fighter[g["f1"]]
            pf["games"] += 1
            pf["frames"] += int(frames[i])
            if win == 1:
                wins += 1
                pf["wins"] += 1
            elif win == 2:
                losses += 1
                pf["losses"] += 1
            elif win == 0:
                draws += 1
                pf["draws"] += 1
            else:
                unresolved += 1
                pf["unresolved"] += 1
        tg = len(idxs)
        report[spec] = {
            "games": tg,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "unresolved": unresolved,
            "win_rate": round(wins / max(1, tg) * 100.0, 1),
            "decided_win_rate": round(wins / max(1, wins + losses) * 100.0, 1),
            "avg_frames": round(total_frames / max(1, tg), 1),
            "avg_dmg_for": round(total_dmg_for / max(1, tg), 1),
            "avg_dmg_against": round(total_dmg_against / max(1, tg), 1),
            "per_fighter": {
                f: {**v, "wr": round(v["wins"] / max(1, v["games"]) * 100.0, 1)}
                for f, v in per_fighter.items()
            },
        }
    if was_training:
        model.train()
    return report


# --------------------------------------------------------------------------- #
# Opponent pool / curriculum / PFSP league
# --------------------------------------------------------------------------- #
STAGE1_POOL = {
    "builtin:L1_SPAM_ATTACK": 0.30,
    "builtin:L1_SPAM_RANGED": 0.15,
    "builtin:L2": 0.25,
    "builtin:VERY_HARD": 0.30,
}
STAGE2_POOL = {
    "builtin:HELL": 0.30,
    "builtin:L3": 0.15,
    "builtin:VERY_HARD": 0.15,
    "builtin:L1_SPAM_ATTACK": 0.15,
    "builtin:L2": 0.05,
    "builtin:L1_SPAM_RANGED": 0.02,
    "__snaps__": 0.18,
}
STAGE3_POOL = {
    "builtin:HELL": 0.22,
    "builtin:L3": 0.12,
    "builtin:VERY_HARD": 0.10,
    "builtin:L1_SPAM_ATTACK": 0.06,
    "__snaps__": 0.50,
}
STAGE1_POOL_URYUU = {
    "builtin:L0": 0.25,
    "builtin:L1": 0.25,
    "builtin:L1_SPAM_RANGED": 0.20,
    "builtin:L1_SPAM_ATTACK": 0.15,
    "builtin:L2": 0.15,
}
STAGE1B_POOL_URYUU = {
    "builtin:L2": 0.25,
    "builtin:VERY_HARD": 0.25,
    "builtin:L1_SPAM_ATTACK": 0.20,
    "builtin:L3": 0.15,
    "builtin:HELL": 0.15,
}
STAGE2_POOL_URYUU = {
    "builtin:HELL": 0.25,
    "builtin:L3": 0.18,
    "builtin:VERY_HARD": 0.20,
    "builtin:L1_SPAM_ATTACK": 0.15,
    "builtin:L2": 0.05,
    "builtin:L1_SPAM_RANGED": 0.02,
    "__snaps__": 0.15,
}
STAGE3_POOL_URYUU = {
    "builtin:HELL": 0.30,
    "builtin:L3": 0.15,
    "builtin:VERY_HARD": 0.10,
    "builtin:L1_SPAM_ATTACK": 0.10,
    "__snaps__": 0.35,
}
STAGE3_LATE_POOL = {
    "builtin:HELL": 0.40,
    "builtin:L3": 0.20,
    "builtin:VERY_HARD": 0.15,
    "builtin:L1_SPAM_ATTACK": 0.10,
    "__snaps__": 0.15,
}
OFFENSIVE_ACTIONS = np.array([7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20], dtype=np.int64)
ALL_OPPONENT_SPECS = [
    "builtin:L1_SPAM_ATTACK",
    "builtin:L1_SPAM_RANGED",
    "builtin:L2",
    "builtin:VERY_HARD",
    "builtin:L3",
    "builtin:HELL",
]


def stage_index(progress: float, stage1_frac: float, stage2_frac: float) -> int:
    if progress < stage1_frac:
        return 1
    if progress < stage2_frac:
        return 2
    return 3


def sample_opponent(
    stage: int,
    rng: np.random.Generator,
    snapshot_ids: list[int],
    snapshot_wr: dict[int, float],
    p1_fighter: str = "ichigo",
    progress: float = 0.0,
    stage3_late_frac: float = 0.80,
    selfplay: float | None = None,
    legacy=False,
    opponent_mix=None,
) -> tuple[str, object]:
    specialized = legacy and p1_fighter == "uryuu"
    if opponent_mix:
        pool = opponent_mix
    elif stage == 1 and specialized:
        pool = STAGE1_POOL_URYUU if progress < 0.05 else STAGE1B_POOL_URYUU
    elif stage == 1:
        pool = STAGE1_POOL
    elif stage == 2:
        pool = STAGE2_POOL_URYUU if specialized else STAGE2_POOL
    elif progress >= stage3_late_frac:
        pool = STAGE3_LATE_POOL
    else:
        pool = STAGE3_POOL_URYUU if specialized else STAGE3_POOL
    if selfplay is not None and snapshot_ids:
        pool = {k: v for k, v in pool.items() if k != "__snaps__"}
        scale = (1 - selfplay) / sum(pool.values())
        pool = {**{k: v * scale for k, v in pool.items()}, "__snaps__": selfplay}
    keys = list(pool.keys())
    weights = np.array([pool[k] for k in keys], dtype=np.float64)
    if "__snaps__" in keys and not snapshot_ids:
        weights[keys.index("__snaps__")] = 0.0
    weights = weights / weights.sum()
    choice = keys[int(rng.choice(len(keys), p=weights))]
    if choice == "__snaps__":
        # PFSP: weight harder snapshots (lower our win rate) higher.
        pfsp_w = np.array(
            [(1.0 - snapshot_wr.get(sid, 0.5) + 0.10) ** 2 for sid in snapshot_ids],
            dtype=np.float64,
        )
        pfsp_w /= pfsp_w.sum()
        sid = snapshot_ids[int(rng.choice(len(snapshot_ids), p=pfsp_w))]
        return ("snap", sid)
    return ("builtin", choice)


def validate_weights(values):
    if (not isinstance(values, list) or len(values) != len(ROSTER) or
            any(type(x) not in (int, float) or not 1e-5 <= x <= 1e5 for x in values)):
        raise ValueError("loss_weights needs four positive numbers in [1e-5,1e5]")


def read_plan(raw):
    """Validate the entire replacement before changing a running job."""
    plan = json.loads(raw)
    bounds = {"damage_dealt": (0,5), "connect": (0,5), "attempt": (0,5), "block": (-5,5), "avoid": (-5,5), "reserve": (-5,5), "lr": (1e-7, .01), "entropy": (0, .5), "shape": (0, 3),
              "selfplay": (0, 1), "damage_taken": (0, 5), "ko": (0, 5)}
    if not isinstance(plan, dict) or plan.keys() - (bounds.keys() | {"reason", "stop", "drills", "explore", "loss_weights", "snapshot_mode", "opponents"}):
        raise ValueError("Unknown plan field")
    if not isinstance(plan.get("reason"), str) or not plan["reason"].strip():
        raise ValueError("Provide a nonempty reason")
    if type(plan.get("stop", False)) is not bool:
        raise ValueError("stop must be boolean")
    for key, (lo, hi) in bounds.items():
        if key in plan and (type(plan[key]) not in (float, int) or not lo <= plan[key] <= hi):
            raise ValueError(f"{key} outside [{lo}, {hi}]")
    if "opponents" in plan:
        mix = plan["opponents"]
        allowed = {*ALL_OPPONENT_SPECS, "builtin:L0", "builtin:L1"}
        if not isinstance(mix, dict) or not mix or any(
            k not in allowed or type(v) not in (int, float) or not 1e-5 <= v <= 1e5 for k,v in mix.items()
        ):
            raise ValueError("opponents must map built-in opponent names to positive weights")
    if "loss_weights" in plan:
        validate_weights(plan["loss_weights"])
    if plan.get("snapshot_mode", "sample") not in ("sample", "argmax"):
        raise ValueError("Invalid snapshot_mode")
    explore = plan.get("explore", {})
    if not isinstance(explore, dict) or any(
        k not in {str(i) for i in range(NUM_ACTIONS)} or type(v) not in (int, float) or not -5 <= v <= 5
        for k,v in explore.items()
    ):
        raise ValueError("explore must map action IDs to logit offsets in [-5,5]")
    compile_drills(plan.get("drills", []))
    return plan


def build_matchups(num_envs: int, fighter_weights=None) -> list[tuple[str, str]]:
    """Allocate by requested P1 mix, equal by default."""
    # Rotate the tie order so tiny batches and remainders do not all go to P1 fighter zero.
    base = [(ROSTER[i], ROSTER[(i + shift) % len(ROSTER)])
            for shift in range(len(ROSTER))
            for i in (range(len(ROSTER)) if shift < 2 else reversed(range(len(ROSTER))))]
    values = fighter_weights or [1.] * len(ROSTER)
    if len(values) != len(ROSTER) or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Expected positive fighter weights")
    weights = [values[ROSTER.index(a)] for a, b in base]
    total_w = sum(weights)
    if not math.isfinite(total_w):
        raise ValueError("Fighter weights overflow")
    exact = [num_envs * (w / total_w) for w in weights]
    counts = [int(x) for x in exact]
    remainder = num_envs - sum(counts)
    order = sorted(range(len(base)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in order[:remainder]:
        counts[i] += 1
    out: list[tuple[str, str]] = []
    for pair, cnt in zip(base, counts):
        out.extend([pair] * cnt)
    return out


# --------------------------------------------------------------------------- #
# Main training loop
# --------------------------------------------------------------------------- #
def train(args: argparse.Namespace) -> Path:
    started = _COMMAND_STARTED if _COMMAND_STARTED is not None else time.perf_counter()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")

    if args.num_envs <= 0 or (args.total_steps is not None and args.total_steps < args.num_envs):
        raise ValueError("Require --total-steps >= --num-envs > 0 for one full batch")
    if args.seq_len < 1 or args.rollout_len < args.seq_len:
        raise ValueError("--rollout-len must be >= --seq-len >= 1")
    if args.max_snapshots < 0 or args.num_minibatches < 1 or args.log_every < 1 or args.ppo_epochs < 1:
        raise ValueError("Invalid snapshot limit, minibatch count, logging interval or PPO epoch count")
    if args.attempt_bonus_start > 0 and args.attempt_bonus_frac <= 0:
        raise ValueError("--attempt-bonus-frac must be positive when the bonus is enabled")
    max_steps = None if args.total_steps is None else (args.total_steps // args.num_envs) * args.num_envs
    if max_steps is None and args.max_wall_sec is None and not args.until_interrupt:
        raise ValueError("Choose --total-steps, --max-wall-sec, or explicit --until-interrupt")

    out_dir = Path(args.out_dir) / args.name
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists (use a fresh name): {out_dir}")
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = artifacts_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = artifacts_dir / "train_metrics.jsonl"
    eval_history_path = artifacts_dir / "eval_history.jsonl"

    if metrics_path.exists():
        raise FileExistsError("Choose fresh --artifacts-dir to keep runs separate")
    matchups = build_matchups(args.num_envs, args.fighter_weights)
    if args.opponent_fighter:
        matchups = [(a, args.opponent_fighter) for a, _ in matchups]
    pools = compile_drills([])
    tapes = {}
    signals = Signals(args.num_envs)
    plan_path = artifacts_dir / "plan.json"
    latest = artifacts_dir / "latest.json"
    plan, changes, last_raw = {}, [], None
    outcomes = {}
    actions = np.zeros((len(ROSTER), NUM_ACTIONS), dtype=np.int64)
    fighter_idx = np.array([ROSTER.index(a) for a, b in matchups])
    profile = dict(policy=0., opponents=0., environment=0., optimizer=0.)
    init_sha = None
    prior_steps = prior_wall = 0

    print(
        f"[StrongPPO] Training '{args.name}' (gru hidden={args.hidden}, seq_len={args.seq_len}) on {device} | "
        f"envs={args.num_envs} | rollout={args.rollout_len} | steps={max_steps if max_steps is not None else 'unbounded'} | "
        f"wall limit={args.max_wall_sec} | delay={args.delay}f | seed={args.seed}",
        flush=True,
    )
    print(f"[StrongPPO] Matchup coverage: {len(set(matchups))}/16 pairs; P1 envs={dict(zip(ROSTER, np.bincount(fighter_idx, minlength=4).tolist()))}", flush=True)

    env = BudgetedVecEnv(
        num_envs=args.num_envs,
        max_env_steps=max_steps,
        max_wall_sec=args.max_wall_sec,
        matchups=matchups,
        defer_wall_clock=True,
        obs_delay_frames=args.delay,
        base_seed=args.seed,
        log_interval_steps=max(args.num_envs * 256, (max_steps // 20 if max_steps else 200_000)),
    )
    obs_p1, obs_p2 = env.reset_all(base_seed=args.seed)
    mask_p1, mask_p2 = env.action_masks_all()

    model = GruActorCritic(OBS_DIM, NUM_ACTIONS, hidden=args.hidden, split=args.fighter_heads).to(device)
    if args.init_policy:
        init_sha = compute_file_sha256(Path(args.init_policy))
        parent = Path(args.init_policy).with_name("training_receipt.json")
        if parent.is_file():
            receipt = json.loads(parent.read_text(encoding="utf8"))
            meta = receipt["meta"]
            if meta.get("policy_pt_sha256") == init_sha:
                prior_steps = meta.get("cumulative_env_steps", 0)
                prior_wall = meta.get("cumulative_wall_seconds", receipt["wall_seconds"])
        model.load_state_dict(torch.load(args.init_policy, weights_only=True, map_location=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    last_complete_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    initial_state = last_complete_state
    completed_updates = 0
    stop_reason = "completed"

    # Historical frozen snapshot pool (PFSP league).
    snap_models: dict[int, GruActorCritic] = {}
    snap_pool_ids: list[int] = []
    snap_hidden: dict[int, torch.Tensor] = {}
    snap_wr_ema: dict[int, float] = {}
    snap_created: dict[int, int] = {}
    next_snap_id = 0

    def add_snapshot(state: dict[str, torch.Tensor], update_idx: int) -> int:
        nonlocal next_snap_id
        sid = next_snap_id
        next_snap_id += 1
        m = GruActorCritic(OBS_DIM, NUM_ACTIONS, hidden=args.hidden, split=args.fighter_heads).to(device)
        m.load_state_dict({k: v.to(device) for k, v in state.items()})
        m.eval()
        snap_models[sid] = m
        snap_hidden[sid] = torch.zeros(1, args.num_envs, args.hidden, device=device)
        snap_wr_ema[sid] = 0.5
        snap_created[sid] = update_idx
        snap_pool_ids.append(sid)
        while len(snap_pool_ids) > args.max_snapshots:
            snap_pool_ids.pop(0)
        torch.save(state, snap_dir / f"snap_{sid:03d}_u{update_idx:04d}.pt")
        return sid

    # Per-env opponent assignment: ("builtin", spec) or ("snap", id)
    opp_assign: list[tuple[str, object]] = [("builtin", "builtin:L2") for _ in range(args.num_envs)]
    opponent_draws: dict[str, int] = {}
    opponent_cache: dict[tuple[int, str], SandboxedBotWrapper] = {}

    # PFSP stats: rolling win outcomes and EMA per opponent key.
    opp_window: dict[str, deque] = {}
    opp_ema: dict[str, float] = {}
    opp_totals: dict[str, dict[str, float]] = {}

    def record_outcome(key: str, won: int, frames: int, dmg_for: float, dmg_against: float) -> None:
        dq = opp_window.setdefault(key, deque(maxlen=40))
        dq.append(1.0 if won == 1 else 0.0)
        prev = opp_ema.get(key, 0.5)
        opp_ema[key] = 0.98 * prev + 0.02 * (1.0 if won == 1 else 0.0)
        tot = opp_totals.setdefault(key, {"games": 0.0, "wins": 0.0, "losses": 0.0, "unresolved": 0.0,
                                           "frames": 0.0, "dmg_for": 0.0, "dmg_against": 0.0})
        tot["games"] += 1.0
        if won == 1:
            tot["wins"] += 1.0
        elif won == 2:
            tot["losses"] += 1.0
        else:
            tot["unresolved"] += 1.0
        tot["frames"] += frames
        tot["dmg_for"] += dmg_for
        tot["dmg_against"] += dmg_against
        if key.startswith("snap:"):
            sid = int(key.split(":")[1])
            if sid in snap_wr_ema:
                snap_wr_ema[sid] = 0.97 * snap_wr_ema[sid] + 0.03 * (1.0 if won == 1 else 0.0)

    shaper = RewardShaper(args.num_envs)

    def assign_opponent(idx: int, stage: int, current_update: int) -> None:
        p1_fighter, f2 = env.matchups[idx]
        options = pools[f2]
        if options:
            draw = rng.random()
            for weight, name, tape, jitter in options:
                draw -= weight
                if draw < 0:
                    opp_assign[idx] = ("drill", name)
                    tapes[idx] = (tape, int(rng.integers(jitter+1)))
                    opponent_draws[name] = opponent_draws.get(name, 0) + 1
                    shaper.reset_envs(np.array([idx]))
                    return
        kind, val = sample_opponent(stage, rng, snap_pool_ids, snap_wr_ema, p1_fighter=p1_fighter,
                                    progress=progress_ref[0], stage3_late_frac=args.stage3_late_frac,
                                    selfplay=plan.get("selfplay"), legacy=args.legacy_curriculum,
                                    opponent_mix=plan.get("opponents"))
        opp_assign[idx] = (kind, val)
        key = str(val) if kind != "snap" else f"snap:{val}"
        opponent_draws[key] = opponent_draws.get(key, 0) + 1
        if kind == "builtin":
            cache_key = (idx, val)
            bot = opponent_cache.get(cache_key)
            if bot is None:
                bot = SandboxedBotWrapper(load_bot_from_spec(val), timeout_ms=float("inf"))
                opponent_cache[cache_key] = bot
            f1, f2 = env.matchups[idx]
            bot.reset_match_stats()
            bot.reset(f2, f1, side=1, seed=int(rng.integers(1, 2**31 - 1)))
            if bot.disqualified:
                raise ValueError(bot.disqualify_reason)
        else:
            sid = int(val)
            snap_hidden[sid][:, idx, :] = 0.0
        shaper.reset_envs(np.array([idx]))

    # Draw opponents after reading the first plan.
    progress_ref = [0.0]


    # Determine total updates for schedules.
    if max_steps is not None:
        total_updates = math.ceil(max_steps / (args.num_envs * args.rollout_len))
    elif args.max_wall_sec is not None:
        total_updates = sys.maxsize
    else:
        total_updates = sys.maxsize
    total_updates = max(1, total_updates)
    goal = total_updates if max_steps else "open"
    print(f"[StrongPPO] Planned full rollouts: {goal} | stages: "
          f"S1 [0,{args.stage1_frac:.0%}) S2 [{args.stage1_frac:.0%},{args.stage2_frac:.0%}) "
          f"S3 [{args.stage2_frac:.0%},100%]", flush=True)

    h_p1 = model.init_hidden(args.num_envs, device)
    model.train()

    t_start = time.perf_counter()
    setup_seconds = t_start - started
    env.begin_training()
    update = 0
    snap_added_stage2 = False
    recent_ep_window: deque = deque(maxlen=200)
    prev_decision_action = np.full(args.num_envs, -1, dtype=np.int64)

    try:
        while update < total_updates and env.remaining_steps >= args.num_envs and not env.budget_exhausted:
            update += 1
            if plan_path.exists():
                raw = plan_path.read_bytes()
                if raw != last_raw:
                    last_raw = raw
                    try:
                        new_plan = read_plan(raw)
                        for fid, options in compile_drills(new_plan.get("drills", [])).items():
                            if options and not any(pair[1] == fid for pair in matchups):
                                raise ValueError(f"No training environments for opponent {fid}")
                        if new_plan.get("selfplay") and not args.max_snapshots:
                            raise ValueError("Self-play needs --max-snapshots > 0")
                    except (ValueError, UnicodeError, RecursionError) as exc:
                        print(f"Rejected plan: {exc}", flush=True)
                    else:
                        plan = new_plan
                        pools = compile_drills(plan.get("drills", []))
                        change = dict(update=update, steps=env.total_env_steps, plan=plan)
                        changes.append(change)
                        with (artifacts_dir/"changes.jsonl").open("a", encoding="utf8") as log:
                            print(json.dumps(change, ensure_ascii=False), file=log)
                        print("Applied", change, flush=True)
            if plan.get("stop") and completed_updates:
                stop_reason = "agent_stop"
                break
            progress = max((update - 1) / total_updates,
                           env.wall_seconds / args.max_wall_sec if args.max_wall_sec else 0.)
            progress = min(1., progress)
            progress_ref[0] = progress
            stage = stage_index(progress, args.stage1_frac, args.stage2_frac)

            # Snapshot management at stage 2 entry and periodically thereafter.
            if args.max_snapshots and stage >= 2 and not snap_added_stage2:
                add_snapshot(last_complete_state, update - 1)
                snap_added_stage2 = True
                print(f"[StrongPPO] Update {update}: entered stage 2, added snapshot "
                      f"u{update-1} (pool={snap_pool_ids})", flush=True)
            if args.max_snapshots and stage >= 2 and args.snapshot_every > 0 and update >= args.snapshot_start_update:
                if (update - args.snapshot_start_update) % args.snapshot_every == 0:
                    sid = add_snapshot(last_complete_state, update - 1)
                    print(f"[StrongPPO] Update {update}: added snapshot {sid} (pool={snap_pool_ids})", flush=True)

            if plan.get("selfplay", 0) and not snap_pool_ids and args.max_snapshots:
                add_snapshot(last_complete_state, update - 1)
            if update == 1:
                for idx in range(args.num_envs):
                    assign_opponent(idx, stage, update)
            # Evicted opponents may still be playing. Release them after their last game.
            active_ids = {val for kind, val in opp_assign if kind == "snap"}
            for sid in set(snap_models).difference(snap_pool_ids, active_ids):
                del snap_models[sid], snap_hidden[sid], snap_wr_ema[sid]
            steps_this_rollout = args.rollout_len if max_steps is None else min(args.rollout_len, env.remaining_steps // args.num_envs)
            if steps_this_rollout < 1:
                break

            # Schedules.
            lr = args.lr_end + 0.5 * (args.lr - args.lr_end) * (1.0 + math.cos(math.pi * progress))
            lr = plan.get("lr", lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            ent_coef = args.ent_start + (args.ent_end - args.ent_start) * progress
            shape_coef = max(args.shape_min, 1.0 - progress * (1.0 - args.shape_min))

            ent_coef = plan.get("entropy", ent_coef)
            shape_coef = plan.get("shape", shape_coef)
            # Constant across this rollout and its PPO recomputation only.
            explore = plan.get("explore")
            sampling_bias = torch.tensor(
                [explore.get(str(i), 0.) for i in range(NUM_ACTIONS)], device=device, dtype=torch.float32
            ) if explore else None
            obs_buf = np.zeros((steps_this_rollout, args.num_envs, OBS_DIM), dtype=np.float32)
            mask_buf = np.zeros((steps_this_rollout, args.num_envs, NUM_ACTIONS), dtype=bool)
            act_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.int64)
            logp_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.float32)
            rew_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.float32)
            done_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.float32)
            val_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.float32)
            h_buf = np.zeros((steps_this_rollout, args.num_envs, args.hidden), dtype=np.float32)

            collected_t = 0
            hit_budget_mid_rollout = False
            stage_episode_events = 0

            for t in range(steps_this_rollout):
                if env.budget_exhausted:
                    hit_budget_mid_rollout = True
                    stop_reason = "wall_or_step_budget_reached"
                    break

                tick = time.perf_counter()
                obs_buf[t] = obs_p1
                mask_buf[t] = mask_p1
                h_buf[t] = h_p1.squeeze(0).detach().cpu().numpy()

                with torch.no_grad():
                    o1_t = torch.from_numpy(obs_p1).to(device)
                    m1_t = torch.from_numpy(mask_p1).to(device)
                    logits1, vals1, h_p1_next = model(o1_t, h_p1)
                    if sampling_bias is not None:
                        logits1 = logits1 + sampling_bias
                    dist1 = Categorical(logits=apply_action_mask(logits1, m1_t))
                    a1_t = dist1.sample()
                    logp1_t = dist1.log_prob(a1_t)

                    a1_np = a1_t.cpu().numpy()
                    act_buf[t] = a1_np
                    logp_buf[t] = logp1_t.cpu().numpy()
                    val_buf[t] = vals1.cpu().numpy()
                    profile["policy"] += time.perf_counter() - tick
                    tick = time.perf_counter()
                    a2 = np.zeros(args.num_envs, dtype=np.uint8)
                    # Builtin opponents per env.
                    for idx in range(args.num_envs):
                        kind, val = opp_assign[idx]
                        if kind == "drill":
                            tape, offset = tapes[idx]
                            a2[idx] = tape[(int(shaper.episode_frames[idx])+offset) % len(tape)]
                        elif kind == "builtin":
                            bot = opponent_cache[(idx, val)]
                            a2[idx] = bot.act(obs_p2[idx], mask_p2[idx])
                            if bot.disqualified:
                                raise ValueError(bot.disqualify_reason)
                    # Self-play snapshot opponents grouped by snapshot id.
                    if snap_models and any(k == "snap" for k, _ in opp_assign):
                        groups: dict[int, list[int]] = {}
                        for idx in range(args.num_envs):
                            kind, val = opp_assign[idx]
                            if kind == "snap":
                                groups.setdefault(int(val), []).append(idx)
                        for sid, idxs in groups.items():
                            sm = snap_models[sid]
                            o2_t = torch.from_numpy(obs_p2[idxs]).to(device)
                            m2_t = torch.from_numpy(mask_p2[idxs]).to(device)
                            h_sub = snap_hidden[sid][:, idxs, :].contiguous()
                            logits2, _, h2_next = sm(o2_t, h_sub)
                            masked = apply_action_mask(logits2, m2_t)
                            mode = plan.get("snapshot_mode", args.snapshot_mode)
                            a2_sp = (masked.argmax(-1) if mode == "argmax" else
                                     Categorical(logits=masked).sample()).cpu().numpy()
                            a2[idxs] = a2_sp
                            snap_hidden[sid][:, idxs, :] = h2_next

                profile["opponents"] += time.perf_counter() - tick
                tick = time.perf_counter()

                try:
                    next_o1, next_o2, dones, winners, dmg1, dmg2 = env.step_batch(a1_np, a2)
                except TrainingBudgetExhausted as exc:
                    hit_budget_mid_rollout = True
                    stop_reason = f"budget_exhausted({exc})"
                    break
                next_m1, next_m2 = env.action_masks_all()
                profile["environment"] += time.perf_counter() - tick
                rew_step = shaper.compute(next_o1, dmg1, dmg2, dones, winners, shape_coef, plan.get("connect",1.), args.legacy_curriculum)
                rew_step += (plan.get("damage_dealt",1.)-1.) * dmg1 / 100.
                rew_step += signals.step(obs_p1, next_o1, dmg2, dones, plan)
                if "damage_taken" in plan:
                    rew_step -= (plan["damage_taken"] - 1.) * dmg2 / 250.
                if "ko" in plan:
                    rew_step += (plan["ko"] - 1.) * 8 * np.where(dones, (winners == 1).astype(int) - (winners == 2), 0)
                # Early exploration bonus: reward triggering new offensive moves
                # Disabled unless explicitly selected.
                if args.attempt_bonus_start > 0.0 and plan.get("attempt",1.):
                    bonus_coef = args.attempt_bonus_start * max(0.0, 1.0 - progress / args.attempt_bonus_frac)
                    is_off = np.isin(a1_np, OFFENSIVE_ACTIONS)
                    is_uryuu = obs_p1[:, OBS_INDEX["self_id_onehot_start"] + 3] > 0.5
                    new_attempt = is_off & (a1_np != prev_decision_action)
                    # Only the opt-in historical preset has a fighter-specific floor.
                    coef = (np.where(is_uryuu, bonus_coef + 0.05, bonus_coef * 0.15)
                            if args.legacy_curriculum else bonus_coef)
                    rew_step = rew_step + plan.get("attempt",1.) * coef * new_attempt
                    decision = mask_p1.sum(-1) > 1
                    prev_decision_action[decision] = a1_np[decision]
                rew_buf[t] = rew_step
                done_buf[t] = dones.astype(np.float32)
                collected_t = t + 1

                done_mask_t = torch.from_numpy(dones).to(device).view(1, args.num_envs, 1)
                h_p1 = h_p1_next.masked_fill(done_mask_t, 0.0)

                if np.any(dones):
                    done_idxs = np.nonzero(dones)[0]
                    for idx in done_idxs:
                        kind, val = opp_assign[idx]
                        key = str(val) if kind != "snap" else f"snap:{val}"
                        won = int(winners[idx])
                        frames = float(shaper.episode_frames[idx])
                        record_outcome(key, won, int(frames), float(shaper.episode_dmg1[idx]),
                                       float(shaper.episode_dmg2[idx]))
                        group = "/".join((*env.matchups[idx], env.map_ids[idx], "self" if kind == "snap" else key))
                        row = outcomes.setdefault(group, dict(games=0, wins=0, losses=0, unresolved=0,
                                                               frames=0, damage=0., received=0.))
                        row["games"] += 1
                        row["max_gap"] = max(row.get("max_gap", 0), int(shaper.max_gap[idx]))
                        stalled = shaper.frames_since_damage[idx] >= RULES["stall_watchdog_frames"]
                        row["stalls"] = row.get("stalls", 0) + int(won == 0 and stalled)
                        row[{1:"wins", 2:"losses"}.get(won, "unresolved")] += 1
                        row["frames"] += int(frames)
                        row["damage"] += float(shaper.episode_dmg1[idx])
                        row["received"] += float(shaper.episode_dmg2[idx])
                        recent_ep_window.append((stage, won, int(frames), key, str(env.matchups[idx][0])))
                        shaper.reset_envs(np.array([idx]))
                        prev_decision_action[idx] = -1
                        assign_opponent(int(idx), stage, update)
                        stage_episode_events += 1

                obs_p1, obs_p2 = next_o1, next_o2
                mask_p1, mask_p2 = next_m1, next_m2

            if collected_t == 0:
                break

            ts, ids = np.nonzero(mask_buf[:collected_t].sum(-1) > 1)
            np.add.at(actions, (fighter_idx[ids], act_buf[ts, ids]), 1)
            tick = time.perf_counter()
            # PPO update (skip if budget just exhausted).
            upd_stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clip": 0.0}
            if not hit_budget_mid_rollout and (args.max_wall_sec is None or env.wall_seconds < args.max_wall_sec):
                with torch.no_grad():
                    _, next_val, _ = model(torch.from_numpy(obs_p1).to(device), h_p1)
                    next_val_np = next_val.cpu().numpy()

                r_slice = rew_buf[:collected_t]
                d_slice = done_buf[:collected_t]
                v_slice = val_buf[:collected_t]

                adv = np.zeros_like(r_slice)
                last_gae = np.zeros(args.num_envs, dtype=np.float32)
                for tt in reversed(range(collected_t)):
                    non_terminal = 1.0 - d_slice[tt]
                    next_v = next_val_np if tt == collected_t - 1 else v_slice[tt + 1]
                    delta = r_slice[tt] + args.gamma * next_v * non_terminal - v_slice[tt]
                    last_gae = delta + args.gamma * args.gae_lambda * non_terminal * last_gae
                    adv[tt] = last_gae
                ret = adv + v_slice

                upd_stats = ppo_update_gru_tbptt(
                    model,
                    optimizer,
                    obs_buf[:collected_t],
                    mask_buf[:collected_t],
                    act_buf[:collected_t],
                    logp_buf[:collected_t],
                    d_slice,
                    h_buf[:collected_t],
                    adv,
                    ret,
                    device,
                    args,
                    ent_coef=ent_coef, sampling_bias=sampling_bias,
                    loss_weights=plan.get("loss_weights", args.loss_weights),
                )
                completed_updates += 1
                last_complete_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if args.checkpoint_interval > 0 and completed_updates % args.checkpoint_interval == 0:
                    checkpoint = artifacts_dir / "checkpoint_latest.pt"
                    torch.save(last_complete_state, checkpoint.with_suffix(".tmp"))
                    checkpoint.with_suffix(".tmp").replace(checkpoint)
            profile["optimizer"] += time.perf_counter() - tick

            # Periodic logging.
            if update % args.log_every == 0 or update == 1 or hit_budget_mid_rollout or update == total_updates:
                elapsed = time.perf_counter() - t_start
                sps = env.total_env_steps / max(elapsed, 1e-6)
                recent = list(recent_ep_window)[-60:]
                if recent:
                    wr = sum(1 for _, w, _, _, _ in recent if w == 1) / len(recent) * 100.0
                    unres = sum(1 for _, w, _, _, _ in recent if w == 0) / len(recent) * 100.0
                    avg_fr = sum(fr for _, _, fr, _, _ in recent) / len(recent)
                else:
                    wr = unres = avg_fr = 0.0
                per_f_win = {
                    f: (sum(1 for _, w, _, _, ff in recent if ff == f and w == 1) /
                        max(1, sum(1 for _, _, _, _, ff in recent if ff == f)) * 100.0)
                    for f in ROSTER
                }
                print(
                    f"  U{update:4d}/{goal} S{stage} done={completed_updates:4d} | "
                    f"steps={env.total_env_steps:10,d} | SPS={sps:8,.0f} | recWR={wr:5.1f}% unres={unres:4.1f}% "
                    f"frm={avg_fr:6.0f} | lr={lr:.1e} ent={ent_coef:.3f} shape={shape_coef:.2f} | "
                    f"pg={upd_stats.get('pg', 0.0):.3f} vf={upd_stats.get('vf', 0.0):.2f} "
                    f"kl={upd_stats.get('kl', 0.0):.4f} ep={env.total_episodes}",
                    flush=True,
                )
                print("      recWR/fighter: " + " ".join(f"{f}={per_f_win[f]:.0f}%" for f in ROSTER), flush=True)
                log_rec = {
                    "update": update, "stage": stage, "total_env_steps": env.total_env_steps,
                    "completed_updates": completed_updates, "sps": round(sps, 1),
                    "recent_wr": round(wr, 1), "recent_unresolved": round(unres, 1),
                    "recent_avg_frames": round(avg_fr, 1), "lr": lr, "ent_coef": ent_coef,
                    "shape_coef": round(shape_coef, 3), **{k: round(v, 5) for k, v in upd_stats.items()},
                    "total_episodes": env.total_episodes, "p1_wins": env.p1_wins,
                    "p2_wins": env.p2_wins, "draws": env.draws,
                    "opponent_ema": {k: round(v, 3) for k, v in sorted(opp_ema.items())},
                    "snapshot_pool": list(snap_pool_ids),
                    "per_fighter_wr": per_f_win, "plan": plan, "seconds": profile, "decision_frames": int(actions.sum()),
                    "signals": signals.counts, "decision_actions": dict(zip(ROSTER, actions.tolist())), "breakdown": outcomes,
                }
                data = json.dumps(log_rec, ensure_ascii=False)
                with metrics_path.open("a", encoding="utf-8") as f:
                    print(data, file=f)
                # A simultaneous Windows reader may briefly deny rename.
                tmp = latest.with_suffix(".tmp")
                tmp.write_text(data, encoding="utf8")
                try:
                    tmp.replace(latest)
                except PermissionError:
                    pass

            # Periodic in-process deterministic evaluation.
            if args.eval_every > 0 and (update % args.eval_every == 0 or update == total_updates) and not hit_budget_mid_rollout:
                eval_opps = ["builtin:VERY_HARD", "builtin:L1_SPAM_ATTACK", "builtin:L3", "builtin:HELL"]
                t_eval = time.perf_counter()
                eval_rep = evaluate_policy(model, device, eval_opps, seeds_per_pair=1, use_argmax=True, full_matrix=False)
                eval_elapsed = time.perf_counter() - t_eval
                summary = {k: (v["win_rate"], v["unresolved"], v["avg_frames"]) for k, v in eval_rep.items()}
                print(f"  [EVAL U{update}] ({eval_elapsed:.1f}s) " + " | ".join(
                    f"{k.split(':')[1]}={v['win_rate']:.0f}% (unres={v['unresolved']}, frm={v['avg_frames']:.0f})"
                    for k, v in eval_rep.items()), flush=True)
                for k, v in eval_rep.items():
                    print(f"      {k} per-fighter: " + " ".join(
                        f"{f}={v['per_fighter'][f]['wr']:.0f}%" for f in ROSTER), flush=True)
                with eval_history_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"update": update, "total_env_steps": env.total_env_steps,
                                        "stage": stage, "report": eval_rep}, ensure_ascii=False) + "\n")
                # Save eval-time checkpoint for later decision-mode comparison.
                if update % (args.eval_every * 2) == 0 or update == total_updates:
                    torch.save(last_complete_state, artifacts_dir / f"checkpoint_u{update:04d}.pt")

            if hit_budget_mid_rollout:
                break
    except (TrainingBudgetExhausted, KeyboardInterrupt) as exc:
        stop_reason = f"graceful_stop({exc})"
        print(f"[StrongPPO] Stopping cleanly: {stop_reason}", flush=True)

    # ------------------------------------------------------------------ #
    # Finalize: verify policy changed / finite, export ONNX + receipt
    # ------------------------------------------------------------------ #
    policy_changed = any(
        not torch.equal(t, initial_state[key])
        for key, t in last_complete_state.items() if not key.startswith("critic.")
    )
    if not completed_updates or not policy_changed or not all(torch.isfinite(t).all() for t in last_complete_state.values()):
        raise RuntimeError("No completed finite PPO policy change; no submission exported")
    env.freeze_clock()
    model.load_state_dict({k: v.to(device) for k, v in last_complete_state.items()})
    model.eval()

    out_dir.mkdir(parents=True, exist_ok=False)
    torch.save(last_complete_state, out_dir / "policy.pt")
    torch.save(last_complete_state, artifacts_dir / "policy_final.pt")
    torch.save(last_complete_state, out_dir / "checkpoint_latest.pt")
    onnx_path = export_onnx(
        state_dict=last_complete_state,
        out_dir=out_dir,
        bot_name=args.name,
        hidden=args.hidden,
        deterministic=args.deterministic_eval,
    )
    # Final in-process eval of the frozen final weights (argmax).
    final_eval = {} if args.skip_final_eval else evaluate_policy(model, device, ALL_OPPONENT_SPECS, seeds_per_pair=1, use_argmax=True)
    if not args.skip_final_eval:
        print("[StrongPPO] Final in-process eval (argmax, 16 matchups x 1 seed):", flush=True)
    for k, v in final_eval.items():
        print(f"    {k}: wr={v['win_rate']:.1f}% decided={v['decided_win_rate']:.1f}% "
              f"unres={v['unresolved']} avg_frames={v['avg_frames']:.0f} "
              f"dmg_for={v['avg_dmg_for']:.0f} dmg_against={v['avg_dmg_against']:.0f} | "
              + " ".join(f"{f}={v['per_fighter'][f]['wr']:.0f}%" for f in ROSTER), flush=True)
    with eval_history_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"update": update, "total_env_steps": env.total_env_steps,
                            "stage": 999, "final": True, "report": final_eval}, ensure_ascii=False) + "\n")

    opponent_artifacts = {spec: submission_identity(spec) for spec in ALL_OPPONENT_SPECS}
    receipt_path = env.save_receipt(
        out_dir,
        bot_name=args.name,
        model_path=onnx_path,
        extra_meta={
            "algorithm": (
                f"Masked-PPO ({'fighter heads' if args.fighter_heads else 'shared heads'}, gru hidden={args.hidden}, TBPTT seq_len={args.seq_len}) "
                "+ KO-aligned dense reward shaping + 3-stage curriculum + PFSP historical self-play league"
            ),
            "hidden": args.hidden,
            "seq_len": args.seq_len,
            "lr_start": args.lr,
            "lr_end": args.lr_end,
            "completed_updates": completed_updates,
            "policy_changed": policy_changed,
            "training_args": vars(args),
            "policy_pt_sha256": compute_file_sha256(out_dir / "policy.pt"),
            **({"cumulative_env_steps": prior_steps + env.total_env_steps,
                "cumulative_wall_seconds": prior_wall + env.wall_seconds}
               if not init_sha or prior_steps else {}),
            "init_checkpoint_sha256": init_sha, "changes": changes,
            "signals": signals.counts, "decision_actions": dict(zip(ROSTER, actions.tolist())),
            "breakdown": outcomes, "profile_seconds": profile, "map_ids_by_env": env.map_ids,
            "opponent_pool": {
                "stage1": STAGE1_POOL,
                **({"stage1_uryuu_early": STAGE1_POOL_URYUU,
                    "stage1_uryuu_late": STAGE1B_POOL_URYUU,
                    "stage2_uryuu": STAGE2_POOL_URYUU,
                    "stage3_uryuu": STAGE3_POOL_URYUU} if args.legacy_curriculum else {}),
                "stage2": STAGE2_POOL, "stage3": STAGE3_POOL,
                "stage3_late": STAGE3_LATE_POOL,
            },
            "opponent_artifacts": opponent_artifacts,
            "opponent_draws": opponent_draws,
            "opponent_totals": opp_totals,
            "opponent_ema_final": opp_ema,
            "snapshot_pool_final": snap_pool_ids,
            "snapshot_ids_created": sorted(snap_created),
            "final_eval_argmax": final_eval,
            "drills_sha256": hashlib.sha256(
                Path(sys.modules[compile_drills.__module__].__file__).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
            "trainer_sha256": hashlib.sha256(
                Path(__file__).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest(),
            "software": {name: version(name) for name in ("numpy", "torch", "onnx", "onnxruntime")},
            "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
            "matchups": env.matchups,
            "training_clock": "first_rollout_to_final_update",
            "setup_seconds": round(setup_seconds, 3),
            "through_export_seconds": round(time.perf_counter() - started, 3),
            "stop_reason": stop_reason,
        },
    )
    print(
        f"[StrongPPO] Exported submission: {out_dir.resolve()} "
        f"(updates={completed_updates}, steps={env.total_env_steps:,}, "
        f"wall={env.wall_seconds:.2f}s, model_sha={compute_file_sha256(onnx_path)[:16]}, "
        f"receipt={receipt_path.name})",
        flush=True,
    )
    return out_dir


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(description="Train Strong-Benchmark Masked-PPO GRU bot for BVN AI Arena")
    p.add_argument("--name", type=str, default="strong_rl_benchmark")
    p.add_argument("--out-dir", type=str, default="submissions")
    p.add_argument("--artifacts-dir", type=str, default="results/train_strong_benchmark")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rollout-len", type=int, default=256)
    p.add_argument("--total-steps", type=int)
    p.add_argument("--decision-only", action="store_true")
    p.add_argument("--skip-final-eval", action="store_true")
    p.add_argument("--init-policy", help="Own policy.pt or checkpoint (new optimizer, same hidden size)")
    p.add_argument("--opponent-fighter", choices=ROSTER)
    p.add_argument("--fighter-heads", action="store_true", help="Separate actor and value heads per fighter")
    p.add_argument("--legacy-curriculum", action="store_true", help="Opt into historical fighter-specific rewards and opponent pools")
    p.add_argument("--loss-weights", nargs=4, type=float, help="Relative PPO and value weights in roster order")
    p.add_argument("--snapshot-mode", choices=("sample", "argmax"), default="sample")
    p.add_argument("--fighter-weights", nargs=4, type=float, help="P1 weights in order " + str(ROSTER))
    p.add_argument("--max-wall-sec", type=float, default=None)
    p.add_argument("--until-interrupt", action="store_true")
    p.add_argument("--delay", type=int, default=DEFAULT_OBS_DELAY_FRAMES)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=6e-5)
    p.add_argument("--ent-start", type=float, default=0.02)
    p.add_argument("--ent-end", type=float, default=0.005)
    p.add_argument("--shape-min", type=float, default=0.20)
    p.add_argument("--attempt-bonus-start", type=float, default=0.0)
    p.add_argument("--attempt-bonus-frac", type=float, default=0.45)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--stage1-frac", type=float, default=0.20)
    p.add_argument("--stage2-frac", type=float, default=0.60)
    p.add_argument("--stage3-late-frac", type=float, default=0.80)
    p.add_argument("--max-snapshots", type=int, default=6)
    p.add_argument("--snapshot-every", type=int, default=20)
    p.add_argument("--snapshot-start-update", type=int, default=130)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--checkpoint-interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--deterministic-eval", action="store_true")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--reexport-only", action="store_true",
                   help="Only export policy.pt from --artifacts-dir as ONNX+manifest into --out-dir/--name")
    args = p.parse_args()
    if args.loss_weights:
        validate_weights(args.loss_weights)
    if args.total_steps is None and args.max_wall_sec is None and not args.until_interrupt:
        args.total_steps = 10_485_760

    if args.reexport_only:
        src = Path(args.artifacts_dir) / "policy_final.pt"
        state = torch.load(src, map_location="cpu", weights_only=True)
        dest = Path(args.out_dir) / args.name
        onnx_path = export_onnx(state, dest, args.name, args.hidden, args.deterministic_eval)
        print(f"[StrongPPO] Re-exported {onnx_path} (deterministic={args.deterministic_eval})")
        return

    train(args)


if __name__ == "__main__":
    main()
