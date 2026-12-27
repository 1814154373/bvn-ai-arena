"""Reproducible Masked-PPO (MLP / 16-frame TBPTT GRU) Trainer for BVN AI Arena.

Use an unused output name. A submission requires a completed optimizer update,
finite weights, and a policy change. Local stopping conditions apply to this run.
Pass repeated --opponent entries for a custom pool, or --opponent-checkpoint
for a frozen historical opponent with matching architecture and hidden size.
"""

from __future__ import annotations

import time
# Include cold imports when invoked as a script. Library callers measure from train().
_COMMAND_STARTED = time.perf_counter() if __name__ == "__main__" else None

import argparse
import copy
import hashlib
import platform
from importlib.metadata import version
import json
import random
import sys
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
    BudgetedVecEnv,
    TrainingBudgetExhausted,
    load_bot_from_spec,
    SandboxedBotWrapper,
)


from bvn_arena.bot_api import submission_identity
from bvn_arena.budget import compute_file_sha256


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MlpActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden: int = 256) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, num_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        feat = self.backbone(x)
        return self.actor(feat), self.critic(feat).squeeze(-1), h


class GruActorCritic(nn.Module):
    """Recurrent GRU Actor-Critic supporting both single-step rollout and TBPTT sequence training."""

    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = NUM_ACTIONS, hidden: int = 192) -> None:
        super().__init__()
        self.hidden_size = hidden
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.actor = nn.Linear(hidden, num_actions)
        self.critic = nn.Linear(hidden, 1)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_size, device=device, dtype=torch.float32)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if h is None:
            h = self.init_hidden(x.shape[0], x.device)
        enc = self.encoder(x).unsqueeze(1)  # (B, 1, H)
        out, h_next = self.gru(enc, h)
        feat = out.squeeze(1)
        return self.actor(feat), self.critic(feat).squeeze(-1), h_next

    def forward_sequence(
        self,
        obs_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_init: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll GRU across L consecutive steps with episode-boundary hidden resets (TBPTT).

        Args:
            obs_seq:  (B, L, OBS_DIM)
            done_seq: (B, L) float32 where 1.0 indicates episode terminated after step t
            h_init:   (1, B, H) hidden state entering step 0
        Returns:
            logits_seq: (B, L, NUM_ACTIONS), values_seq: (B, L)
        """
        bsz, seq_len, _ = obs_seq.shape
        h = h_init
        logits_steps: list[torch.Tensor] = []
        values_steps: list[torch.Tensor] = []
        for t in range(seq_len):
            logits_t, val_t, h_next = self.forward(obs_seq[:, t], h)
            logits_steps.append(logits_t)
            values_steps.append(val_t)
            reset_mask = (done_seq[:, t] > 0.5).view(1, bsz, 1)
            h = h_next.masked_fill(reset_mask, 0.0)
        return torch.stack(logits_steps, dim=1), torch.stack(values_steps, dim=1)


def apply_action_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, -torch.inf)


def compute_shaped_reward(
    obs_p1: np.ndarray,
    dmg_p1: np.ndarray,
    dmg_p2: np.ndarray,
    dones: np.ndarray,
    winners: np.ndarray,
) -> np.ndarray:
    rew = (dmg_p1 - dmg_p2) / 100.0
    dist = np.abs(obs_p1[:, OBS_INDEX["rel_dx"]])
    # Auto-reset returns the NEXT spawn on terminal steps.
    rew -= np.where(dones, 0.0, 0.0005 * np.clip(dist - 0.35, 0.0, 1.0))
    win_bonus = np.where(dones & (winners == 1), 3.0, 0.0)
    loss_pen = np.where(dones & (winners == 2), -3.0, 0.0)
    return (rew + win_bonus + loss_pen).astype(np.float32)


def export_onnx_submission(
    model: nn.Module,
    arch: str,
    out_dir: Path,
    bot_name: str,
    hidden: int,
    deterministic: bool,
) -> Path:
    cpu_model = copy.deepcopy(model).cpu().eval()
    onnx_path = out_dir / "policy.onnx"

    if arch == "gru":
        assert isinstance(cpu_model, GruActorCritic)

        class GruActorOnnx(nn.Module):
            def __init__(self, m: GruActorCritic) -> None:
                super().__init__()
                self.encoder = m.encoder
                self.gru = m.gru
                self.actor = m.actor

            def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                enc = self.encoder(obs).unsqueeze(1)
                out, h_out = self.gru(enc, h_in)
                return self.actor(out.squeeze(1)), h_out

        wrapper = GruActorOnnx(cpu_model).eval()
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
        )
    else:
        assert isinstance(cpu_model, MlpActorCritic)

        class MlpActorOnnx(nn.Module):
            def __init__(self, m: MlpActorCritic) -> None:
                super().__init__()
                self.backbone = m.backbone
                self.actor = m.actor

            def forward(self, obs: torch.Tensor) -> torch.Tensor:
                return self.actor(self.backbone(obs))

        wrapper = MlpActorOnnx(cpu_model).eval()
        dummy_obs = torch.zeros(1, OBS_DIM, dtype=torch.float32)
        torch.onnx.export(
            wrapper,
            (dummy_obs,),
            str(onnx_path),
            input_names=["obs"],
            output_names=["logits"],
            verbose=False,
            external_data=False,
        )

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
                "arch": arch,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return onnx_path


def _ppo_update_mlp(
    model: MlpActorCritic,
    optimizer: torch.optim.Optimizer,
    obs_buf: np.ndarray,
    mask_buf: np.ndarray,
    act_buf: np.ndarray,
    logp_buf: np.ndarray,
    adv: np.ndarray,
    ret: np.ndarray,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    b_obs = torch.from_numpy(obs_buf.reshape(-1, OBS_DIM)).to(device)
    b_mask = torch.from_numpy(mask_buf.reshape(-1, NUM_ACTIONS)).to(device)
    b_act = torch.from_numpy(act_buf.reshape(-1)).to(device)
    b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(device)
    b_adv = torch.from_numpy(adv.reshape(-1)).to(device)
    b_ret = torch.from_numpy(ret.reshape(-1)).to(device)
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

    n_samples = b_obs.shape[0]
    mb_size = max(64, n_samples // args.num_minibatches)
    for _ in range(args.ppo_epochs):
        perm = torch.randperm(n_samples, device=device)
        for start in range(0, n_samples, mb_size):
            idx = perm[start : start + mb_size]
            logits, values, _ = model(b_obs[idx])
            dist = Categorical(logits=apply_action_mask(logits, b_mask[idx]))
            new_logp = dist.log_prob(b_act[idx])
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logp - b_logp[idx])
            surr1 = ratio * b_adv[idx]
            surr2 = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * b_adv[idx]
            pg_loss = -torch.min(surr1, surr2).mean()
            v_loss = 0.5 * ((values - b_ret[idx]) ** 2).mean()
            loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()


def _ppo_update_gru_tbptt(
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
) -> bool:
    """Truncated BPTT across consecutive sequences of length `args.seq_len` (default 16 frames)."""
    t_total, n_envs = act_buf.shape
    seq_len = max(2, int(args.seq_len))
    n_chunks = t_total // seq_len
    if n_chunks <= 0:
        return False
    t_use = n_chunks * seq_len
    n_seqs = n_chunks * n_envs

    def to_seqs(arr: np.ndarray) -> torch.Tensor:
        trimmed = arr[:t_use]
        tail_shape = trimmed.shape[2:]
        reshaped = trimmed.reshape(n_chunks, seq_len, n_envs, *tail_shape)
        # (n_chunks, n_envs, seq_len, ...) -> (n_seqs, seq_len, ...)
        transposed = np.swapaxes(reshaped, 1, 2).reshape(n_seqs, seq_len, *tail_shape)
        return torch.from_numpy(np.ascontiguousarray(transposed)).to(device)

    s_obs = to_seqs(obs_buf)
    s_mask = to_seqs(mask_buf)
    s_act = to_seqs(act_buf)
    s_logp = to_seqs(logp_buf)
    s_done = to_seqs(done_buf)
    s_adv = to_seqs(adv)
    s_ret = to_seqs(ret)
    s_adv = (s_adv - s_adv.mean()) / (s_adv.std(unbiased=False) + 1e-8)

    # Initial hidden state at step 0 of every chunk: (n_chunks, n_envs, H) -> (n_seqs, H)
    h_starts = h_buf[:t_use:seq_len].reshape(n_seqs, args.hidden)
    s_h0 = torch.from_numpy(np.ascontiguousarray(h_starts)).to(device)

    mb_seqs = max(8, n_seqs // args.num_minibatches)
    for _ in range(args.ppo_epochs):
        perm = torch.randperm(n_seqs, device=device)
        for start in range(0, n_seqs, mb_seqs):
            idx = perm[start : start + mb_seqs]
            logits_seq, vals_seq = model.forward_sequence(
                s_obs[idx], s_done[idx], s_h0[idx].unsqueeze(0)
            )
            dist = Categorical(logits=apply_action_mask(logits_seq, s_mask[idx]))
            new_logp = dist.log_prob(s_act[idx])
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_logp - s_logp[idx])
            surr1 = ratio * s_adv[idx]
            surr2 = torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef) * s_adv[idx]
            pg_loss = -torch.min(surr1, surr2).mean()
            v_loss = 0.5 * ((vals_seq - s_ret[idx]) ** 2).mean()
            loss = pg_loss + args.vf_coef * v_loss - args.ent_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
    return True


def train(args: argparse.Namespace) -> Path:
    started = _COMMAND_STARTED if _COMMAND_STARTED is not None else time.perf_counter()
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")

    if args.num_envs <= 0 or (args.total_steps is not None and args.total_steps < args.num_envs):
        raise ValueError("Require --total-steps >= --num-envs > 0 for one full batch")
    if args.max_wall_sec is not None and (not np.isfinite(args.max_wall_sec) or args.max_wall_sec <= 0):
        raise ValueError("--max-wall-sec must be positive and finite")
    if args.delay < 0:
        raise ValueError("--delay must be a non-negative integer")
    max_steps = None if args.total_steps is None else (args.total_steps // args.num_envs) * args.num_envs
    if max_steps is None and args.max_wall_sec is None and not args.until_interrupt:
        raise ValueError("Choose --total-steps, --max-wall-sec, or explicit --until-interrupt")

    out_dir = Path(args.out_dir) / args.name
    if args.ppo_epochs < 1 or args.num_minibatches < 1 or args.rollout_len < 1:
        raise ValueError("PPO epochs, minibatches and rollout length must be positive")
    if args.arch == "gru":
        if args.seq_len < 2:
            raise ValueError("--seq-len must be >= 2 for GRU training")
        if min(args.rollout_len, max_steps // args.num_envs if max_steps else args.rollout_len) < args.seq_len:
            raise ValueError("Insufficient rollout to perform a GRU policy update")

    default_pool = [
        "selfplay", "selfplay", "selfplay", "selfplay",
        "builtin:VERY_HARD", "builtin:VERY_HARD", "builtin:HELL", "builtin:HELL",
    ]
    pool = args.opponent or (["selfplay"] if args.opponent_checkpoint else default_pool)
    if args.opponent_checkpoint:
        if "selfplay" not in pool:
            raise ValueError("--opponent-checkpoint requires 'selfplay' in --opponent pool")
        if not Path(args.opponent_checkpoint).is_file():
            raise ValueError(f"--opponent-checkpoint file not found: {args.opponent_checkpoint}")
    opponent_artifacts = {spec: submission_identity(spec) for spec in set(pool) if spec != "selfplay"}
    out_dir.mkdir(parents=True, exist_ok=False)

    print(
        f"[PPO] Training '{args.name}' ({args.arch}, seq_len={args.seq_len if args.arch=='gru' else 1}) "
        f"on {device} | envs={args.num_envs} | steps={max_steps if max_steps is not None else 'unbounded'} "
        f"| wall limit={args.max_wall_sec} | delay={args.delay}f | seed={args.seed}"
    )

    from bvn_arena.constants import resolve_map_pool

    resolved_maps = resolve_map_pool(getattr(args, "maps", "public"))
    env = BudgetedVecEnv(
        num_envs=args.num_envs,
        max_env_steps=max_steps,
        max_wall_sec=args.max_wall_sec,
        defer_wall_clock=True,
        obs_delay_frames=args.delay,
        base_seed=args.seed,
        map_ids=resolved_maps,
        log_interval_steps=max(args.num_envs * 32, (max_steps // 10 if max_steps else 100_000)),
    )
    obs_p1, obs_p2 = env.reset_all(base_seed=args.seed)
    mask_p1, mask_p2 = env.action_masks_all()

    if args.arch == "gru":
        model: nn.Module = GruActorCritic(OBS_DIM, NUM_ACTIONS, hidden=args.hidden).to(device)
    else:
        model = MlpActorCritic(OBS_DIM, NUM_ACTIONS, hidden=args.hidden).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    # Keep the latest complete weights so timeout / interrupt NEVER loses training progress
    last_complete_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    initial_state = last_complete_state
    completed_updates = 0
    stop_reason = "completed"

    sp_history: list[dict[str, torch.Tensor]] = [copy.deepcopy(last_complete_state)]
    sp_model: nn.Module = (
        GruActorCritic(OBS_DIM, NUM_ACTIONS, hidden=args.hidden).to(device)
        if args.arch == "gru"
        else MlpActorCritic(OBS_DIM, NUM_ACTIONS, hidden=args.hidden).to(device)
    )
    sp_model.load_state_dict(sp_history[-1])
    sp_model.eval()

    checkpoint_sha = None
    if args.opponent_checkpoint:
        with Path(args.opponent_checkpoint).open("rb") as checkpoint:
            checkpoint_sha = hashlib.file_digest(checkpoint, "sha256").hexdigest()
            checkpoint.seek(0)
            sp_model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))

    opponent_draws = {spec: 0 for spec in pool}
    history_choices = []
    # Cache per-(env, spec) opponent wrappers so episode ends reset state without re-loading ONNX/bot.py.
    opponent_cache: dict[tuple[int, str], SandboxedBotWrapper] = {}

    def sample_opponent(idx):
        spec = pool[int(rng.integers(len(pool)))]
        opponent_draws[spec] += 1
        if spec == "selfplay":
            return None
        key = (idx, spec)
        bot = opponent_cache.get(key)
        if bot is None:
            bot = SandboxedBotWrapper(load_bot_from_spec(spec), timeout_ms=float("inf"))
            opponent_cache[key] = bot
        f1, f2 = env.matchups[idx]
        bot.reset(f2, f1, side=1, seed=int(rng.integers(1, 2**31-1)))
        if bot.disqualified:
            raise ValueError(bot.disqualify_reason)
        return bot

    env_scripted_bots = [sample_opponent(idx) for idx in range(args.num_envs)]
    h_p1 = model.init_hidden(args.num_envs, device) if isinstance(model, GruActorCritic) else None
    h_p2 = sp_model.init_hidden(args.num_envs, device) if isinstance(sp_model, GruActorCritic) else None

    # Cold imports, vectors, model/Adam and opponent loading never consume the
    # caller's optional active-training window. They are still disclosed on the receipt.
    t_start = time.perf_counter()
    setup_seconds = t_start - started
    env.begin_training()
    update = 0

    try:
        while env.remaining_steps >= args.num_envs and not env.budget_exhausted:
            update += 1
            steps_this_rollout = args.rollout_len if max_steps is None else min(args.rollout_len, env.remaining_steps // args.num_envs)
            if steps_this_rollout <= 0:
                break

            if update % 6 == 0 and not args.opponent_checkpoint:
                sp_history.append(copy.deepcopy(last_complete_state))
                if len(sp_history) > 8:
                    sp_history.pop(0)
                slot = int(rng.integers(len(sp_history)))
                history_choices.append({"update": update, "pool_index": slot})
                sp_model.load_state_dict(sp_history[slot])
                if h_p2 is not None:
                    h_p2.zero_()
                sp_model.eval()

            obs_buf = np.zeros((steps_this_rollout, args.num_envs, OBS_DIM), dtype=np.float32)
            mask_buf = np.zeros((steps_this_rollout, args.num_envs, NUM_ACTIONS), dtype=bool)
            act_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.int64)
            logp_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.float32)
            rew_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.float32)
            done_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.float32)
            val_buf = np.zeros((steps_this_rollout, args.num_envs), dtype=np.float32)
            h_buf = (
                np.zeros((steps_this_rollout, args.num_envs, args.hidden), dtype=np.float32)
                if args.arch == "gru"
                else None
            )

            recent_ep = 0
            recent_w = 0
            collected_t = 0
            hit_budget_mid_rollout = False

            for t in range(steps_this_rollout):
                if env.budget_exhausted:
                    hit_budget_mid_rollout = True
                    stop_reason = "wall_or_step_budget_reached"
                    break

                obs_buf[t] = obs_p1
                mask_buf[t] = mask_p1
                if h_buf is not None and h_p1 is not None:
                    h_buf[t] = h_p1.squeeze(0).detach().cpu().numpy()

                with torch.no_grad():
                    o1_t = torch.from_numpy(obs_p1).to(device)
                    m1_t = torch.from_numpy(mask_p1).to(device)
                    logits1, vals1, h_p1_next = model(o1_t, h_p1)
                    dist1 = Categorical(logits=apply_action_mask(logits1, m1_t))
                    a1_t = dist1.sample()
                    logp1_t = dist1.log_prob(a1_t)

                    o2_t = torch.from_numpy(obs_p2).to(device)
                    m2_t = torch.from_numpy(mask_p2).to(device)
                    logits2, _, h_p2_next = sp_model(o2_t, h_p2)
                    a2_sp = Categorical(logits=apply_action_mask(logits2, m2_t)).sample().cpu().numpy()

                    a2 = a2_sp.astype(np.uint8)
                    for idx in range(args.num_envs):
                        bot = env_scripted_bots[idx]
                        if bot is not None:
                            a2[idx] = bot.act(obs_p2[idx], mask_p2[idx])
                            if bot.disqualified:
                                raise ValueError(bot.disqualify_reason)

                a1_np = a1_t.cpu().numpy()
                act_buf[t] = a1_np
                logp_buf[t] = logp1_t.cpu().numpy()
                val_buf[t] = vals1.cpu().numpy()

                try:
                    next_o1, next_o2, dones, winners, dmg1, dmg2 = env.step_batch(a1_np, a2)
                except TrainingBudgetExhausted as exc:
                    hit_budget_mid_rollout = True
                    stop_reason = f"budget_exhausted({exc})"
                    break

                next_m1, next_m2 = env.action_masks_all()
                rew_buf[t] = compute_shaped_reward(next_o1, dmg1, dmg2, dones, winners)
                done_buf[t] = dones.astype(np.float32)
                collected_t = t + 1

                if h_p1_next is not None:
                    done_mask_t = torch.from_numpy(dones).to(device).view(1, args.num_envs, 1)
                    h_p1 = h_p1_next.masked_fill(done_mask_t, 0.0)
                if h_p2_next is not None:
                    done_mask_t = torch.from_numpy(dones).to(device).view(1, args.num_envs, 1)
                    h_p2 = h_p2_next.masked_fill(done_mask_t, 0.0)

                for idx in range(args.num_envs):
                    if dones[idx]:
                        recent_ep += 1
                        if winners[idx] == 1:
                            recent_w += 1
                        env_scripted_bots[idx] = sample_opponent(idx)

                obs_p1, obs_p2 = next_o1, next_o2
                mask_p1, mask_p2 = next_m1, next_m2

            if collected_t == 0:
                break

            # Do not launch a fresh optimizer update after the optional wall deadline.
            # An update already in progress is atomic and its real duration is recorded.
            if not hit_budget_mid_rollout and (args.max_wall_sec is None or env.wall_seconds < args.max_wall_sec):
                with torch.no_grad():
                    _, next_val, _ = model(torch.from_numpy(obs_p1).to(device), h_p1)
                    next_val_np = next_val.cpu().numpy()

                r_slice = rew_buf[:collected_t]
                d_slice = done_buf[:collected_t]
                v_slice = val_buf[:collected_t]

                adv = np.zeros_like(r_slice)
                last_gae = np.zeros(args.num_envs, dtype=np.float32)
                for t in reversed(range(collected_t)):
                    non_terminal = 1.0 - d_slice[t]
                    next_v = next_val_np if t == collected_t - 1 else v_slice[t + 1]
                    delta = r_slice[t] + args.gamma * next_v * non_terminal - v_slice[t]
                    last_gae = delta + args.gamma * args.gae_lambda * non_terminal * last_gae
                    adv[t] = last_gae
                ret = adv + v_slice

                updated = True
                if isinstance(model, GruActorCritic):
                    assert h_buf is not None
                    updated = _ppo_update_gru_tbptt(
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
                    )
                else:
                    assert isinstance(model, MlpActorCritic)
                    _ppo_update_mlp(
                        model,
                        optimizer,
                        obs_buf[:collected_t],
                        mask_buf[:collected_t],
                        act_buf[:collected_t],
                        logp_buf[:collected_t],
                        adv,
                        ret,
                        device,
                        args,
                    )

                if updated:
                    completed_updates += 1
                    last_complete_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }
                    if args.checkpoint_interval > 0 and completed_updates % args.checkpoint_interval == 0:
                        torch.save(last_complete_state, out_dir / "checkpoint_latest.pt")

            if update % 6 == 0 or hit_budget_mid_rollout or env.remaining_steps < args.num_envs:
                elapsed = time.perf_counter() - t_start
                sps = env.total_env_steps / max(elapsed, 1e-6)
                wr = (recent_w / recent_ep * 100.0) if recent_ep > 0 else 0.0
                step_goal = f"/{max_steps:,d}" if max_steps is not None else ""
                print(
                    f"  Update {update:4d} (done={completed_updates:3d}) | "
                    f"steps={env.total_env_steps:9,d}{step_goal} | "
                    f"SPS={sps:8,.0f} | ep={recent_ep:4d} | P1_WR={wr:5.1f}%"
                )

            if hit_budget_mid_rollout:
                break
    except (TrainingBudgetExhausted, KeyboardInterrupt) as exc:
        stop_reason = f"graceful_stop({exc})"
        print(f"[PPO] Stopping cleanly: {stop_reason}")
    policy_changed = any(
        not torch.equal(t, initial_state[key])
        for key, t in last_complete_state.items() if not key.startswith("critic.")
    )
    if not completed_updates or not policy_changed or not all(torch.isfinite(t).all() for t in last_complete_state.values()):
        raise RuntimeError("No completed finite PPO policy change; no submission exported")
    env.freeze_clock()
    model.load_state_dict(last_complete_state)
    torch.save(last_complete_state, out_dir / "policy.pt")
    onnx_path = export_onnx_submission(
        model=model,
        arch=args.arch,
        out_dir=out_dir,
        bot_name=args.name,
        hidden=args.hidden,
        deterministic=args.deterministic_eval,
    )
    receipt_path = env.save_receipt(
        out_dir,
        bot_name=args.name,
        model_path=onnx_path,
        extra_meta={
            "algorithm": (
                f"Masked-PPO ({args.arch}, seq_len={args.seq_len if args.arch=='gru' else 1}) "
                "+ Dynamic Pool & Historical Self-Play"
            ),
            "hidden": args.hidden,
            "seq_len": args.seq_len if args.arch == "gru" else 1,
            "lr": args.lr,
            "completed_updates": completed_updates,
            "policy_changed": policy_changed,
            "training_args": vars(args),
            "opponent_pool": pool,
            "opponent_artifacts": opponent_artifacts,
            "opponent_draws": opponent_draws,
            "opponent_checkpoint_sha256": checkpoint_sha,
            "selfplay_history_choices": history_choices,
            "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "software": {name: version(name) for name in ("numpy", "torch", "onnx", "onnxruntime")},
            "device": str(device),
            "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
            "matchups": env.matchups,
            "map_ids_by_env": env.map_ids,
            "training_clock": "first_rollout_to_final_update",
            "setup_seconds": setup_seconds,
            "through_export_seconds": time.perf_counter() - started,
            "stop_reason": stop_reason,
        },
    )
    print(
        f"[PPO] Exported submission for independent validation: {out_dir.resolve()} "
        f"(updates={completed_updates}, steps={env.total_env_steps:,}, "
        f"wall={env.wall_seconds:.2f}s, receipt={receipt_path.name})"
    )


    return out_dir


def main() -> None:
    # Keep the parent process's encoding while tolerating unencodable log characters.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    p = argparse.ArgumentParser(description="Train a Masked-PPO (MLP/TBPTT-GRU) bot for BVN AI Arena")
    p.add_argument("--name", type=str, default="ppo_gru_v2")
    p.add_argument("--arch", choices=("mlp", "gru"), default="gru")
    p.add_argument("--seq-len", type=int, default=16, help="TBPTT sequence length for GRU training")
    p.add_argument("--out-dir", type=str, default="submissions")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rollout-len", type=int, default=128)
    p.add_argument("--total-steps", type=int, help="Optional stopping point for this job")
    p.add_argument("--until-interrupt", action="store_true", help="Explicitly train until stopped")
    p.add_argument("--max-wall-sec", type=float, default=None,
                   help="Optional active training window in seconds; cold setup and export are reported separately")
    p.add_argument("--opponent", action="append", help="Repeat for each pool entry: builtin, submission path or selfplay")
    p.add_argument("--opponent-checkpoint", help="Use a matching architecture policy.pt for the selfplay pool entry")
    p.add_argument("--checkpoint-interval", type=int, default=10)
    p.add_argument("--delay", type=int, default=DEFAULT_OBS_DELAY_FRAMES)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--maps", type=str, default="public", help="Map pool: public (default), standard_arena, or comma IDs")
    p.add_argument("--deterministic-eval", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
