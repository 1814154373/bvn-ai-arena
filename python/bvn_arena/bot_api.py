from __future__ import annotations

import importlib.util
import inspect
import json
import queue
import struct
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .constants import NUM_ACTIONS, OBS_DIM


class FighterBot(ABC):
    """Unified submission interface every AI Agent's finished fighting bot must implement."""

    name: str = "UnnamedBot"
    track: str = "open"  # "pure_rl" or "open"

    def reset(
        self,
        fighter_id: str,
        opp_fighter_id: str,
        side: int,
        seed: int = 0,
    ) -> None:
        """Called at the start of every round. side is 0 (P1) or 1 (P2).
        Observations are canonically mirrored so every bot plays as if spawning on P1 side.
        """

    @abstractmethod
    def act(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        """Return an integer action in [0, 18] given the 84-dim float32 obs vector
        (and optional 19-dim bool legal action_mask derived solely from self 0-frame state).
        """


class OnnxPolicyBot(FighterBot):
    """Pure-RL track bot powered strictly by an exported ONNX policy network.

    Supports three standard policy signatures automatically:
      1. Stateless single-frame MLP:    obs [1, 84] -> logits [1, 19]
      2. Frame-stack / Transformer:     obs [1, K, 84] or [1, K*84] -> logits [1, 19]
      3. Recurrent GRU / LSTM memory:   (obs [1, 84] or [1, 1, 84], h_in..., [c_in...])
                                        -> (logits [1, 19], h_out..., [c_out...])
    Optionally consumes an explicit input named 'action_mask' ([1, 19] float32) if present,
    or applies action masking to output logits when `mask_invalid_actions=True`.
    """

    track = "pure_rl"

    def __init__(
        self,
        onnx_path: str | Path,
        name: str | None = None,
        deterministic: bool = True,
        mask_invalid_actions: bool = False,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.name = name or self.onnx_path.stem
        self.deterministic = deterministic
        self.mask_invalid_actions = mask_invalid_actions

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or not outputs:
            raise ValueError(f"ONNX model {onnx_path} must define at least 1 input and 1 output")

        self.obs_input = inputs[0]
        self.obs_input_name = self.obs_input.name
        self.mask_input_name: str | None = None
        self.state_inputs: list[tuple[str, tuple[int, ...], Any]] = []

        for inp in inputs[1:]:
            if inp.name == "action_mask":
                self.mask_input_name = inp.name
            else:
                resolved_shape = tuple(
                    int(d) if isinstance(d, int) and d > 0 else 1 for d in inp.shape
                )
                np_dtype = np.float16 if "float16" in str(inp.type) else np.float32
                self.state_inputs.append((inp.name, resolved_shape, np_dtype))

        self.output_names = [o.name for o in outputs]
        if len(outputs) - 1 < len(self.state_inputs):
            raise ValueError(
                f"ONNX recurrent model {onnx_path} has {len(self.state_inputs)} state inputs "
                f"but only {len(outputs) - 1} state outputs"
            )

        # Detect single-frame vs frame-stacking vs 3D-seq obs input shape
        obs_shape = self.obs_input.shape
        self.obs_rank = len(obs_shape)
        if self.obs_rank == 3:
            seq_len = obs_shape[1]
            self.history_len = int(seq_len) if isinstance(seq_len, int) and seq_len > 0 else 1
            self.flat_history = False
        elif self.obs_rank == 2:
            feat_dim = obs_shape[1]
            if isinstance(feat_dim, int) and feat_dim > OBS_DIM and feat_dim % OBS_DIM == 0:
                self.history_len = feat_dim // OBS_DIM
                self.flat_history = True
            else:
                self.history_len = 1
                self.flat_history = False
        else:
            raise ValueError(f"Unsupported ONNX obs input rank {self.obs_rank}: {obs_shape}")

        self._history: deque[np.ndarray] = deque(maxlen=self.history_len)
        self._states: list[np.ndarray] = []
        self._rng = np.random.default_rng(0)
        self._reset_internal_state()

    def _reset_internal_state(self) -> None:
        self._history.clear()
        self._states = [
            np.zeros(shape, dtype=dtype) for _, shape, dtype in self.state_inputs
        ]

    def reset(
        self,
        fighter_id: str,
        opp_fighter_id: str,
        side: int,
        seed: int = 0,
    ) -> None:
        self._rng = np.random.default_rng(seed + side * 9973)
        self._reset_internal_state()

    def act(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        frame = np.asarray(obs, dtype=np.float32).reshape(OBS_DIM)
        if self.history_len > 1 or self.obs_rank == 3:
            if not self._history:
                for _ in range(self.history_len):
                    self._history.append(frame)
            else:
                self._history.append(frame)
            seq = np.stack(list(self._history), axis=0)  # (K, 84)
            if self.flat_history:
                x = seq.reshape(1, self.history_len * OBS_DIM)
            else:
                x = seq.reshape(1, self.history_len, OBS_DIM)
        else:
            x = frame.reshape(1, OBS_DIM)

        feed: dict[str, np.ndarray] = {self.obs_input_name: x}
        if self.mask_input_name is not None:
            m = (
                np.asarray(action_mask, dtype=np.float32).reshape(1, NUM_ACTIONS)
                if action_mask is not None
                else np.ones((1, NUM_ACTIONS), dtype=np.float32)
            )
            feed[self.mask_input_name] = m
        for (sname, _, _), sval in zip(self.state_inputs, self._states):
            feed[sname] = sval

        outs = self.session.run(self.output_names, feed)
        logits = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        if logits.shape[0] < NUM_ACTIONS:
            raise ValueError(f"ONNX logits length {logits.shape[0]} < {NUM_ACTIONS}")
        logits = logits[:NUM_ACTIONS]

        # Carry recurrent states to next step
        for idx in range(len(self._states)):
            self._states[idx] = np.asarray(outs[1 + idx], dtype=self._states[idx].dtype)

        if self.mask_invalid_actions and action_mask is not None:
            mask_bool = np.asarray(action_mask, dtype=bool).reshape(NUM_ACTIONS)
            if np.any(mask_bool):
                logits = np.where(mask_bool, logits, -1e9)

        if self.deterministic:
            return int(np.argmax(logits))
        shifted = logits - np.max(logits)
        probs = np.exp(shifted)
        total = float(np.sum(probs))
        if not np.isfinite(total) or total <= 0.0:
            return int(np.argmax(logits))
        probs /= total
        return int(self._rng.choice(NUM_ACTIONS, p=probs))


@dataclass
class LatencyStats:
    calls: int = 0
    total_ms: float = 0.0
    max_ms: float = 0.0
    timeouts: int = 0
    illegal_actions: int = 0
    samples_ms: list[float] = field(default_factory=list)

    def record(self, dt_ms: float, soft_timeout_ms: float) -> None:
        self.calls += 1
        self.total_ms += dt_ms
        if dt_ms > self.max_ms:
            self.max_ms = dt_ms
        if dt_ms > soft_timeout_ms:
            self.timeouts += 1
        self.samples_ms.append(dt_ms)

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.calls if self.calls else 0.0

    @property
    def p99_ms(self) -> float:
        if not self.samples_ms:
            return 0.0
        return float(np.percentile(self.samples_ms, 99))


def validate_strict_action(raw_action: object) -> tuple[bool, int, str]:
    if isinstance(raw_action, bool) or isinstance(raw_action, np.bool_):
        return False, 0, f"bool action not allowed: {raw_action!r}"
    if not isinstance(raw_action, (int, np.integer)):
        return False, 0, f"non-integer action: {type(raw_action).__name__}({raw_action!r})"
    val = int(raw_action)
    if val < 0 or val >= NUM_ACTIONS:
        return False, 0, f"out-of-range action: {val} (expected 0..{NUM_ACTIONS - 1})"
    return True, val, ""


class SandboxedBotWrapper:
    """In-process wrapper (for fast unit tests / debugging) with strict action & exception guards."""

    def __init__(
        self,
        bot: FighterBot,
        timeout_ms: float = 5.0,
        max_timeouts: int = 15,
        max_illegal_actions: int = 1,
        display_name: str | None = None,
    ) -> None:
        self.bot = bot
        self.timeout_ms = timeout_ms
        self.max_timeouts = max_timeouts
        self.max_illegal_actions = max_illegal_actions
        self._display_name = display_name or str(bot.name)
        self.latency = LatencyStats()
        self.disqualified = False
        self.disqualify_reason = ""

        sig = inspect.signature(bot.act)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        self._accepts_mask = len(params) >= 2 or any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )

    @property
    def name(self) -> str:
        return self._display_name

    @property
    def track(self) -> str:
        return self.bot.track

    def reset_match_stats(self) -> None:
        self.latency = LatencyStats()
        self.disqualified = False
        self.disqualify_reason = ""

    def reset(self, fighter_id: str, opp_fighter_id: str, side: int, seed: int) -> None:
        self.disqualified = False
        self.disqualify_reason = ""
        try:
            self.bot.reset(fighter_id, opp_fighter_id, side, seed)
        except Exception as exc:
            self.disqualified = True
            self.disqualify_reason = f"reset_exception: {exc}"

    def act(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        if self.disqualified:
            return 0
        obs_copy = np.array(obs, dtype=np.float32, copy=True)
        obs_copy.setflags(write=False)
        mask_copy = None
        if action_mask is not None:
            mask_copy = np.array(action_mask, dtype=bool, copy=True)
            mask_copy.setflags(write=False)

        t0 = time.perf_counter()
        try:
            raw = self.bot.act(obs_copy, mask_copy) if self._accepts_mask else self.bot.act(obs_copy)
        except Exception as exc:
            self.disqualified = True
            self.disqualify_reason = f"act_exception: {exc}"
            return 0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.latency.record(dt_ms, self.timeout_ms)

        ok, val, err = validate_strict_action(raw)
        if not ok:
            self.latency.illegal_actions += 1
            if self.latency.illegal_actions >= self.max_illegal_actions:
                self.disqualified = True
                self.disqualify_reason = f"illegal_action({err})"
            return 0

        if self.latency.timeouts >= self.max_timeouts:
            self.disqualified = True
            self.disqualify_reason = (
                f"exceeded timeout {self.timeout_ms}ms {self.latency.timeouts} times"
            )
        return val

    def close(self) -> None:
        pass


class SubprocessBotRunner:
    """True OS-process isolated Bot referee runner.

    Runs each untrusted Bot in a separate Python child process communicating over
    binary-framed pipes with hard wall-clock watchdog timeouts on load(), reset(), and act().
    Infinite loops, crashes, or illegal actions terminate only the offending worker without
    affecting the referee or other competitors.
    """

    def __init__(
        self,
        bot_spec: str,
        required_track: str = "open",
        timeout_ms: float = 5.0,
        max_timeouts: int = 15,
        max_illegal_actions: int = 1,
        load_timeout_sec: float = 15.0,
        reset_timeout_sec: float = 5.0,
        hard_act_timeout_sec: float = 0.25,
        display_name: str | None = None,
    ) -> None:
        self.bot_spec = bot_spec
        self.required_track = required_track
        self.timeout_ms = timeout_ms
        self.max_timeouts = max_timeouts
        self.max_illegal_actions = max_illegal_actions
        self.load_timeout_sec = load_timeout_sec
        self.reset_timeout_sec = reset_timeout_sec
        self.hard_act_timeout_sec = max(hard_act_timeout_sec, timeout_ms / 1000.0 * 10.0)
        self._override_name = display_name

        self._proc: subprocess.Popen[bytes] | None = None
        self._resp_q: queue.Queue[tuple[bytes, bytes]] = queue.Queue()
        self._reader_thread: threading.Thread | None = None

        self._name: str = display_name or Path(bot_spec).name
        self._track: str = "unknown"
        self.is_onnx: bool = False
        self.load_error: str | None = None

        self.latency = LatencyStats()
        self.disqualified = False
        self.disqualify_reason = ""

        self._spawn()

    @property
    def name(self) -> str:
        return self._override_name or self._name

    @property
    def track(self) -> str:
        return self._track

    def _reader_loop(self, stream, q: queue.Queue[tuple[bytes, bytes]]) -> None:
        try:
            while True:
                hdr = self._read_exact(stream, 5)
                if hdr is None:
                    q.put((b"EOF", b""))
                    return
                status = hdr[:1]
                (plen,) = struct.unpack("<I", hdr[1:5])
                payload = self._read_exact(stream, plen) if plen > 0 else b""
                if payload is None:
                    q.put((b"EOF", b""))
                    return
                q.put((status, payload))
        except Exception as exc:
            q.put((b"EOF", str(exc).encode("utf-8")))

    @staticmethod
    def _read_exact(stream, n: int) -> bytes | None:
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def _spawn(self) -> None:
        self._kill_proc()
        self.load_error = None
        self._resp_q = queue.Queue()
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "bvn_arena._bot_worker", self.bot_spec, self.required_track],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self._proc.stdout is not None
        self._reader_thread = threading.Thread(
            target=self._reader_loop, args=(self._proc.stdout, self._resp_q), daemon=True
        )
        self._reader_thread.start()

        try:
            status, payload = self._resp_q.get(timeout=self.load_timeout_sec)
        except queue.Empty:
            self._kill_proc()
            self.load_error = f"load_timeout(>{self.load_timeout_sec}s)"
            self.disqualified = True
            self.disqualify_reason = self.load_error
            return

        if status == b"M":
            meta = json.loads(payload.decode("utf-8"))
            self._name = str(meta["name"])
            self._track = str(meta["track"])
            self.is_onnx = bool(meta["is_onnx"])
        elif status == b"E":
            self._kill_proc()
            self.load_error = payload.decode("utf-8", errors="replace").strip()
            self.disqualified = True
            self.disqualify_reason = f"load_error: {self.load_error}"
        else:
            stderr_tail = self._drain_stderr()
            self._kill_proc()
            self.load_error = f"worker_exited_during_load: {stderr_tail}"
            self.disqualified = True
            self.disqualify_reason = self.load_error

    def _drain_stderr(self) -> str:
        if self._proc is None or self._proc.stderr is None:
            return ""
        try:
            if self._proc.poll() is not None:
                return self._proc.stderr.read().decode("utf-8", errors="replace")[-400:].strip()
        except Exception:
            pass
        return ""

    def _kill_proc(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
            self._proc = None

    def _send(self, op: bytes, payload: bytes = b"") -> bool:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            return False
        try:
            self._proc.stdin.write(op + struct.pack("<I", len(payload)) + payload)
            self._proc.stdin.flush()
            return True
        except OSError:
            return False

    def reset_match_stats(self) -> None:
        self.latency = LatencyStats()
        self.disqualified = False
        self.disqualify_reason = ""

    def reset(self, fighter_id: str, opp_fighter_id: str, side: int, seed: int) -> None:
        self.disqualified = False
        self.disqualify_reason = ""
        if self.load_error is not None:
            self.disqualified = True
            self.disqualify_reason = f"load_error: {self.load_error}"
            return
        if self._proc is None or self._proc.poll() is not None:
            # Automatically respawn if worker died in a previous match
            self._spawn()
            if self.load_error is not None:
                return

        payload = json.dumps(
            {
                "fighter_id": fighter_id,
                "opp_fighter_id": opp_fighter_id,
                "side": int(side),
                "seed": int(seed),
            }
        ).encode("utf-8")
        if not self._send(b"R", payload):
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = "worker_pipe_broken_on_reset"
            return

        try:
            status, resp = self._resp_q.get(timeout=self.reset_timeout_sec)
        except queue.Empty:
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = f"reset_hang_timeout(>{self.reset_timeout_sec}s)"
            return

        if status != b"K":
            msg = resp.decode("utf-8", errors="replace") if status == b"E" else self._drain_stderr()
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = f"reset_failed: {msg}"

    def act(self, obs: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        if self.disqualified:
            return 0
        obs_bytes = np.asarray(obs, dtype=np.float32).reshape(OBS_DIM).tobytes()
        mask_arr = (
            np.asarray(action_mask, dtype=np.uint8).reshape(NUM_ACTIONS)
            if action_mask is not None
            else np.ones(NUM_ACTIONS, dtype=np.uint8)
        )
        if not self._send(b"A", obs_bytes + mask_arr.tobytes()):
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = "worker_pipe_broken_on_act"
            return 0

        try:
            status, resp = self._resp_q.get(timeout=self.hard_act_timeout_sec)
        except queue.Empty:
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = f"act_hang_timeout(>{self.hard_act_timeout_sec*1000:.0f}ms)"
            return 0

        if status == b"O" and len(resp) == 12:
            action_val, bot_dt_ms = struct.unpack("<id", resp)
            self.latency.record(bot_dt_ms, self.timeout_ms)
            if self.latency.timeouts >= self.max_timeouts:
                self.disqualified = True
                self.disqualify_reason = (
                    f"exceeded timeout {self.timeout_ms}ms {self.latency.timeouts} times"
                )
            return int(action_val)

        if status == b"I":
            msg = resp.decode("utf-8", errors="replace")
            self.latency.illegal_actions += 1
            if self.latency.illegal_actions >= self.max_illegal_actions:
                self.disqualified = True
                self.disqualify_reason = f"illegal_action({msg})"
            return 0

        msg = resp.decode("utf-8", errors="replace") if status == b"E" else self._drain_stderr()
        self._kill_proc()
        self.disqualified = True
        self.disqualify_reason = f"act_crash_or_error: {msg}"
        return 0

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._send(b"Q")
            try:
                self._proc.wait(timeout=1.0)
            except Exception:
                pass
        self._kill_proc()

    def __enter__(self) -> SubprocessBotRunner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def load_bot_from_spec(spec: str) -> FighterBot:
    """Load a bot by built-in name (e.g. 'builtin:L3'), ONNX path (.onnx), or submission directory/bot.py."""
    if spec.startswith("builtin:"):
        from .baselines import create_baseline_bot

        return create_baseline_bot(spec.split(":", 1)[1])

    path = Path(spec)
    if path.suffix == ".onnx" and path.is_file():
        return OnnxPolicyBot(path)

    if path.is_dir():
        manifest_path = path / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("type") == "onnx":
                return OnnxPolicyBot(
                    path / manifest["model_path"],
                    name=manifest.get("name", path.name),
                    deterministic=bool(manifest.get("deterministic", True)),
                    mask_invalid_actions=bool(manifest.get("mask_invalid_actions", False)),
                )
        bot_py = path / "bot.py"
    else:
        bot_py = path

    if not bot_py.is_file():
        raise FileNotFoundError(f"Cannot load bot from spec '{spec}' (missing {bot_py})")

    mod_name = f"bvn_submitted_bot_{abs(hash(str(bot_py.resolve())))}"
    module_spec = importlib.util.spec_from_file_location(mod_name, bot_py)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Unable to import bot module: {bot_py}")
    module: Any = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    if not hasattr(module, "create_bot"):
        raise AttributeError(f"{bot_py} must define a `create_bot() -> FighterBot` factory function")
    bot = module.create_bot()
    if not isinstance(bot, FighterBot):
        raise TypeError(f"{bot_py}.create_bot() must return a FighterBot instance")
    return bot
