from __future__ import annotations

import hashlib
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

from .constants import DECISION_TIMEOUT_MS, NUM_ACTIONS, OBS_DIM, RULES


def historical_submission_reason(root: Path) -> str | None:
    """Recognize explicitly versioned artifacts; leave original files untouched."""
    root = Path(root)
    if root.is_file():
        root = root.parent
    for name in ("manifest.json", "training_receipt.json"):
        path = root / name
        if not path.is_file():
            continue
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # Normal parsing/validation handles malformed submissions.
        if not isinstance(meta, dict):
            continue
        if "ruleset_id" in meta and meta["ruleset_id"] != RULES["ruleset_id"]:
            return f"Historical ruleset {meta['ruleset_id']}; requires retraining under {RULES['ruleset_id']}"
        if "num_actions" in meta and (type(meta["num_actions"]) is not int or meta["num_actions"] != NUM_ACTIONS):
            return f"Historical action space {meta['num_actions']}; requires {NUM_ACTIONS} actions"
    return None


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"manifest.json in '{manifest_path.parent}' must be a JSON object")
    return data


def _assert_embedded_onnx_weights(raw: bytes) -> None:
    """Reject ONNX models referencing external data files before ORT touches the filesystem."""
    import onnx

    model = onnx.load_from_string(raw)

    def _has_external_tensor(tensor: Any) -> bool:
        return bool(
            getattr(tensor, "data_location", None) == onnx.TensorProto.EXTERNAL
            or getattr(tensor, "external_data", None)
        )

    def _walk_graph(graph: Any) -> None:
        for init in graph.initializer:
            if _has_external_tensor(init):
                raise ValueError(
                    f"ONNX model references external data for initializer '{init.name}'; "
                    "embed all weights inside a single policy.onnx file"
                )
        for s_init in graph.sparse_initializer:
            if _has_external_tensor(s_init.values) or _has_external_tensor(s_init.indices):
                raise ValueError(
                    "ONNX model references external sparse_initializer data; "
                    "embed all weights inside a single policy.onnx file"
                )
        for node in graph.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and _has_external_tensor(attr.t):
                    raise ValueError(
                        f"ONNX model references external data in node '{node.name}'; "
                        "embed all weights inside a single policy.onnx file"
                    )
                if attr.type == onnx.AttributeProto.TENSORS:
                    for t in attr.tensors:
                        if _has_external_tensor(t):
                            raise ValueError(
                                f"ONNX model references external data in node '{node.name}'; "
                                "embed all weights inside a single policy.onnx file"
                            )
                if attr.type == onnx.AttributeProto.GRAPH:
                    _walk_graph(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        _walk_graph(sub)

    _walk_graph(model.graph)


_TEXT_DIGEST_SUFFIXES = {".py", ".json", ".md", ".txt", ".toml", ".yaml", ".yml"}
_IGNORED_IDENTITY_DIRS = {"__pycache__", ".git", ".pytest_cache", ".venv"}


def submission_identity(spec: str | None) -> dict[str, str]:
    if not spec:
        return {}

    def digest(path: Path) -> str:
        if path.suffix.lower() in _TEXT_DIGEST_SUFFIXES:
            raw = path.read_bytes().replace(b"\r\n", b"\n")
            return hashlib.sha256(raw).hexdigest()
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if spec.startswith("builtin:"):
        return {"baselines.py": digest(Path(__file__).with_name("baselines.py"))}
    root = Path(spec)
    if root.is_file():
        return {root.name: digest(root)}
    if not root.is_dir():
        return {}
    manifest = root / "manifest.json"
    if manifest.is_file():
        manifest_data = _load_manifest(manifest)
        if manifest_data.get("type") == "onnx":
            filenames = ["manifest.json", "bot.py"]
            model = manifest_data.get("model_path")
            if isinstance(model, str):
                model_path = (root / model).resolve()
                if not model_path.is_relative_to(root.resolve()):
                    raise ValueError("Model must reside in its submission directory")
                filenames.append(model)
            return {name: digest(root / name) for name in filenames if (root / name).is_file()}

    # Open-track directory submissions may import helper modules or local data files;
    # hash every non-cache file inside the submission root deterministically.
    out: dict[str, str] = {}
    root_resolved = root.resolve()
    for p in sorted(root_resolved.rglob("*"), key=lambda x: x.relative_to(root_resolved).as_posix()):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root_resolved).parts
        if any(part in _IGNORED_IDENTITY_DIRS or part.startswith(".") for part in rel_parts):
            continue
        if p.suffix.lower() in {".pyc", ".pyo"}:
            continue
        out[p.relative_to(root_resolved).as_posix()] = digest(p)
    return out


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
        """Return an integer action in [0, 20] given the 84-dim float32 obs vector
        (and optional 21-dim bool legal action_mask derived solely from self 0-frame state).
        """


class OnnxPolicyBot(FighterBot):
    """Pure-RL track bot powered strictly by an exported ONNX policy network.

    Supports three standard policy signatures automatically:
      1. Stateless single-frame MLP:    obs [1, 84] -> logits [1, 21]
      2. Frame-stack / Transformer:     obs [1, K, 84] or [1, K*84] -> logits [1, 21]
      3. Recurrent GRU / LSTM memory:   (obs [1, 84] or [1, 1, 84], h_in..., [c_in...])
                                        -> (logits [1, 21], h_out..., [c_out...])
    Optionally consumes an explicit input named 'action_mask' ([1, 21] float32) if present,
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

        # Local tournament inference does not require vendor usage telemetry.
        # Apply the opt-out in each referee/worker process before its first session.
        ort.disable_telemetry_events()
        self.onnx_path = Path(onnx_path)
        self.name = name or self.onnx_path.stem
        self.deterministic = deterministic
        self.mask_invalid_actions = mask_invalid_actions

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        model_bytes = self.onnx_path.read_bytes()
        # Reject external sidecar weights explicitly before ORT loads the model,
        # preventing CWD sidecar resolution and non-ASCII Windows path decode errors.
        _assert_embedded_onnx_weights(model_bytes)
        self.session = ort.InferenceSession(
            model_bytes,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or not outputs:
            raise ValueError(f"ONNX model {onnx_path} must define at least 1 input and 1 output")

        output_shape = outputs[0].shape
        if output_shape and isinstance(output_shape[-1], int) and output_shape[-1] != NUM_ACTIONS:
            raise ValueError(f"ONNX action space {output_shape[-1]} is incompatible with {NUM_ACTIONS} actions; retrain the policy")

        self.obs_input = inputs[0]
        self.obs_input_name = self.obs_input.name
        self.mask_input_name: str | None = None
        self.state_inputs: list[tuple[str, tuple[int, ...], Any]] = []

        for inp in inputs[1:]:
            if inp.name == "action_mask":
                if inp.shape and isinstance(inp.shape[-1], int) and inp.shape[-1] != NUM_ACTIONS:
                    raise ValueError(f"ONNX action_mask requires {NUM_ACTIONS} actions")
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
        if logits.shape != (NUM_ACTIONS,) or not np.all(np.isfinite(logits)):
            raise ValueError(f"ONNX policy must return {NUM_ACTIONS} finite logits")

        # Carry recurrent states to next step
        for idx in range(len(self._states)):
            self._states[idx] = np.asarray(outs[1 + idx], dtype=self._states[idx].dtype)

        if self.mask_invalid_actions and action_mask is not None:
            mask_bool = np.asarray(action_mask, dtype=bool).reshape(NUM_ACTIONS)
            if np.any(mask_bool):
                logits = np.where(mask_bool, logits, -np.inf)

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
        timeout_ms: float = DECISION_TIMEOUT_MS,
        max_timeouts: int = 1,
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
        timeout_ms: float = DECISION_TIMEOUT_MS,
        max_timeouts: int = 1,
        max_illegal_actions: int = 1,
        load_timeout_sec: float = 15.0,
        reset_timeout_sec: float = 5.0,
        hard_act_timeout_sec: float | None = None,
        display_name: str | None = None,
    ) -> None:
        self.bot_spec = bot_spec
        self.required_track = required_track
        self.timeout_ms = timeout_ms
        self.max_timeouts = max_timeouts
        self.max_illegal_actions = max_illegal_actions
        self.load_timeout_sec = load_timeout_sec
        self.reset_timeout_sec = reset_timeout_sec
        if not 0 < timeout_ms <= DECISION_TIMEOUT_MS:
            raise ValueError(f"timeout_ms must be in (0, {DECISION_TIMEOUT_MS}]")
        self.hard_act_timeout_sec = timeout_ms / 1000.0
        if hard_act_timeout_sec is not None:
            if not np.isfinite(hard_act_timeout_sec) or hard_act_timeout_sec <= 0:
                raise ValueError("hard_act_timeout_sec must be positive and finite")
            self.hard_act_timeout_sec = min(self.hard_act_timeout_sec, hard_act_timeout_sec)
        self._override_name = display_name

        self._proc: subprocess.Popen[bytes] | None = None
        self._resp_q: queue.Queue[tuple[bytes, bytes, int]] = queue.Queue()
        self._reader_thread: threading.Thread | None = None

        self._name: str = display_name or Path(bot_spec).name
        self._track: str = "unknown"
        self.is_onnx: bool = False
        self.load_error: str | None = None

        self.latency = LatencyStats()
        self.disqualified = False
        self.disqualify_reason = ""

        self._round_started = False
        try:
            self.artifact_sha256 = submission_identity(bot_spec)
        except (ValueError, OSError) as exc:
            self.artifact_sha256 = {}
            self.load_error = f"load_error: {exc}"
            self.disqualified = True
            self.disqualify_reason = self.load_error
            return
        self._spawn()

    @property
    def name(self) -> str:
        return self._override_name or self._name

    @property
    def track(self) -> str:
        return self._track

    def _reader_loop(self, stream, q: queue.Queue[tuple[bytes, bytes, int]]) -> None:
        try:
            while True:
                hdr = self._read_exact(stream, 5)
                if hdr is None:
                    q.put((b"EOF", b"", time.monotonic_ns()))
                    return
                status = hdr[:1]
                (plen,) = struct.unpack("<I", hdr[1:5])
                if plen > 65536:
                    raise ValueError("Worker response exceeds protocol limit")
                payload = self._read_exact(stream, plen) if plen > 0 else b""
                if payload is None:
                    q.put((b"EOF", b"", time.monotonic_ns()))
                    return
                q.put((status, payload, time.monotonic_ns()))
        except Exception as exc:
            q.put((b"EOF", str(exc).encode("utf-8"), time.monotonic_ns()))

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
        popen_kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "bvn_arena._bot_worker", self.bot_spec, self.required_track],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            # Bot prints are redirected to stderr. An unread pipe can fill and
            # spuriously stall act(). Protocol errors still arrive on stdout.
            stderr=subprocess.DEVNULL,
            **popen_kwargs,
        )
        assert self._proc.stdout is not None
        self._reader_thread = threading.Thread(
            target=self._reader_loop, args=(self._proc.stdout, self._resp_q), daemon=True
        )
        self._reader_thread.start()

        try:
            status, payload, _ = self._resp_q.get(timeout=self.load_timeout_sec)
        except queue.Empty:
            self._kill_proc()
            self.load_error = f"load_timeout(>{self.load_timeout_sec}s)"
            self.disqualified = True
            self.disqualify_reason = self.load_error
            return

        if status == b"M":
            try:
                meta = json.loads(payload.decode("utf-8"))
                if not isinstance(meta, dict) or not all(k in meta for k in ("name", "track", "is_onnx")):
                    raise ValueError("invalid worker metadata")
                if submission_identity(self.bot_spec) != self.artifact_sha256:
                    raise ValueError("submission changed during load")
            except (ValueError, OSError) as exc:
                self._kill_proc()
                self.load_error = f"load_error: {exc}"
                self.disqualified = True
                self.disqualify_reason = self.load_error
                return
            self._name = str(meta["name"])
            self._track = str(meta["track"])
            self.is_onnx = bool(meta["is_onnx"])
        elif status == b"E":
            self._kill_proc()
            self.load_error = payload.decode("utf-8", errors="replace").strip()
            self.disqualified = True
            self.disqualify_reason = f"load_error: {self.load_error}"
        else:
            exit_code = self._proc.poll()
            self._kill_proc()
            self.load_error = f"worker_exited_during_load: {exit_code}"
            self.disqualified = True
            self.disqualify_reason = self.load_error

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
        if self._round_started or self._proc is None or self._proc.poll() is not None:
            # Recreate even a healthy process so round-local Python globals and
            # hidden state cannot carry information into the next round.
            self._spawn()
            if self.load_error is not None:
                return

        self._round_started = True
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
            status, resp, _ = self._resp_q.get(timeout=self.reset_timeout_sec)
        except queue.Empty:
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = f"reset_hang_timeout(>{self.reset_timeout_sec}s)"
            return

        if status != b"K":
            msg = resp.decode("utf-8", errors="replace") if status == b"E" else "worker disconnected or malformed response"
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
        packet = obs_bytes + mask_arr.tobytes()
        started = time.monotonic_ns()
        deadline = started + round(self.hard_act_timeout_sec * 1e9)
        if not self._send(b"A", packet):
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = "worker_pipe_broken_on_act"
            return 0

        status, resp, received = b"", b"", 0
        while True:
            remaining_ns = deadline - time.monotonic_ns()
            if remaining_ns <= 0:
                try:
                    status, resp, received = self._resp_q.get_nowait()
                except queue.Empty:
                    received = max(time.monotonic_ns(), deadline + 1)
                break
            try:
                status, resp, received = self._resp_q.get(timeout=remaining_ns / 1e9)
                break
            except queue.Empty:
                continue

        if received < started:
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = "worker reply predates decision request"
            return 0
        self.latency.record((received - started) / 1e6, self.hard_act_timeout_sec * 1000)
        if not status or received > deadline:
            self._kill_proc()
            self.disqualified = True
            self.disqualify_reason = f"act_hang_timeout(>{self.hard_act_timeout_sec*1000:g}ms)"
            return 0

        if status == b"O" and len(resp) == 12:
            action_val, _ = struct.unpack("<id", resp)
            ok, val, err = validate_strict_action(action_val)
            if ok:
                return val
            status, resp = b"I", err.encode()

        if status == b"I":
            msg = resp.decode("utf-8", errors="replace")
            self.latency.illegal_actions += 1
            if self.latency.illegal_actions >= self.max_illegal_actions:
                self.disqualified = True
                self.disqualify_reason = f"illegal_action({msg})"
            return 0

        msg = resp.decode("utf-8", errors="replace") if status == b"E" else "worker disconnected or malformed response"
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
    if path.is_dir() or (path.suffix in (".onnx", ".py") and path.is_file()):
        if reason := historical_submission_reason(path):
            raise ValueError(reason)

    if path.suffix == ".onnx" and path.is_file():
        return OnnxPolicyBot(path)

    if path.is_dir():
        manifest_path = path / "manifest.json"
        if manifest_path.exists():
            manifest = _load_manifest(manifest_path)
            if manifest.get("type") == "onnx":
                for flag in ("deterministic", "mask_invalid_actions"):
                    if flag in manifest and type(manifest[flag]) is not bool:
                        raise ValueError(f"{flag} must be a JSON boolean")
                model_rel = manifest.get("model_path")
                if not isinstance(model_rel, str) or not model_rel:
                    raise ValueError(f"manifest.json in '{path}' must declare a valid model_path")
                model_path = (path / model_rel).resolve()
                if not model_path.is_relative_to(path.resolve()):
                    raise ValueError("Model must reside in its submission directory")
                return OnnxPolicyBot(
                    model_path,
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
