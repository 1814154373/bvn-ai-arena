"""Isolated child worker process for executing a single FighterBot under referee supervision.

Binary framing protocol on stdin/stdout (little-endian):
  Request header: 1-byte op + 4-byte uint32 payload_len + payload
    - b'R': reset(json {"fighter_id", "opp_fighter_id", "side", "seed"})
    - b'A': act(336 bytes float32 obs + 19 bytes uint8 mask)
    - b'Q': quit
  Response header: 1-byte status + 4-byte uint32 payload_len + payload
    - b'M': meta ready (json {"name", "track", "class_name", "is_onnx"})
    - b'K': reset ok (empty payload)
    - b'O': act ok (4-byte int32 action + 8-byte float64 bot_dt_ms)
    - b'I': illegal action (utf-8 message)
    - b'E': exception/error (utf-8 message)
"""

from __future__ import annotations

import inspect
import json
import struct
import sys
import time
import traceback

import numpy as np

from .bot_api import OnnxPolicyBot, load_bot_from_spec
from .constants import NUM_ACTIONS, OBS_DIM


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _send_frame(stream, status: bytes, payload: bytes = b"") -> None:
    stream.write(status + struct.pack("<I", len(payload)) + payload)
    stream.flush()


def _validate_strict_action(raw_action: object) -> tuple[bool, int, str]:
    if isinstance(raw_action, bool) or isinstance(raw_action, np.bool_):
        return False, 0, f"bool action not allowed: {raw_action!r}"
    if not isinstance(raw_action, (int, np.integer)):
        return False, 0, f"non-integer action: {type(raw_action).__name__}({raw_action!r})"
    val = int(raw_action)
    if val < 0 or val >= NUM_ACTIONS:
        return False, 0, f"out-of-range action: {val} (expected 0..{NUM_ACTIONS - 1})"
    return True, val, ""


def main() -> None:
    # Keep stdin/stdout binary streams strictly dedicated to protocol; redirect print() to stderr
    in_bin = sys.stdin.buffer
    out_bin = sys.stdout.buffer
    sys.stdout = sys.stderr

    if len(sys.argv) < 2:
        _send_frame(out_bin, b"E", b"Missing bot spec argument")
        return

    bot_spec = sys.argv[1]
    required_track = sys.argv[2] if len(sys.argv) >= 3 else "open"

    try:
        bot = load_bot_from_spec(bot_spec)
        if required_track == "pure_rl":
            if not isinstance(bot, OnnxPolicyBot) or bot.track != "pure_rl":
                _send_frame(
                    out_bin,
                    b"E",
                    (
                        f"pure_rl track requires an OnnxPolicyBot submission "
                        f"(manifest.json with type='onnx' or .onnx file), "
                        f"got {type(bot).__name__} (track={bot.track})"
                    ).encode("utf-8"),
                )
                return

        sig = inspect.signature(bot.act)
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        accepts_mask = len(params) >= 2 or any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
        meta = json.dumps(
            {
                "name": str(bot.name),
                "track": str(bot.track),
                "class_name": type(bot).__name__,
                "is_onnx": isinstance(bot, OnnxPolicyBot),
            }
        ).encode("utf-8")
        _send_frame(out_bin, b"M", meta)
    except Exception:
        _send_frame(out_bin, b"E", traceback.format_exc().encode("utf-8"))
        return

    obs_bytes = OBS_DIM * 4
    expected_act_bytes = obs_bytes + NUM_ACTIONS

    while True:
        hdr = _read_exact(in_bin, 5)
        if hdr is None:
            break
        op = hdr[:1]
        (plen,) = struct.unpack("<I", hdr[1:5])
        payload = _read_exact(in_bin, plen) if plen > 0 else b""
        if payload is None:
            break

        if op == b"Q":
            break

        if op == b"R":
            try:
                cfg = json.loads(payload.decode("utf-8"))
                bot.reset(
                    cfg["fighter_id"],
                    cfg["opp_fighter_id"],
                    int(cfg["side"]),
                    int(cfg["seed"]),
                )
                _send_frame(out_bin, b"K")
            except Exception as exc:
                _send_frame(out_bin, b"E", f"reset error: {exc}".encode("utf-8"))
            continue

        if op == b"A":
            if len(payload) != expected_act_bytes:
                _send_frame(out_bin, b"E", b"malformed act payload")
                continue
            obs = np.frombuffer(payload[:obs_bytes], dtype=np.float32).copy()
            obs.setflags(write=False)
            mask = np.frombuffer(payload[obs_bytes:], dtype=np.uint8).astype(bool)
            mask.setflags(write=False)

            t0 = time.perf_counter()
            try:
                raw_act = bot.act(obs, mask) if accepts_mask else bot.act(obs)
            except Exception as exc:
                _send_frame(out_bin, b"E", f"act error: {exc}".encode("utf-8"))
                continue
            dt_ms = (time.perf_counter() - t0) * 1000.0

            ok, action_val, err_msg = _validate_strict_action(raw_act)
            if not ok:
                _send_frame(out_bin, b"I", err_msg.encode("utf-8"))
            else:
                _send_frame(out_bin, b"O", struct.pack("<id", action_val, dt_ms))
            continue

        _send_frame(out_bin, b"E", f"unknown op {op!r}".encode("utf-8"))


if __name__ == "__main__":
    main()
