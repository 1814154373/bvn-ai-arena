"""Replay each path-redacted round using the installed engine. No bot is loaded."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

from bvn_arena.replay import verify_replay


def verify(directory):
    archive = directory / "actions.zip"
    audit = json.loads((directory / "evidence.json").read_text(encoding="utf-8"))
    if hashlib.sha256(archive.read_bytes()).hexdigest() != audit["actions_zip_sha256"]:
        raise ValueError("Action archive digest mismatch")
    with tempfile.TemporaryDirectory() as tmp, ZipFile(archive) as z:
        path = Path(tmp) / "round.json"
        groups = {k for k, v in audit.items() if isinstance(v, dict) and "verified_rounds" in v}
        if (not groups or len(z.namelist()) != len(set(z.namelist()))
                or {n.split("/")[0] for n in z.namelist()} != groups):
            raise ValueError("Unexpected cup list or duplicate entry")
        for group in sorted(groups):
            expected = audit[group]
            reasons = Counter()
            digest = hashlib.sha256()
            frames = timeouts = illegal = 0
            peak = 0.0
            for name in z.namelist():
                if not name.startswith(group + "/"):
                    continue
                # Never extract a path supplied by the archive.
                path.write_bytes(z.read(name))
                result = verify_replay(path)
                replay = json.loads(path.read_text(encoding="utf-8"))
                if (replay["kernel_sha256"] != expected["kernel"]
                        or replay["ruleset_fingerprint"] != expected["rules"]
                        or replay["obs_delay_frames"] != 15 or replay["mirror_p2"] is not True):
                    raise ValueError(name)
                frames += result["frames"]
                reasons[result["finish_reason"]] += 1
                digest.update(json.dumps(replay["actions"], separators=(",", ":")).encode() + b"\n")
                for side in ("p1", "p2"):
                    model = replay[side]["artifact_sha256"]["policy.onnx"]
                    arch = replay[side]["bot_name"].split("#")[0].removeprefix("r2_")
                    if model != audit[arch]["model_sha256"]:
                        raise ValueError(f"Model identity differs in {name}")
                    info = replay["adjudication"][side]
                    timeouts += info["timeouts"]
                    illegal += info["illegal_actions"]
                    peak = max(peak, info["max_ms"])
            actual = dict(verified_rounds=sum(reasons.values()), frames=frames, reasons=dict(reasons),
                          timeouts=timeouts, illegal=illegal, max_ms=peak, actions_sha256=digest.hexdigest())
            if any(expected[k] != v for k, v in actual.items()):
                raise ValueError(f"Round summary differs for {group}")
            print(group, actual, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("audit/round2/final"))
    verify(parser.parse_args().directory)
