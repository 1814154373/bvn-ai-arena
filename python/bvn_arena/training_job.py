"""Run a training command and preserve its outer wall time, exit status and output."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import _bvn_core
from .budget import compute_ruleset_fingerprint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("supply -- followed by the training command")
    args.log_dir.mkdir(parents=True, exist_ok=False)
    record_path = args.log_dir / "job.json"
    started = time.monotonic()
    record = {
        "command": command, "cwd": str(Path.cwd()), "python": sys.version,
        "platform": platform.platform(), "kernel_sha256": _bvn_core.KERNEL_SHA256,
        "ruleset_fingerprint": compute_ruleset_fingerprint(),
        "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
    }

    def save():
        tmp = record_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(record_path)

    save()
    log = args.log_dir / "console.log"
    interrupted = False
    try:
        with log.open("xb") as stream:
            proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            while True:
                try:
                    rc = proc.wait()
                    break
                except KeyboardInterrupt:
                    if not interrupted:
                        interrupted = True
                        # Give --until-interrupt trainers a grace window to finish saving & exporting.
                        try:
                            rc = proc.wait(timeout=60.0)
                            break
                        except (subprocess.TimeoutExpired, KeyboardInterrupt):
                            proc.kill()
                            rc = proc.wait()
                            break
                    else:
                        proc.kill()
                        rc = proc.wait()
                        break
        record.update(
            status="interrupted" if interrupted else ("finished" if rc == 0 else "failed"),
            exit_code=rc,
        )
        return rc
    except BaseException as exc:
        record.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=str(exc))
        raise
    finally:
        record.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                      wall_seconds=time.monotonic() - started)
        if log.is_file():
            with log.open("rb") as f:
                record["console_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        save()


if __name__ == "__main__":
    raise SystemExit(main())
