"""Validate the frozen numeric archive and report observed values, without running any game."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "audit/native3886-20261227"


def check(entry, data):
    if len(data) != entry.get("size", entry.get("bytes")) or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(f"Size or digest mismatch for {entry['path']}")


def changes(samples, side, key):
    return " ".join(f"{s['f']}={s[side][key]}" for i, s in enumerate(samples)
                    if i == 0 or s[side][key] != samples[i-1][side][key])


def summarize(name, case):
    samples = case["samples"]
    row = dict(case=name, gap=case["prep"].get("gap"), first=samples[0]["f"], last=samples[-1]["f"])
    for side in ("p1", "p2"):
        for key in ("st", "mcL", "allowHit", "hp", "qi", "sp"):
            row[f"{side}_{key}"] = changes(samples, side, key)
        for key in ("x", "y"):
            row[f"{side}_{key}"] = " ".join(f"{s['f']}={s[side][key]}" for s in samples)
    row["loss_events"] = " ".join(f"{e['f']}={e['who']}" for e in case["events"] if e["evType"] == "LOSE_HP")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Original unmodified checkpoint directory")
    args = parser.parse_args()
    manifest = json.loads((AUDIT / "manifest.json").read_text(encoding="utf-8"))
    if args.checkpoint:
        for item in manifest["source_files"]:
            check(item, (args.checkpoint / item["path"]).read_bytes())
    archive = manifest["archive"]
    path = ROOT / archive["path"]
    check(archive, path.read_bytes())
    rows = []
    with ZipFile(path) as z:
        names = [m["path"] for m in archive["members"]]
        if len(names) != len(set(names)) or sorted(names) != sorted(z.namelist()):
            raise ValueError("Unexpected, missing or duplicate archive entry")
        for item in archive["members"]:
            name = item["path"]
            data = z.read(name)
            check(item, data)
            if name.endswith(".json.gz"):
                rows.append(summarize(name[6:-8], json.loads(gzip.decompress(data))))
    if len(rows) != archive["per_case_count"]:
        raise ValueError("Observation count mismatch")
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Verified {len(names)} members, parsed {len(rows)} observations, SHA256 {archive['sha256']}")


if __name__ == "__main__":
    main()
