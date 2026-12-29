"""Ordered public opponents. Existing seasons keep the ladder they froze."""
from __future__ import annotations

from typing import NamedTuple

from .scoring import STRONG

MEDIUM = "medium_rl_benchmark"


class Benchmark(NamedTuple):
    name: str
    spec: str
    tier: str

    @property
    def learned(self) -> bool:
        return self.spec.startswith("submissions/")


CURRENT = (
    Benchmark("COM_Hell", "builtin:HELL", "初级基准"),
    Benchmark(MEDIUM, "submissions/" + MEDIUM, "中级基准"),
    Benchmark(STRONG, "submissions/" + STRONG, "强基准"),
)
LEGACY = (
    Benchmark("COM_VeryHard", "builtin:VERY_HARD", "低级基准"),
    Benchmark("COM_Hell", "builtin:HELL", "中级基准"),
    Benchmark(STRONG, "submissions/" + STRONG, "高级基准"),
)


def lineup(event: dict) -> tuple[Benchmark, ...]:
    return CURRENT if "medium_benchmark" in event else LEGACY


def frozen_models(event: dict) -> dict[str, dict]:
    models = {STRONG: event["strong_benchmark"]}
    if "medium_benchmark" in event:
        models[MEDIUM] = event["medium_benchmark"]
    return models


def verify_names(folder, expected: str) -> None:
    """Receipt names are original training IDs. The public manifest sets the league role."""
    import json
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if (not isinstance(manifest, dict) or manifest.get("name") != expected
            or manifest.get("model_path") != "policy.onnx" or manifest.get("type") != "onnx"):
        raise ValueError(f"基准清单与所属档位不符 · {expected}")
