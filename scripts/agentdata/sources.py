"""Dataset loading, dedup, splitting, and reporting."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Sequence

from agentdata.converters import convert_a, convert_b, convert_c, convert_d
from agentdata.normalize import row_sha


def _rows(ds: Any) -> list[dict[str, Any]]:
    """Materialize a HF dataset as plain dicts."""
    return [dict(r) for r in ds]


def load_a() -> list[dict[str, Any]]:
    from datasets import load_dataset as hf_load

    rows = _rows(
        hf_load("greghavens/fable-5-coding-and-debugging-traces", split="train")
    )
    print(f"[A] loaded {len(rows)} rows from fable-5")
    return convert_a(rows)


# B search results are ~2-4k tokens each; trajectories with more calls than
# this cannot fit the token cap, so they are excluded at load time.
_B_MAX_TOOL_CALLS = 8


def load_b() -> list[dict[str, Any]]:
    from datasets import load_dataset as hf_load

    ds = hf_load("PolarSeeker/OpenSeeker-v1-Data", split="train")
    correct = [
        r
        for r in _rows(ds)
        if r["trajectory correctness"] == "Correct"
        and 0 < r["number of tool calls"] <= _B_MAX_TOOL_CALLS
    ]
    print(
        f"[B] loaded {len(correct)} Correct rows (<= {_B_MAX_TOOL_CALLS} tool calls)"
        " from OpenSeeker"
    )
    return convert_b(correct)


def load_c() -> list[dict[str, Any]]:
    from datasets import load_dataset as hf_load

    ds = hf_load(
        "saidutta69/fable-5-premium",
        data_files={"train": "openai_chat/train.parquet"},
        split="train",
    )
    rows = []
    for r in _rows(ds):
        try:
            q = json.loads(r["quality_scores"]).get("overall", 0)
        except (json.JSONDecodeError, AttributeError):
            q = 0
        if q >= 0.85:
            rows.append(r)
    print(f"[C] loaded {len(rows)} rows with quality>=0.85 from fable-5-premium")
    return convert_c(rows)


def load_d() -> list[dict[str, Any]]:
    from datasets import load_dataset as hf_load

    rows = _rows(hf_load("KNipun/ai-humanizer", split="train"))
    print(f"[D] loaded {len(rows)} rows from ai-humanizer")
    return convert_d(rows)


def dedup(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop exact duplicate trajectories (full-messages SHA-256).

    Returns ``(kept, dropped)``. Task-level (fuzzy) dedup is deliberately
    not done: C's trajectories share long boilerplate preambles as their
    first user message, so any first-message key collapses thousands of
    distinct trajectories (measured: 3895/4638 false positives).
    """
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for r in rows:
        digest = row_sha(r["messages"])
        if digest in seen:
            dropped.append(r)
            continue
        seen.add(digest)
        kept.append(r)
    return kept, dropped


def split_by_trajectory(
    rows: Sequence[dict[str, Any]], rng: random.Random, split: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Trajectory-disjoint split over distinct trajectory ids."""
    by_traj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_traj[r["trajectory_id"]].append(r)
    traj_ids = list(by_traj)
    rng.shuffle(traj_ids)
    boundary = int(math.floor(len(traj_ids) * split))
    train_ids = set(traj_ids[:boundary])
    train = [r for r in rows if r["trajectory_id"] in train_ids]
    eval_rows = [r for r in rows if r["trajectory_id"] not in train_ids]
    return train, eval_rows


@dataclass
class SourceStats:
    """Per-source counters through the pipeline stages."""

    name: str
    loaded: int = 0
    validated: int = 0
    lang_filtered: int = 0
    dedup_dropped: int = 0
    length_dropped: int = 0
    kept: int = 0
    token_counts: list[int] = field(default_factory=list)
    tool_calls: int = 0


def _histogram(values: Sequence[int], buckets: Sequence[int]) -> str:
    counts = [0] * (len(buckets) + 1)
    for v in values:
        for i, b in enumerate(buckets):
            if v <= b:
                counts[i] += 1
                break
        else:
            counts[-1] += 1
    parts = [f"≤{b}:{c}" for b, c in zip(buckets, counts[:-1], strict=True)]
    parts.append(f">{buckets[-1]}:{counts[-1]}")
    return " ".join(parts)


def report(stats: Sequence[SourceStats]) -> None:
    header = (
        f"{'src':<4} {'loaded':>7} {'valid':>6} {'lang':>5} {'dedup':>6}"
        f" {'len>max':>8} {'kept':>6} {'avg_tok':>8} {'avg_tc':>7}"
    )
    print("\n" + "-" * len(header))
    print("Per-source stats")
    print("-" * len(header))
    print(header)
    for s in stats:
        avg_tok = sum(s.token_counts) / len(s.token_counts) if s.token_counts else 0
        avg_tc = s.tool_calls / s.kept if s.kept else 0
        print(
            f"{s.name:<4} {s.loaded:>7} {s.validated:>6} {s.lang_filtered:>5}"
            f" {s.dedup_dropped:>6} {s.length_dropped:>8} {s.kept:>6}"
            f" {avg_tok:>8.1f} {avg_tc:>7.2f}"
        )
    hist = [t for s in stats for t in s.token_counts]
    if hist:
        print(
            "\nToken histogram (kept rows): "
            + _histogram(hist, [1024, 2048, 4096, 6144, 8192])
        )
