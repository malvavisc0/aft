#!/usr/bin/env python
"""Prepare an agentic tool-use SFT dataset from four public sources.

Converts raw datasets into a canonical chat schema and publishes train/eval
splits. Each output row has two JSON-string columns:

    messages  list of {"role": "system"|"user"|"assistant"|"tool", ...}
              where assistant messages may carry "reasoning_content" and
              "tool_calls" (arguments always as dicts), and tool messages
              carry "tool_call_id"
    tools     list of OpenAI function-schema dicts, [] when none

Tool definitions live in the ``tools`` column, never inside system content,
because chat templates only render tool blocks and their call-format
instructions when definitions arrive via the ``tools=`` kwarg.

Sources (see the per-source converters for format details):
    A  greghavens/fable-5-coding-and-debugging-traces   cumulative coding-agent
                                                       traces (default cap 300)
    B  PolarSeeker/OpenSeeker-v1-Data                   search-agent traces with
                                                       inline markup (cap 100)
    C  saidutta69/fable-5-premium (openai_chat)         cleaned agent traces
                                                       (cap 200)
    D  KNipun/ai-humanizer                              flat prompt/completion
                                                       rewrites (cap 100)

Pipeline:
    1. Convert each source to canonical rows.
    2. Drop rows containing CJK text — ideographs (Chinese/Mandarin, kanji),
       Japanese kana, Korean hangul (OpenSeeker has a large Mandarin subset;
       the filter runs on every source as a safety net).
    3. Validate every row (hard-fail on schema violations).
    4. Dedup, cross-source and intra-source (two SHA-256 keys, see dedup()).
    5. Seeded per-source cap draw.
    6. Drop rows over the token cap, measured by rendering with the chat
       template and tokenizing.
    7. Trajectory-disjoint train/eval split; push two private HF repos, or
       write local JSONL with --no-push.

Usage:
    HF_TOKEN=hf_... uv run python scripts/prepare_agent_dataset.py
    uv run python scripts/prepare_agent_dataset.py --no-push --output-dir data/smoke
    uv run python scripts/prepare_agent_dataset.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Callable, Sequence

from agentdata.normalize import count_tokens, render_row, row_has_cjk, validate_row
from agentdata.selftest import run_self_test
from agentdata.sources import (
    SourceStats,
    dedup,
    load_a,
    load_b,
    load_c,
    load_d,
    report,
    split_by_trajectory,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEMPLATE_PATH = os.path.join(ROOT, "experiments", "qwen3.5", "chat_template.jinja")

TOKENIZER_ID = "unsloth/Qwen3.5-9B"
MAX_TOKENS = 8192
SPLIT = 0.95
SEED = 20260813
TRAIN_REPO = "qwen3.5-9b-agent-smoke-train"
EVAL_REPO = "qwen3.5-9b-agent-smoke-eval"

SOURCE_CAPS = {"A": 300, "B": 100, "C": 200, "D": 100}


def _to_dataset(rows: Sequence[dict[str, Any]]) -> Any:
    """Build a HF dataset with ``messages``/``tools`` as JSON strings."""
    from datasets import Dataset

    return Dataset.from_dict(
        {
            "messages": [json.dumps(r["messages"], ensure_ascii=False) for r in rows],
            "tools": [json.dumps(r["tools"], ensure_ascii=False) for r in rows],
        }
    )


def _write_local(rows: Sequence[dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(
                json.dumps(
                    {
                        "messages": json.dumps(r["messages"], ensure_ascii=False),
                        "tools": json.dumps(r["tools"], ensure_ascii=False),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare an agentic tool-use SFT dataset from four public sources."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run the validator/converter self-test and exit.",
    )
    parser.add_argument(
        "--no-push",
        action="store_true",
        help="Do not push to HF hub; write local JSONL instead.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/smoke",
        help="Local output dir with --no-push (default: %(default)s).",
    )
    parser.add_argument(
        "--namespace",
        default=os.environ.get("HF_NAMESPACE"),
        help="HF namespace for the repos (default: HF_NAMESPACE env var).",
    )
    parser.add_argument(
        "--template",
        default=TEMPLATE_PATH,
        help="Chat template file for token counting (default: %(default)s).",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, help="Sampling seed (default: %(default)s)."
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=MAX_TOKENS,
        help="Per-row token cap (default: %(default)s).",
    )
    return parser.parse_args(argv)


def _process_source(
    label: str,
    loader: Callable[[], list[dict[str, Any]]],
    cap: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], SourceStats]:
    """Load → language filter → validate (hard-fail) → seeded cap."""
    stats = SourceStats(name=label)
    rows = loader()
    stats.loaded = len(rows)
    rows = [r for r in rows if not row_has_cjk(r["messages"])]
    stats.lang_filtered = stats.loaded - len(rows)
    for r in rows:
        validate_row(r["messages"])
    stats.validated = len(rows)
    rng.shuffle(rows)
    kept = rows[:cap]
    for r in kept:
        r["source"] = label
    return kept, stats


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    from transformers import AutoTokenizer

    if not os.path.exists(args.template):
        print(f"template not found: {args.template}", file=sys.stderr)
        return 1
    with open(args.template) as f:
        template = f.read()
    print(f"Loading tokenizer {TOKENIZER_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, use_fast=True)

    loaders = {"A": load_a, "B": load_b, "C": load_c, "D": load_d}
    rng = random.Random(args.seed)

    all_rows: list[dict[str, Any]] = []
    stats: dict[str, SourceStats] = {}
    for label in sorted(loaders):
        cap = SOURCE_CAPS[label]
        print(f"\n=== {label} (cap {cap}) ===")
        rows, st = _process_source(label, loaders[label], cap, rng)
        print(
            f"  loaded {st.loaded}, lang-dropped {st.lang_filtered},"
            f" validated {st.validated}, capped to {len(rows)}"
        )
        all_rows.extend(rows)
        stats[label] = st

    print("\nCross-source dedup ...")
    kept, dropped = dedup(all_rows)
    for r in dropped:
        stats[r["source"]].dedup_dropped += 1
    print(f"  dropped {len(dropped)} duplicate rows")

    print(f"\nLength bound (max {args.max_tokens} tokens) ...")
    final: list[dict[str, Any]] = []
    for r in kept:
        n = count_tokens(tokenizer, template, r["messages"], r["tools"])
        st = stats[r["source"]]
        if n > args.max_tokens:
            st.length_dropped += 1
            continue
        st.token_counts.append(n)
        st.tool_calls += sum(
            len(m.get("tool_calls", []))
            for m in r["messages"]
            if m.get("role") == "assistant"
        )
        final.append(r)
    for st in stats.values():
        st.kept = len(st.token_counts)
    print(f"  kept {len(final)} rows")
    report(list(stats.values()))

    train_rows, eval_rows = split_by_trajectory(final, rng, SPLIT)
    print(f"\nSplit: {len(train_rows)} train / {len(eval_rows)} eval")

    print("\nRendered example (first kept row):")
    if final:
        print(
            render_row(tokenizer, template, final[0]["messages"], final[0]["tools"])[
                :1500
            ]
        )

    if args.no_push:
        os.makedirs(args.output_dir, exist_ok=True)
        train_path = os.path.join(args.output_dir, "train.jsonl")
        eval_path = os.path.join(args.output_dir, "eval.jsonl")
        _write_local(train_rows, train_path)
        _write_local(eval_rows, eval_path)
        print(
            f"\nWrote {train_path} ({len(train_rows)})"
            f" and {eval_path} ({len(eval_rows)})"
        )
        return 0

    if not args.namespace:
        print(
            "A HF namespace is required to push (--namespace or HF_NAMESPACE env var).",
            file=sys.stderr,
        )
        return 1
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is required to push (write access).", file=sys.stderr)
        return 1
    for repo, rows in ((TRAIN_REPO, train_rows), (EVAL_REPO, eval_rows)):
        repo_id = f"{args.namespace}/{repo}"
        print(f"Pushing {len(rows)} rows → {repo_id} (private) ...")
        _to_dataset(rows).push_to_hub(repo_id, private=True, token=token)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
