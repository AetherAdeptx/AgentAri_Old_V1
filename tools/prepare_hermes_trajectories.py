#!/usr/bin/env python3
"""Prepare Hermes tool-use trajectories for later AgentAri training.

This is a lossless-derived adapter. It never edits the Hermes source JSONL.
Each accepted trajectory is written to a canonical JSONL file with the
original conversation retained, and to a ChatML-compatible text stream for
the current byte-level trainer. Incomplete, malformed, or non-tool sessions
can be excluded without deleting them from the source.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "tool": "tool",
}
REASONING_TAGS = re.compile(
    r"<(?:think|REASONING_SCRATCHPAD)>.*?</(?:think|REASONING_SCRATCHPAD)>",
    re.DOTALL,
)
TOOL_CALL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
TOOL_RESPONSE_BLOCK = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)


def text_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def convert_reasoning_tags(value: str) -> str:
    return value.replace("<REASONING_SCRATCHPAD>", "<think>").replace(
        "</REASONING_SCRATCHPAD>", "</think>"
    )


def parse_tool_calls(content: str) -> tuple[list[dict[str, Any]], int]:
    parsed: list[dict[str, Any]] = []
    invalid = 0
    for block in TOOL_CALL_BLOCK.findall(content):
        try:
            value = json.loads(block)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if not isinstance(value, dict) or not isinstance(value.get("name"), str):
            invalid += 1
            continue
        arguments = value.get("arguments", {})
        if not isinstance(arguments, dict):
            invalid += 1
            continue
        parsed.append({"name": value["name"], "arguments": arguments})
    return parsed, invalid


def normalize_messages(conversations: Any) -> tuple[list[dict[str, str]], dict[str, Any]]:
    if not isinstance(conversations, list):
        raise ValueError("conversations is not a list")
    messages: list[dict[str, str]] = []
    tool_calls: list[dict[str, Any]] = []
    invalid_tool_calls = 0
    tool_responses = 0
    has_reasoning = False
    for turn in conversations:
        if not isinstance(turn, dict):
            raise ValueError("conversation turn is not an object")
        raw_role = str(turn.get("from", turn.get("role", ""))).lower()
        role = ROLE_MAP.get(raw_role)
        if role is None:
            raise ValueError(f"unsupported conversation role: {raw_role!r}")
        content = text_value(turn.get("value", turn.get("content", "")))
        if not content:
            continue
        content = convert_reasoning_tags(content)
        if role == "assistant":
            found, invalid = parse_tool_calls(content)
            tool_calls.extend(found)
            invalid_tool_calls += invalid
            has_reasoning = has_reasoning or bool(REASONING_TAGS.search(content))
        if role == "tool":
            tool_responses += len(TOOL_RESPONSE_BLOCK.findall(content)) or 1
        messages.append({"role": role, "content": content})
    if not messages:
        raise ValueError("trajectory contains no non-empty messages")
    return messages, {
        "tool_call_count": len(tool_calls),
        "tool_response_count": tool_responses,
        "invalid_tool_call_count": invalid_tool_calls,
        "has_reasoning": has_reasoning,
        "tool_calls": tool_calls,
    }


def serialize_chatml(messages: Iterable[dict[str, str]]) -> str:
    blocks = []
    for message in messages:
        blocks.append(
            f"<|im_start|>{message['role']}\n"
            f"{message['content']}"
            "<|im_end|>"
        )
    return "\n".join(blocks)


def read_json_records(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    """Read either Hermes JSONL files or the repository's JSON-array files.

    The official Hermes Function-Calling V1 release uses JSON arrays, while
    Hermes Agent trajectories are commonly stored as JSONL.  Supporting both
    here keeps the adapter lossless and avoids a separate conversion step.
    """
    if path.suffix.lower() == ".json":
        try:
            with path.open("r", encoding="utf-8", errors="replace") as source:
                value = json.load(source)
        except (OSError, json.JSONDecodeError) as error:
            print(f"warning: unable to read {path}: {error}", file=sys.stderr)
            return
        if isinstance(value, list):
            records = value
        elif isinstance(value, dict):
            # Be tolerant of common dataset-container wrappers without
            # guessing at arbitrary nested objects.
            records = value.get("records", value.get("data", []))
        else:
            records = []
        if not isinstance(records, list):
            print(f"warning: {path} does not contain a record list", file=sys.stderr)
            return
        for record_number, record in enumerate(records, start=1):
            if isinstance(record, dict):
                yield record_number, record
        return

    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield line_number, value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path,
                        help="Hermes trajectory JSONL files or directories")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--include-incomplete", action="store_true",
                        help="Keep trajectories marked completed=false")
    parser.add_argument("--require-tool-use", action="store_true",
                        help="Keep only trajectories containing a valid tool call")
    parser.add_argument("--require-tool-response", action="store_true",
                        help="Keep only trajectories containing a tool response")
    parser.add_argument("--require-reasoning", action="store_true",
                        help="Keep only trajectories containing a think block")
    parser.add_argument("--limit", type=int, default=0,
                        help="Maximum accepted trajectories; zero means all")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be non-negative")

    files: list[Path] = []
    for input_path in args.inputs:
        if input_path.is_file():
            files.append(input_path)
        elif input_path.is_dir():
            files.extend(sorted(
                path for pattern in ("*.jsonl", "*.json")
                for path in input_path.rglob(pattern)
            ))
        else:
            print(f"warning: input does not exist: {input_path}", file=sys.stderr)
    if not files:
        parser.error("no JSONL input files found")

    args.output_root.mkdir(parents=True, exist_ok=True)
    canonical_path = args.output_root / "agentic-trajectories.jsonl"
    text_path = args.output_root / "agentic-train.txt"
    manifest_path = args.output_root / "manifest.jsonl"
    counts: Counter[str] = Counter()
    accepted = 0
    with (
        canonical_path.open("w", encoding="utf-8") as canonical,
        text_path.open("w", encoding="utf-8") as text_output,
        manifest_path.open("w", encoding="utf-8") as manifest,
    ):
        for source_path in files:
            for source_line, record in read_json_records(source_path):
                if args.limit and accepted >= args.limit:
                    break
                if not args.include_incomplete and record.get("completed") is False:
                    counts["incomplete"] += 1
                    continue
                conversations = record.get("conversations", record.get("messages"))
                try:
                    messages, metrics = normalize_messages(conversations)
                except ValueError as error:
                    counts["invalid"] += 1
                    print(f"skip {source_path}:{source_line}: {error}", file=sys.stderr)
                    continue
                if args.require_tool_use and metrics["tool_call_count"] == 0:
                    counts["no_tool_call"] += 1
                    continue
                if args.require_tool_response and metrics["tool_response_count"] == 0:
                    counts["no_tool_response"] += 1
                    continue
                if args.require_reasoning and not metrics["has_reasoning"]:
                    counts["no_reasoning"] += 1
                    continue
                serialized = serialize_chatml(messages)
                output_record = {
                    "source": str(source_path),
                    "source_line": source_line,
                    "completed": bool(record.get("completed", True)),
                    "model": str(record.get("model", "")),
                    "timestamp": str(record.get("timestamp", "")),
                    "conversations": conversations,
                    "messages": messages,
                    **metrics,
                }
                canonical.write(json.dumps(output_record, ensure_ascii=False,
                                            separators=(",", ":")) + "\n")
                text_output.write(serialized + "\n<|trajectory_end|>\n\n")
                manifest.write(json.dumps({
                    "source": str(source_path),
                    "source_line": source_line,
                    "tool_call_count": metrics["tool_call_count"],
                    "tool_response_count": metrics["tool_response_count"],
                    "has_reasoning": metrics["has_reasoning"],
                    "invalid_tool_call_count": metrics["invalid_tool_call_count"],
                    "serialized_bytes": len(serialized.encode("utf-8")),
                }, ensure_ascii=False, separators=(",", ":")) + "\n")
                accepted += 1
                counts["accepted"] += 1
            if args.limit and accepted >= args.limit:
                break

    summary = {
        "inputs": [str(path) for path in files],
        "accepted": accepted,
        "counts": dict(counts),
        "require_tool_use": args.require_tool_use,
        "require_tool_response": args.require_tool_response,
        "require_reasoning": args.require_reasoning,
        "canonical_output": str(canonical_path),
        "training_text_output": str(text_path),
        "manifest_output": str(manifest_path),
    }
    (args.output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
