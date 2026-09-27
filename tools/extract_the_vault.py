#!/usr/bin/env python3
"""Extract The Vault parquet records into auditable, sampler-friendly text.

The downloaded parquet files remain the authoritative copy.  This utility makes
an additional UTF-8 text view containing the language, repository, path,
license, docstring, and code for each record.  It streams row groups in small
batches, so it does not load a multi-gigabyte shard into memory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--min-code-bytes", type=int, default=1)
    parser.add_argument("--max-code-bytes", type=int, default=0,
                        help="Optional per-record cap; zero keeps complete code.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace generated text views but never touch parquet files.")
    return parser.parse_args()


def text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(text(item) for item in value if text(item))
    return str(value).replace("\x00", "")


def record_text(record: dict[str, Any], max_code_bytes: int) -> tuple[str, int]:
    language = text(record.get("language")) or "unknown"
    repo = text(record.get("repo")) or "unknown"
    source_path = text(record.get("path")) or "unknown"
    licenses = text(record.get("license")) or "unknown"
    identifier = text(record.get("identifier"))
    docstring = text(record.get("docstring")) or text(record.get("short_docstring"))
    code = text(record.get("code")) or text(record.get("original_string"))
    if max_code_bytes > 0:
        encoded = code.encode("utf-8", errors="replace")
        if len(encoded) > max_code_bytes:
            code = encoded[:max_code_bytes].decode("utf-8", errors="ignore")
    if not code:
        return "", 0
    header = (
        "\n=== AGENTARI CODE EXAMPLE ===\n"
        f"language: {language}\n"
        f"repository: {repo}\n"
        f"source_path: {source_path}\n"
        f"license: {licenses}\n"
        f"identifier: {identifier}\n"
        "--- documentation ---\n"
    )
    body = f"{docstring}\n--- code ---\n{code}\n"
    output = header + body
    return output, len(code.encode("utf-8", errors="replace"))


def iter_records(path: Path, batch_size: int) -> Iterable[dict[str, Any]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as error:  # pragma: no cover - exercised by the CLI
        raise SystemExit(
            "pyarrow is required for extraction; install it with "
            "python3 -m pip install --user pyarrow"
        ) from error

    parquet_file = parquet.ParquetFile(path)
    columns = [
        "repo", "path", "license", "language", "identifier", "code",
        "original_string", "docstring", "short_docstring",
    ]
    available = set(parquet_file.schema_arrow.names)
    selected = [column for column in columns if column in available]
    for batch in parquet_file.iter_batches(columns=selected, batch_size=batch_size,
                                           use_threads=True):
        for record in batch.to_pylist():
            yield record


def main() -> int:
    options = arguments()
    if options.batch_size < 1 or options.min_code_bytes < 0 or options.max_code_bytes < 0:
        raise SystemExit("batch and byte limits must be non-negative; batch-size must be positive")
    input_root = options.input_root.resolve()
    output_root = options.output_root.resolve()
    if not input_root.is_dir():
        raise SystemExit(f"input root is not a directory: {input_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "extraction-manifest.jsonl"
    parquet_paths = sorted(input_root.rglob("*.parquet"))
    if not parquet_paths:
        raise SystemExit(f"no parquet files found below {input_root}")

    total_records = 0
    total_bytes = 0
    with manifest_path.open("w", encoding="utf-8") as manifest:
        for parquet_path in parquet_paths:
            relative = parquet_path.relative_to(input_root).with_suffix(".txt")
            output_path = output_root / relative
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if output_path.exists() and not options.overwrite:
                print(f"skip existing {output_path}", file=sys.stderr)
                continue
            records = 0
            code_bytes = 0
            with output_path.open("w", encoding="utf-8", errors="replace") as output:
                for record in iter_records(parquet_path, options.batch_size):
                    rendered, size = record_text(record, options.max_code_bytes)
                    if size < options.min_code_bytes:
                        continue
                    output.write(rendered)
                    records += 1
                    code_bytes += size
            entry = {
                "source": str(parquet_path),
                "output": str(output_path),
                "records": records,
                "code_bytes": code_bytes,
            }
            manifest.write(json.dumps(entry, ensure_ascii=False) + "\n")
            manifest.flush()
            total_records += records
            total_bytes += code_bytes
            print(f"{parquet_path.name}: records={records} code_bytes={code_bytes}")

    print(f"extracted records={total_records} code_bytes={total_bytes} manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
