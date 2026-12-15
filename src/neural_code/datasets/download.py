"""Download raw McEval-Hard and SWE-bench Verified datasets from Hugging Face."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

from neural_code.paths import ROOT

load_dotenv(ROOT / ".env")
console = Console()


#write one json record per line for easier reuse
def save_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    console.print(f"[INFO] Saved {len(records):,} records to {path}")


#restore the language when the source rows leave it out
def download_mceval(out_path: Path) -> None:
    console.print("[INFO] Downloading McEval-Hard...")
    try:
        from datasets import concatenate_datasets, load_dataset
    except ImportError:
        console.print("[ERROR] datasets package is not installed.")
        return

    languages = ["java", "haskell", "lua", "python", "julia", "moonbit", "gleam", "r", "racket"]

    token = os.getenv("HF_TOKEN")
    all_splits = []
    lang_counts: dict[str, int] = {}
    for lang in languages:
        ds = load_dataset("Devy1/mceval-hard", split=lang, token=token)
        lang_counts[lang] = len(ds)
        all_splits.append(ds)
        console.print(f"  - {lang:10s}: {len(ds):4d} tasks")

    combined = concatenate_datasets(all_splits)
    console.print(f"[INFO] Total McEval-Hard tasks: {len(combined)}")

    records = []
    for i, row in enumerate(combined):
        rec = dict(row)

        if "language" not in rec and "lang" not in rec:
            cumulative = 0
            for lang, count in lang_counts.items():
                if i < cumulative + count:
                    rec["language"] = lang
                    break
                cumulative += count
        records.append(rec)

    save_jsonl(records, out_path)


#use the verified split rather than the full benchmark
def download_swebench(out_path: Path) -> None:
    console.print("[INFO] Downloading SWE-bench Verified...")
    try:
        from datasets import load_dataset
    except ImportError:
        console.print("[ERROR] datasets package is not installed.")
        return

    ds = load_dataset(
        "princeton-nlp/SWE-bench_Verified",
        split="test",
        token=os.getenv("HF_TOKEN"),
    )
    console.print(f"[INFO] Total SWE-bench Verified instances: {len(ds)}")

    keep_fields = {
        "instance_id",
        "repo",
        "problem_statement",
        "base_commit",
        "patch",
        "test_patch",
        "FAIL_TO_PASS",
        "PASS_TO_PASS",
    }
    records = []
    for row in ds:
        records.append({k: v for k, v in row.items() if k in keep_fields})

    save_jsonl(records, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download benchmark datasets.")
    parser.add_argument("--mceval", action="store_true", help="Download McEval-Hard only.")
    parser.add_argument("--swebench", action="store_true", help="Download SWE-bench only.")
    args = parser.parse_args()

    do_all = not args.mceval and not args.swebench

    if args.mceval or do_all:
        download_mceval(ROOT / "data/raw/mceval_hard_pool.jsonl")

    if args.swebench or do_all:
        download_swebench(ROOT / "data/raw/swebench_verified_pool.jsonl")


if __name__ == "__main__":
    main()
