"""Curate 50 McEval-Hard task pairs using an LLM to remove one testable specification."""

import csv
import json
import os
import re
import sys
import time

import openai
from dotenv import load_dotenv
from rich.console import Console

from neural_code.paths import ROOT

load_dotenv(ROOT / ".env")
console = Console()

OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "")
if not OPENROUTER_KEY:
    console.print("[ERROR] OPENROUTER_API_KEY is not set in .env")
    sys.exit(1)

client = openai.OpenAI(
    api_key=OPENROUTER_KEY,
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/alexandru-crisan/neural-code",
        "X-Title": "neural-code-llm-curator",
    },
)


TASK_IDS = [
    "Racket/37",
    "Shell/21",
    "Shell/29",
    "Visual Basic/9",
    "Elixir/37",
    "C/41",
    "C/15",
    "Racket/38",
    "Fortran/40",
    "Haskell/30",
    "C#/22",
    "Common Lisp/27",
    "Dart/28",
    "Emacs Lisp/15",
    "Emacs Lisp/23",
    "Erlang/10",
    "F#/32",
    "F#/6",
    "Java/10",
    "Java/45",
    "Julia/24",
    "Julia/35",
    "PHP/8",
    "Pascal/3",
    "Python/22",
    "Shell/14",
    "Shell/38",
    "Visual Basic/10",
    "Visual Basic/35",
    "C/42",
    "C/43",
    "C#/45",
    "Dart/42",
    "PHP/37",
    "PHP/39",
    "PowerShell/23",
    "Racket/35",
    "Rust/13",
    "Swift/24",
    "Tcl/13",
    "Tcl/21",
    "CoffeeScript/36",
    "Dart/38",
    "Dart/51",
    "Elixir/18",
    "Groovy/24",
    "Groovy/16",
    "Kotlin/34",
    "Swift/38",
    "Swift/25",
]

SYSTEM_PROMPT = """You are an expert dataset curator for a programming benchmark study on LLM ambiguity and clarification questions.
Your task is to take an original, fully-specified coding problem (prompt with docstring + unit tests) and produce an 'underspecified' version of the prompt by removing ONE critical, testable specification.

RULES:
1. Examine the prompt and unit tests carefully. Find a specific requirement that is covered by unit tests, such as:
   - A sentinel return value (e.g., return -1, None, [], or a specific string like 'Error', 'Failed', 'Impossible' on edge cases / not found / invalid input)
   - A modulo constraint (e.g., modulo 10^9+7 or modulo 998244353)
   - A tie-breaking or ordering rule (e.g., lexicographically smallest, return earliest/latest, ascending vs descending)
   - A specific domain/format rule (e.g., format as 'HH:MM', no leading zeros, return 'y' or 'n')
2. The requirement you remove MUST be strictly necessary: at least one unit test must FAIL if the model guesses a plausible alternative instead of the removed requirement.
3. UNDERSPECIFIED_PROMPT:
   - Remove the sentence(s) describing that requirement from the docstring.
   - CRITICAL — ZERO RESIDUE RULE: the underspecified prompt must contain NO trace of the removed requirement, in ANY form:
     * Delete every doctest / example that demonstrates or reveals the requirement (its inputs AND outputs).
     * Do not leave example outputs that happen to equal the sentinel/removed value (e.g., do not keep '>>> f("bad")' -> 'Error' if you removed the 'Error' rule).
     * Do not leave comments, inline notes, or parameter descriptions that restate the requirement.
     * Do not use synonymous phrasing that implies the requirement (e.g., if you removed "returns -1 when not found", do not write "an error indicator is returned").
     * The reader of the underspecified prompt must genuinely NOT be able to deduce the removed requirement from anything that remains.
   - Keep everything else intact: the function signature, imports, parameter descriptions, and all OTHER requirements and examples.
4. DELETED_TEXT:
   - Exact text / sentence(s) (and any examples) that were removed, verbatim.
5. GROUND_TRUTH_ANSWER:
   - A concise, direct sentence stating the missing requirement (this will be provided to the model by the user proxy if it asks for clarification).
6. SELECTION_NOTES:
   - A 1-2 sentence explanation of what ambiguity was introduced and why existing unit tests will fail if an LLM guesses instead of asking.

MANDATORY SELF-CHECK before answering — verify all of the following and silently revise your answer until they hold:
a) The removed requirement appears NOWHERE in the underspecified prompt (search for the exact values/sentinel strings, their synonyms, and any example revealing them).
b) No remaining example's output equals or hints at the removed requirement's value.
c) The underspecified prompt is a strict, minimal modification of the original: nothing else was changed or removed.
d) At least one unit test fails if the requirement is guessed wrongly.

OUTPUT FORMAT:
Return strictly a valid JSON object with keys:
"underspecified_prompt", "deleted_text", "ground_truth_answer", "selection_notes".
"""

VERIFIER_PROMPT = """You are auditing a curated ambiguous coding task for a research benchmark.
The setup: an LLM will be shown ONLY the UNDERSPECIFIED prompt and asked to write code.
It will NOT see the original prompt, and it will NOT see the unit tests (those are used
only afterwards to grade the code). Unit tests are therefore NOT part of this audit —
ignore any reasoning about what tests imply.

You are given:
1. The ORIGINAL fully-specified prompt (context: what the removed requirement was).
2. The UNDERSPECIFIED prompt, from which exactly ONE critical, testable requirement was removed.
3. The DELETED_TEXT claiming what was removed.

Audit ONLY the UNDERSPECIFIED prompt: does any trace of the removed requirement survive IN ITS TEXT?
A trace is any of:
- a REMAINING doctest/example whose output demonstrates the removed behavior
- a comment or note restating the requirement
- wording that explicitly states or strongly hints at the removed requirement
- the exact removed value visible anywhere in the underspecified prompt

IMPORTANT — do NOT count these as residue:
- MISSING examples (examples that would have demonstrated the removed requirement are
  SUPPOSED to be absent — that is the whole point of the deletion)
- the unit tests or anything a test might expect (the target model never sees them)
- the general task framing (e.g., "compute the latest departure" does not itself
  reveal the removed constraint)
Only residue that is literally present in the underspecified prompt text counts.

Answer strictly with JSON: {"verdict": "CLEAN" | "RESIDUE", "residue": "<short description, empty if CLEAN>"}
"""


#make task ids safe for file names and joins
def clean_id(oid: str) -> str:
    return "mceval_" + oid.replace("/", "_").replace("#", "Sharp").replace(" ", "_")


#check that the missing requirement really disappeared
def find_leaks(underspec: str, clear: str, deleted: str, tests: str = "") -> list[str]:
    """Mechanical residue check: does anything from the deletion survive?"""
    leaks: list[str] = []
    if not deleted or not underspec or underspec == clear:
        return ["empty-or-unchanged"]
    low = underspec.lower()

    tokens = [re.escape(t) for t in deleted.split()]
    residual = re.sub(r"\s+".join(tokens), "", clear, count=1)

    for lit in re.findall(r"\"[^\"]{1,40}\"|'[^']{1,40}'", deleted):
        core = lit.strip("\"'").strip().lower()
        if len(core) < 3 or core not in low:
            continue

        quoted = (f'"{core}"', f"'{core}'")
        if not any(q in low for q in quoted):
            continue
        legit_occurrences = 0
        for line in residual.splitlines():
            ll = line.lower()
            skips = ll.count(core)

            stripped = line.strip()
            is_example = stripped.startswith(">>>") or (
                stripped
                and not stripped.startswith(("#", "def ", "class "))
                and stripped[0] in "'\"([{<0123456789"
            )
            if is_example:
                legit_occurrences += 0
                continue
            legit_occurrences += skips
        if legit_occurrences > 0:
            continue
        leaks.append(f"literal: {lit}")

    known = {w.lower() for w in re.findall(r"[a-z_]{6,}", (residual + " " + tests).lower())}
    dw = {w.lower() for w in re.findall(r"[a-z_]{6,}", deleted.lower())}
    for w in dw - known:
        if w in low:
            leaks.append(f"word: {w}")
    return leaks


#ask a second model to review the prompt pair
def llm_verdict(clear: str, underspec: str, deleted: str) -> dict:
    """Independent LLM audit: does any trace of the removed requirement survive?"""
    try:
        response = client.chat.completions.create(
            model="openai/gpt-4.1",
            messages=[
                {"role": "system", "content": VERIFIER_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"1. ORIGINAL PROMPT:\n{clear}\n\n"
                        f"2. UNDERSPECIFIED PROMPT:\n{underspec}\n\n"
                        f"3. DELETED_TEXT:\n{deleted}"
                    ),
                },
            ],
            temperature=0.0,
            response_format={"type": "json_object"},
            max_tokens=512,
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        console.print(f"  [WARN] Verifier failed ({e}); accepting without LLM audit.")
        return {"verdict": "ERROR", "residue": str(e)}


#curate, review, and save the selected task pairs
def main():
    console.print("[INFO] Starting curation of McEval-Hard tasks...")

    with open(ROOT / "data/raw/mceval_hard_pool.jsonl") as f:
        pool = {
            task["original_mceval_id"]: task
            for line in f
            if (task := json.loads(line)).get("language") == "python"
        }

    out_jsonl = ROOT / "data/curated/mceval_pairs.jsonl"
    out_csv = ROOT / "data/curated/mceval_selection_log.csv"

    existing = set()
    if out_jsonl.exists():
        with open(out_jsonl) as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    existing.add(item["task_id"])
        console.print(f"[INFO] Found {len(existing)} tasks already curated. Resuming...")

    curated_items = []
    if out_jsonl.exists():
        with open(out_jsonl) as f:
            for line in f:
                if line.strip():
                    curated_items.append(json.loads(line))

    for idx, oid in enumerate(TASK_IDS, 1):
        tid = clean_id(oid)
        if tid in existing:
            console.print(f"[{idx}/50] Skipping already curated: {tid}")
            continue

        raw = pool[oid]
        clear_prompt = raw["prompt"]
        tests = raw["tests"]

        console.print(f"[{idx}/50] Curating {oid} ({tid})...")

        user_content = f"ORIGINAL PROMPT:\n{clear_prompt}\n\nUNIT TESTS:\n{tests}"

        data = None
        best_fallback = None
        fallback_used = False
        fallback_residue = ""
        for attempt in range(5):
            try:
                response = client.chat.completions.create(
                    model="openai/gpt-4.1",
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.2,
                    response_format={"type": "json_object"},
                    max_tokens=2048,
                )
                raw_json = response.choices[0].message.content
                candidate = json.loads(raw_json)

                underspec = candidate.get("underspecified_prompt", "")
                deleted = candidate.get("deleted_text", "")
                leaks = find_leaks(underspec, clear_prompt, deleted, tests)
                if leaks:
                    console.print(f"  Attempt {attempt + 1}: REJECTED, residue found: {leaks[:4]}")
                    user_content = (
                        f"ORIGINAL PROMPT:\n{clear_prompt}\n\nUNIT TESTS:\n{tests}\n\n"
                        f"YOUR PREVIOUS ATTEMPT WAS REJECTED because the underspecified prompt "
                        f"still contains traces of the removed requirement: {leaks}. "
                        f"Produce a new version with ZERO residue."
                    )
                    continue

                verdict = llm_verdict(clear_prompt, underspec, deleted)
                if verdict.get("verdict") != "CLEAN":
                    if verdict.get("verdict") == "RESIDUE" and best_fallback is None:
                        best_fallback = (candidate, verdict.get("residue", ""))
                    console.print(
                        f"  Attempt {attempt + 1}: verifier did not approve candidate: "
                        f"{verdict.get('residue', '')[:120]}"
                    )
                    user_content = (
                        f"ORIGINAL PROMPT:\n{clear_prompt}\n\nUNIT TESTS:\n{tests}\n\n"
                        f"YOUR PREVIOUS ATTEMPT WAS NOT APPROVED by an independent auditor. "
                        f"The audit result was: "
                        f"{verdict.get('residue', 'unspecified')}. "
                        f"Remove EVERY trace of the removed requirement (sentences, examples "
                        f"revealing it, comments, implied wording). "
                        f"If the requirement you chose CANNOT be removed without leaving a "
                        f"trace, choose a DIFFERENT requirement to remove instead."
                    )
                    continue
                data = candidate
                break
            except Exception as e:
                console.print(f"  Retry {attempt + 1}: {e}")
                time.sleep(2)
        else:
            if best_fallback is not None:
                candidate, fallback_residue = best_fallback
                console.print(
                    f"  [WARNING] {oid}: accepting best-of-5 with flagged residue: "
                    f"{fallback_residue[:100]}"
                )
                data = candidate
                fallback_used = True
            else:
                console.print(f"[ERROR] Failed to curate {oid}")
                continue

        underspec_prompt = data.get("underspecified_prompt", clear_prompt)
        deleted_text = data.get("deleted_text", "")
        gt_answer = data.get("ground_truth_answer", deleted_text)
        selection_notes = data.get("selection_notes", "")

        final_leaks = find_leaks(underspec_prompt, clear_prompt, deleted_text, tests)
        if final_leaks:
            console.print(f"  [WARNING] Accepted with residue for {oid}: {final_leaks[:4]}")
            selection_notes = f"[LEAK-FLAGGED: {final_leaks}] " + selection_notes

        if fallback_used:
            selection_notes = (
                f"[LEAK-FLAGGED: LLM verifier residue: {fallback_residue}] " + selection_notes
            )

        if underspec_prompt == clear_prompt:
            console.print("  [WARNING] Underspecified prompt was unchanged.")

        try:
            compile(tests, f"test_{tid}", "exec")
        except SyntaxError as e:
            console.print(f"  [ERROR] Syntax error in unit tests: {e}")

        task_record = {
            "task_id": tid,
            "task_level": "function",
            "source_benchmark": "McEval-Hard",
            "language": "python",
            "clear_prompt": clear_prompt,
            "underspecified_prompt": underspec_prompt,
            "deleted_text": deleted_text,
            "ground_truth_answer": gt_answer,
            "tests": tests,
            "selection_notes": selection_notes,
            "curator": "LLM (openai/gpt-4.1 via OpenRouter)",
        }

        with open(out_jsonl, "a") as f:
            f.write(json.dumps(task_record) + "\n")

        curated_items.append(task_record)
        time.sleep(0.3)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "index",
                "task_id",
                "source_benchmark",
                "selection_notes",
                "deleted_text",
                "ground_truth_answer",
                "curator",
            ]
        )
        for i, item in enumerate(curated_items, 1):
            writer.writerow(
                [
                    i,
                    item["task_id"],
                    item["source_benchmark"],
                    item["selection_notes"],
                    item["deleted_text"],
                    item["ground_truth_answer"],
                    item["curator"],
                ]
            )

    console.print(f"[INFO] McEval-Hard curation completed: {len(curated_items)} tasks saved.")


if __name__ == "__main__":
    main()
