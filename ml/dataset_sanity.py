# ml/utils/dataset_sanity.py
"""
Checks JSONL training data rows for:
  - required keys: task, prompt, completion
  - allowed tasks: quiz | summarize | coach
  - strict JSON in completion for quiz/summarize (and schema sanity)
  - token length stats (needs --base_model to load tokenizer)
  - simple quality checks for coach messages

Optionally:
  --strip_wrapping   removes ```json ... ``` fences in completion
  --out              writes a cleaned subset that passes all checks

Usage
-----
python ml/utils/dataset_sanity.py \
  --data data/content_agent.jsonl \
  --base_model meta-llama/Meta-Llama-3-8B-Instruct \
  --out data/clean.jsonl --strip_wrapping
"""

from __future__ import annotations
import argparse, json, re, sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to JSONL dataset")
    p.add_argument("--base_model", default=None, help="Load tokenizer for token stats")
    p.add_argument("--tasks", nargs="+", default=["quiz","summarize","coach"],
                   choices=["quiz","summarize","coach"])
    p.add_argument("--cutoff_len", type=int, default=4096)
    p.add_argument("--strip_wrapping", action="store_true",
                   help="Remove ```json ... ``` fences in completion")
    p.add_argument("--out", default=None, help="Write cleaned rows here")
    return p.parse_args()

def load_tokenizer(name: Optional[str]):
    if not name:
        return None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok
    except Exception as e:
        print(f"[warn] Could not load tokenizer {name}: {e}", file=sys.stderr)
        return None

FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)

def strip_fences(s: str) -> str:
    m = FENCE_RE.match(s)
    return m.group(1) if m else s

def is_json(text: str) -> Optional[Any]:
    try:
        return json.loads(text)
    except Exception:
        return None

def check_quiz_schema(obj: Any) -> List[str]:
    errs: List[str] = []
    if not isinstance(obj, dict):
        return ["quiz completion must be a JSON object"]
    if "items" not in obj or not isinstance(obj["items"], list) or len(obj["items"]) == 0:
        errs.append("quiz.items must be a non-empty list")
    if "format" in obj and obj["format"] != "mcq_json":
        errs.append("quiz.format must be 'mcq_json' if present")
    for i, it in enumerate(obj.get("items", [])):
        if not isinstance(it, dict):
            errs.append(f"items[{i}] must be an object"); continue
        q = it.get("question"); opts = it.get("options"); ci = it.get("correct_index")
        if not isinstance(q, str) or len(q.strip()) < 5:
            errs.append(f"items[{i}].question invalid")
        if not isinstance(opts, list) or len(opts) < 3 or not all(isinstance(o, str) for o in opts):
            errs.append(f"items[{i}].options must be list[str] len>=3")
        if not isinstance(ci, int) or ci < 0 or (isinstance(opts, list) and ci >= len(opts)):
            errs.append(f"items[{i}].correct_index out of range")
    return errs

def check_summarize_schema(obj: Any) -> List[str]:
    errs: List[str] = []
    if not isinstance(obj, dict):
        return ["summary completion must be a JSON object"]
    for k in ("cues","notes","summary"):
        if k not in obj:
            errs.append(f"missing key '{k}'")
    if "cues" in obj and not isinstance(obj["cues"], list):
        errs.append("cues must be list[str]")
    if "notes" in obj and not isinstance(obj["notes"], list):
        errs.append("notes must be list[str]")
    if "summary" in obj and not isinstance(obj["summary"], str):
        errs.append("summary must be string")
    return errs

def check_coach_text(s: str) -> List[str]:
    errs: List[str] = []
    if not isinstance(s, str) or len(s.strip()) < 5:
        errs.append("coach completion too short")
    if len(s.split()) > 120:
        errs.append("coach completion too long (>120 words)")
    # Discourage apologies / judgmental tone (soft checks)
    banned = ["lazy", "failure", "useless"]
    if any(b in s.lower() for b in banned):
        errs.append("coach tone possibly judgmental")
    return errs

def main():
    args = parse_args()
    tok = load_tokenizer(args.base_model)

    ok = 0
    bad = 0
    per_task = Counter()
    per_task_bad = Counter()
    lengths = defaultdict(list)
    cleaned_rows: List[Dict[str, Any]] = []

    with open(args.data, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line: continue
            try:
                row = json.loads(line)
            except Exception as e:
                print(f"[line {ln}] invalid JSONL: {e}", file=sys.stderr)
                bad += 1
                continue

            task = row.get("task")
            prompt = row.get("prompt")
            completion = row.get("completion")
            errs = []

            if task not in args.tasks:
                # Skip rows not in selected tasks, but don't count as bad
                continue

            for k in ("task","prompt","completion"):
                if k not in row:
                    errs.append(f"missing key '{k}'")

            if args.strip_wrapping and isinstance(completion, str):
                completion = strip_fences(completion)

            # Schema checks
            if task in ("quiz","summarize"):
                obj = is_json(completion)
                if obj is None:
                    errs.append("completion not valid JSON")
                else:
                    if task == "quiz":
                        errs += check_quiz_schema(obj)
                    else:
                        errs += check_summarize_schema(obj)
            else:
                errs += check_coach_text(str(completion))

            # Token lengths
            if tok is not None:
                try:
                    in_tokens = len(tok(prompt, add_special_tokens=False)["input_ids"])
                    out_tokens = len(tok(str(completion), add_special_tokens=False)["input_ids"])
                    lengths[task].append((in_tokens, out_tokens))
                    if in_tokens + out_tokens > args.cutoff_len:
                        errs.append(f"prompt+completion exceed cutoff_len ({in_tokens+out_tokens}>{args.cutoff_len})")
                except Exception as e:
                    print(f"[line {ln}] tokenization error: {e}", file=sys.stderr)

            if errs:
                bad += 1
                per_task_bad[task] += 1
                print(f"[line {ln}] task={task} ❌ " + " | ".join(errs), file=sys.stderr)
            else:
                ok += 1
                per_task[task] += 1
                cleaned = {"task": task, "prompt": prompt, "completion": completion}
                cleaned_rows.append(cleaned)

    # Stats
    print("\n=== DATASET REPORT ===")
    print(f"Passed: {ok} | Failed: {bad}")
    for t in ["quiz","summarize","coach"]:
        if per_task[t] or per_task_bad[t]:
            print(f"- {t}: {per_task[t]} ok, {per_task_bad[t]} bad")
            if lengths[t]:
                avg_in = sum(i for i,_ in lengths[t]) / len(lengths[t])
                avg_out = sum(o for _,o in lengths[t]) / len(lengths[t])
                print(f"  avg tokens -> prompt: {avg_in:.1f}, completion: {avg_out:.1f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as g:
            for r in cleaned_rows:
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n✅ Wrote cleaned dataset to: {args.out}")

if __name__ == "__main__":
    main()
