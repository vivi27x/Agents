# ml/infer_lora.py
"""
Inference script for the LoRA-fine-tuned Content Generation Agent.

Supports three tasks:
  - quiz:       expect STRICT JSON output
  - summarize:  expect STRICT JSON output (e.g., Cornell Notes)
  - coach:      persona text (empathetic, encouraging)

Examples
--------
python ml/infer_lora.py \
  --base_model meta-llama/Meta-Llama-3-8B-Instruct \
  --adapter_dir ./artifacts/lora-content-agent \
  --task quiz \
  --prompt "Generate 5 MCQs in this JSON schema from the passage:\n<passage>Light-dependent reactions occur in the thylakoid membrane...>"

python ml/infer_lora.py \
  --base_model meta-llama/Meta-Llama-3-8B-Instruct \
  --adapter_dir ./artifacts/lora-content-agent \
  --task summarize \
  --prompt "Format this into Cornell Notes JSON (keys: cues, notes, summary):\n<content> ... </content>"

python ml/infer_lora.py \
  --base_model meta-llama/Meta-Llama-3-8B-Instruct \
  --adapter_dir ./artifacts/lora-content-agent \
  --task coach \
  --prompt "Persona: empathetic coach. Situation: procrastination. Student: Maya. Output ONLY the message text."
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Optional, Dict, Any, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


SYSTEM_PROMPT = (
    "You are a specialized study assistant. "
    "Always respond in the requested strict format. "
    "For quiz and summarize tasks, output ONLY valid JSON with no extra text."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inference with LoRA fine-tuned Content Agent")
    p.add_argument("--base_model", type=str, required=True,
                   help="e.g., meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--adapter_dir", type=str, required=True,
                   help="Directory with saved LoRA adapter (same used in training output_dir)")
    p.add_argument("--task", type=str, choices=["quiz", "summarize", "coach"], required=True)
    p.add_argument("--prompt", type=str, default=None, help="User prompt text")
    p.add_argument("--prompt_file", type=str, default=None, help="Read prompt from file (overrides --prompt)")
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--repetition_penalty", type=float, default=1.05)
    p.add_argument("--no_repeat_ngram_size", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_4bit", type=str, default="true", choices=["true", "false"])
    p.add_argument("--device_map", type=str, default="auto")
    p.add_argument("--use_chat_template", action="store_true",
                   help="If set, use tokenizer.apply_chat_template. "
                        "Note: training used a simple custom template; default is OFF.")
    return p.parse_args()


def load_model_and_tokenizer(
    base_model: str,
    adapter_dir: str,
    use_4bit: bool,
    device_map: str
):
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: Dict[str, Any] = {}
    if use_4bit:
        try:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model_kwargs["device_map"] = device_map
        except Exception as e:
            print("[warn] bitsandbytes not available; loading in full precision. Error:", e)

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        **model_kwargs
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


def build_prompt(task: str, user_prompt: str, tokenizer, use_chat_template: bool) -> str:
    if use_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    # fallback to the simple template used during training
    return f"<s>[SYSTEM]\n{SYSTEM_PROMPT}\n[/SYSTEM]\n[USER]\n{user_prompt}\n[/USER]\n[ASSISTANT]\n"


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
    seed: int
) -> str:
    torch.manual_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    # strip the prompt tokens
    gen_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def _extract_first_json_block(text: str) -> Optional[str]:
    """
    Extract the first top-level JSON object or array from a string.
    Returns the raw JSON string (not parsed). If none found, returns None.
    """
    # Try quick balanced brace/ bracket scan
    start_positions: List[int] = []
    for i, ch in enumerate(text):
        if ch in "{[":
            start_positions.append(i)

    for start in start_positions:
        stack = []
        for j in range(start, len(text)):
            c = text[j]
            if c in "{[":
                stack.append(c)
            elif c in "}]":
                if not stack:
                    break
                open_c = stack.pop()
                if (open_c == "{" and c != "}") or (open_c == "[" and c != "]"):
                    break
                if not stack:
                    candidate = text[start:j+1].strip()
                    # quick sanity check
                    try:
                        json.loads(candidate)
                        return candidate
                    except Exception:
                        pass
        # continue trying from next start
    # Fallback: naive regex (less reliable)
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    if m:
        candidate = m.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            return None
    return None


def main():
    args = parse_args()
    prompt_text = None
    if args.prompt_file:
        with open(args.prompt_file, "r", encoding="utf-8") as f:
            prompt_text = f.read()
    elif args.prompt:
        prompt_text = args.prompt
    else:
        print("Enter prompt (Ctrl-D to end):", file=sys.stderr)
        prompt_text = sys.stdin.read()

    use_4bit = (args.use_4bit.lower() == "true")
    model, tokenizer = load_model_and_tokenizer(
        args.base_model,
        args.adapter_dir,
        use_4bit=use_4bit,
        device_map=args.device_map
    )

    prompt = build_prompt(args.task, prompt_text, tokenizer, args.use_chat_template)
    out = generate_text(
        model, tokenizer, prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        seed=args.seed
    )

    if args.task in ("quiz", "summarize"):
        json_block = _extract_first_json_block(out)
        if json_block is None:
            # As a last resort, print raw to let you debug prompt/adapter
            print(out.strip())
            sys.exit(2)
        # Pretty-print validated JSON
        try:
            parsed = json.loads(json_block)
            print(json.dumps(parsed, ensure_ascii=False, indent=2))
        except Exception:
            # If validation fails, still print the raw JSON block
            print(json_block)
            sys.exit(3)
    else:
        # coach: plain text
        print(out.strip())


if __name__ == "__main__":
    main()
