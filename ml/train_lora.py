# ml/train_lora.py
"""
LoRA PEFT fine-tuning for the Content Generation Agent
======================================================

This script fine-tunes an instruction-tuned base model (e.g., Llama 3 8B Instruct)
to reliably produce:
  - Structured Quizzes in strict JSON
  - Motivational coaching messages in a consistent empathetic persona
  - Formatted summaries (e.g., Cornell Notes) as strict JSON

It uses:
  - transformers
  - peft (LoRA)
  - datasets
  - accelerate (optional but recommended)
  - bitsandbytes (optional 4-bit loading)

Quickstart
----------
1) Install deps (temp; I'll provide a requirements file next):
   pip install -U transformers peft datasets accelerate bitsandbytes evaluate rouge-score bert-score sentencepiece

2) Prepare a JSONL dataset. Easiest universal format is "generic":
   Each line is a JSON object with:
     {
       "task": "quiz" | "coach" | "summarize",
       "prompt": "<INSTRUCTION PROMPT, includes any context>",
       "completion": "<TARGET OUTPUT (ideally just JSON for quiz/summarize, text for coach)>"
     }

   Examples (one per line, no trailing commas):

   # quiz (JSON-only completion; your schema can be whatever you standardize on)
   {"task":"quiz","prompt":"Generate 5 MCQs in this JSON schema from the passage:\n<passage> ...","completion":"{\"items\":[{\"question\":\"...\",\"options\":[\"...\",\"...\",\"...\",\"...\"],\"correct_index\":2,\"explanation\":\"...\"}],\"format\":\"mcq_json\"}"}

   # coach (persona text)
   {"task":"coach","prompt":"Persona: empathetic coach.\nSituation: procrastination.\nStudent: Maya.\nWrite a short, encouraging nudge (<=80 words). Output ONLY the message text.","completion":"Hey Maya, starting can feel heavy. Set a 10-minute timer and open the first resource..."}

   # summarize (Cornell JSON)
   {"task":"summarize","prompt":"Format the following into Cornell Notes JSON with keys cues, notes, summary:\n<content> ...","completion":"{\"cues\":[\"...\"],\"notes\":[\"...\"],\"summary\":\"...\"}"}

3) Run:
   python ml/train_lora.py \
     --base_model meta-llama/Meta-Llama-3-8B-Instruct \
     --dataset_path /path/to/data.jsonl \
     --output_dir ./artifacts/lora-content-agent \
     --tasks quiz coach summarize \
     --lora_r 16 --lora_alpha 32 --lora_dropout 0.05 \
     --batch_size 2 --grad_accum 8 --epochs 2 --lr 2e-4 --cutoff_len 4096 \
     --load_in_4bit true

4) Use the adapter for inference (I’ll give you `infer_lora.py` next):
   - Load base model + PeftModel.from_pretrained(output_dir)
   - Generate with your production prompts; the model will return consistent formats.

Notes
-----
- This script **masks prompt tokens** (labels = -100) so the loss is computed only on the completion.
- You can train all three behaviors together (recommended) by passing multiple --tasks.
- If you don’t have access to Llama 3, you can substitute another instruct model
  (e.g., mistralai/Mistral-7B-Instruct). The code is model-agnostic.

"""

import json
import os
import math
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers.trainer_utils import set_seed


# -----------------------------
# Arg parsing
# -----------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA-PEFT fine-tuning for Content Agent behaviors.")
    p.add_argument("--base_model", type=str, required=True, help="e.g., meta-llama/Meta-Llama-3-8B-Instruct")
    p.add_argument("--dataset_path", type=str, required=True, help="JSONL file with fields: task, prompt, completion")
    p.add_argument("--output_dir", type=str, required=True, help="Where to save LoRA adapter")
    p.add_argument("--tasks", nargs="+", default=["quiz", "coach", "summarize"], choices=["quiz", "coach", "summarize"],
                   help="Which tasks to include from the dataset")
    p.add_argument("--cutoff_len", type=int, default=4096)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_holdout", type=float, default=0.02, help="Holdout ratio from the dataset for eval (0-0.2)")
    p.add_argument("--load_in_4bit", type=str, default="true", choices=["true", "false"], help="Use bnb 4-bit loading")
    p.add_argument("--gradient_checkpointing", type=str, default="true", choices=["true", "false"])
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--target_modules", nargs="+", default=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
                   help="LoRA target modules for Llama/Mistral families")
    p.add_argument("--save_steps", type=int, default=500)
    p.add_argument("--logging_steps", type=int, default=25)
    p.add_argument("--bf16", type=str, default="true", choices=["true", "false"])
    p.add_argument("--max_steps", type=int, default=-1, help="Optional early stop by steps")
    return p.parse_args()


# -----------------------------
# Data utilities
# -----------------------------

def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at line: {line[:120]}... -> {e}")
            # normalize keys
            if "task" not in obj or "prompt" not in obj or "completion" not in obj:
                raise ValueError("Each JSONL row must contain 'task', 'prompt', and 'completion' keys.")
            rows.append(obj)
    return rows


def filter_and_split(rows: List[Dict[str, Any]], tasks: List[str], seed: int, holdout: float) -> Tuple[Dataset, Dataset]:
    filtered = [r for r in rows if r["task"] in tasks]
    if len(filtered) == 0:
        raise ValueError(f"No rows found for tasks {tasks}")

    random.Random(seed).shuffle(filtered)
    n = len(filtered)
    m = int(n * holdout)
    eval_rows = filtered[:m]
    train_rows = filtered[m:]
    return Dataset.from_list(train_rows), Dataset.from_list(eval_rows)


# -----------------------------
# Prompt building + tokenization
# -----------------------------

SYSTEM_PROMPT = (
    "You are a specialized study assistant. "
    "Always respond in the requested strict format. "
    "For quiz and summarize tasks, output ONLY valid JSON with no extra text."
)

def build_prompt(task: str, user_prompt: str) -> str:
    """
    We use a simple pseudo-chat template to keep things model-agnostic.
    If your base has a chat template (e.g., Llama 3), you can adapt to tokenizer.apply_chat_template later.
    """
    return f"<s>[SYSTEM]\n{SYSTEM_PROMPT}\n[/SYSTEM]\n[USER]\n{user_prompt}\n[/USER]\n[ASSISTANT]\n"

@dataclass
class TokenizedExample:
    input_ids: List[int]
    attention_mask: List[int]
    labels: List[int]

def tokenize_pair(tokenizer, prompt: str, completion: str, cutoff_len: int) -> TokenizedExample:
    """
    Produces labels where prompt tokens are masked with -100 so loss is only on completion.
    """
    full_text = prompt + completion + tokenizer.eos_token
    # Tokenize prompt and completion separately to build mask
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    comp_ids = tokenizer(completion + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    input_ids = prompt_ids + comp_ids
    if len(input_ids) > cutoff_len:
        input_ids = input_ids[:cutoff_len]
    # attention
    attn = [1] * len(input_ids)
    # labels: mask prompt
    labels = [-100] * min(len(prompt_ids), len(input_ids)) + input_ids[len(prompt_ids):]
    # pad if needed
    if len(input_ids) < cutoff_len:
        pad_len = cutoff_len - len(input_ids)
        input_ids += [tokenizer.pad_token_id] * pad_len
        attn += [0] * pad_len
        labels += [-100] * pad_len
    return TokenizedExample(input_ids=input_ids, attention_mask=attn, labels=labels)


def tokenize_dataset(tokenizer, ds: Dataset, cutoff_len: int) -> Dataset:
    def _map_fn(ex):
        prompt = build_prompt(ex["task"], ex["prompt"])
        toks = tokenize_pair(tokenizer, prompt, ex["completion"], cutoff_len)
        return {
            "input_ids": toks.input_ids,
            "attention_mask": toks.attention_mask,
            "labels": toks.labels,
        }
    cols = ["input_ids", "attention_mask", "labels"]
    return ds.map(_map_fn, remove_columns=[c for c in ds.column_names if c not in cols])


# -----------------------------
# Main
# -----------------------------

def main():
    args = parse_args()
    set_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        # For causal LMs, set pad to eos
        tokenizer.pad_token = tokenizer.eos_token

    # Data
    rows = read_jsonl(args.dataset_path)
    train_ds, eval_ds = filter_and_split(rows, args.tasks, args.seed, args.eval_holdout)

    # Tokenize
    tokenized_train = tokenize_dataset(tokenizer, train_ds, args.cutoff_len)
    tokenized_eval = tokenize_dataset(tokenizer, eval_ds, args.cutoff_len) if len(eval_ds) > 0 else None

    # Base model (optionally 4-bit)
    load_in_4bit = (args.load_in_4bit.lower() == "true")
    bnb_config = None
    model_kwargs = {}
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if args.bf16.lower()=="true" else torch.float16,
            )
            model_kwargs["quantization_config"] = bnb_config
            model_kwargs["device_map"] = "auto"
        except Exception as e:
            print("bitsandbytes not available; falling back to full precision. Error:", e)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if args.bf16.lower()=="true" else torch.float16,
        low_cpu_mem_usage=True,
        **model_kwargs
    )

    if load_in_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=(args.gradient_checkpointing.lower()=="true"))

    # LoRA
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    if args.gradient_checkpointing.lower() == "true":
        model.gradient_checkpointing_enable()

    # Training setup
    total_batch_size = args.batch_size * args.grad_accum
    steps_per_epoch = math.ceil(len(tokenized_train) / total_batch_size)
    max_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=max_steps,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=(args.bf16.lower()=="true"),
        fp16=(args.bf16.lower()!="true"),
        eval_strategy="steps" if tokenized_eval and len(tokenized_eval) > 0 else "no",
        eval_steps=max(100, args.save_steps),  # infrequent eval to save time
        report_to=["none"],
        lr_scheduler_type="cosine",
        optim="paged_adamw_32bit" if not (args.bf16.lower()=="true") else "adamw_torch",
        logging_first_step=True,
        gradient_checkpointing=(args.gradient_checkpointing.lower()=="true"),
        ddp_find_unused_parameters=False,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Simple eval metric: report perplexity on holdout (masked with labels)
    def compute_metrics(eval_pred):
        # labels have -100 masked; loss is better than token-level metrics here.
        # We return empty dict so Trainer prints the eval_loss (converted to ppl below).
        return {}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval if tokenized_eval and len(tokenized_eval) > 0 else None,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    model.config.use_cache = False  # for gradient checkpointing
    trainer.train()

    # Save adapter only
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    # Compute + print final perplexity if eval exists
    if tokenized_eval and len(tokenized_eval) > 0:
        metrics = trainer.evaluate()
        if "eval_loss" in metrics:
            ppl = math.exp(metrics["eval_loss"])
            print(f"Eval Perplexity: {ppl:.3f}")

    print("\n✅ Finished! LoRA adapter saved to:", args.output_dir)
    print("Next: use this adapter for inference (I'll provide ml/infer_lora.py next).")


if __name__ == "__main__":
    main()
