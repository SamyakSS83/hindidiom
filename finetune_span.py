import os, sys, argparse, warnings, subprocess, gc
warnings.filterwarnings("ignore")

import transformers
transformers.logging.set_verbosity_error()

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, AutoProcessor,
    TrainingArguments, Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType

MODEL_MAP = {
    "1":  "Qwen/Qwen3-0.6B",
    "2":  "Qwen/Qwen3-1.7B",
    "3":  "Qwen/Qwen3-4B",
    "4":  "Qwen/Qwen3-8B",
    "5":  "Qwen/Qwen3-14B",
    "6":  "Qwen/Qwen3-32B",
    "7":  "Qwen/Qwen3-30B-A3B",
    "8":  "meta-llama/Llama-3.2-1B-Instruct",
    "9":  "meta-llama/Llama-3.2-3B-Instruct",
    "10": "meta-llama/Llama-3.1-8B-Instruct",
    "11": "meta-llama/Llama-3.1-70B-Instruct",
    "12": "google/gemma-3-1b-it",
    "13": "google/gemma-3-4b-it",
    "14": "google/gemma-3-12b-it",
    "15": "google/gemma-3-27b-it",
    "16": "google/gemma-4-E2B-it",
    "17": "google/gemma-4-E4B-it",
    "18": "google/gemma-4-26B-A4B-it",
    "19": "google/gemma-4-31B-it",
}

GEMMA_IDS  = {"12", "13", "14", "15", "16", "17", "18", "19"}
GEMMA4_IDS = {"16", "17", "18", "19"}
QWEN3_IDS  = {"1", "2", "3", "4", "5", "6", "7"}
MOE_IDS    = {"7", "18"}

LORA_RANK_MAP = {
    "1": 16, "2": 16, "3": 16,
    "4": 8,  "8": 16, "9": 16,
    "5": 8,  "10": 8, "13": 16,
    "6": 4,  "7": 4,
    "11": 4,
    "12": 16, "14": 8,
    "15": 4,
    "16": 8,  "17": 4,
    "18": 4,  "19": 4,
}

EPOCH_MAP = {
    "6": 2, "7": 2, "11": 2,
    "15": 2, "17": 2, "18": 2, "19": 2,
}


def tokenize_example(tokenizer, rec, is_gemma, is_qwen3, max_length=1024):
    user_text      = rec["instruction"] + "\n\n" + rec["input"]
    assistant_text = rec["output"]

    if is_gemma:
        msgs_full   = [
            {"role": "user",      "content": [{"type": "text", "text": user_text}]},
            {"role": "assistant", "content": assistant_text},
        ]
        msgs_prompt = [
            {"role": "user",      "content": [{"type": "text", "text": user_text}]},
        ]
    else:
        msgs_full   = [
            {"role": "user",      "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ]
        msgs_prompt = [
            {"role": "user",      "content": user_text},
        ]

    def apply(msgs, add_gen_prompt):
        kwargs = dict(tokenize=False, add_generation_prompt=add_gen_prompt)
        try:
            if is_qwen3:
                text = tokenizer.apply_chat_template(msgs, enable_thinking=False, **kwargs)
            else:
                text = tokenizer.apply_chat_template(msgs, **kwargs)
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, **kwargs)
        return tokenizer.encode(text, add_special_tokens=False)

    full_ids   = apply(msgs_full,   add_gen_prompt=False)[:max_length]
    prompt_ids = apply(msgs_prompt, add_gen_prompt=True)

    return full_ids, min(len(prompt_ids), len(full_ids))


class CompletionOnlyCollator:
    def __init__(self, tokenizer, max_length=1024):
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __call__(self, features):
        ids_list    = [f["input_ids"][:self.max_length] for f in features]
        prompt_lens = [min(f["prompt_len"], self.max_length) for f in features]

        max_len = max(len(ids) for ids in ids_list)
        pad_id  = self.tokenizer.pad_token_id

        padded, labels, masks = [], [], []
        for ids, plen in zip(ids_list, prompt_lens):
            pad_len = max_len - len(ids)
            padded.append(ids + [pad_id] * pad_len)
            labels.append([-100] * plen + ids[plen:] + [-100] * pad_len)
            masks.append([1] * len(ids) + [0] * pad_len)

        return {
            "input_ids":      torch.tensor(padded, dtype=torch.long),
            "attention_mask": torch.tensor(masks,  dtype=torch.long),
            "labels":         torch.tensor(labels, dtype=torch.long),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id",      type=str,   default="4")
    parser.add_argument("--epochs",        type=int,   default=3)
    parser.add_argument("--lora_r",        type=int,   default=16)
    parser.add_argument("--lora_dropout",  type=float, default=0.05)
    parser.add_argument("--lr",            type=float, default=2e-4)
    parser.add_argument("--batch_size",    type=int,   default=2)
    parser.add_argument("--grad_accum",    type=int,   default=8)
    parser.add_argument("--train_file",    type=str,   default="data/span_train.jsonl")
    parser.add_argument("--dev_file",      type=str,   default="data/span_test.jsonl")
    args = parser.parse_args()

    base_model = MODEL_MAP.get(args.model_id)
    if base_model is None:
        print(f"ERROR: unknown model_id '{args.model_id}'. Valid: {sorted(MODEL_MAP)}")
        sys.exit(1)

    is_gemma  = args.model_id in GEMMA_IDS
    is_gemma4 = args.model_id in GEMMA4_IDS
    is_qwen3  = args.model_id in QWEN3_IDS
    is_moe    = args.model_id in MOE_IDS
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    effective_rank   = LORA_RANK_MAP.get(args.model_id, args.lora_r)
    if args.lora_r != 16:
        effective_rank = args.lora_r
    effective_epochs = EPOCH_MAP.get(args.model_id, args.epochs)
    if args.epochs != 3:
        effective_epochs = args.epochs
    print(f"Model {args.model_id}: rank={effective_rank}  epochs={effective_epochs}")

    print(f"Loading {base_model}  [dtype={compute_dtype}]...")
    n_gpus = torch.cuda.device_count()
    max_memory = {i: "76GiB" for i in range(n_gpus)} if n_gpus > 1 else None
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=compute_dtype,
        device_map="auto",
        max_memory=max_memory,
    )
    model.config.use_cache = False

    if is_gemma:
        try:
            tokenizer = AutoProcessor.from_pretrained(base_model).tokenizer
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_model)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    target_modules = (
        "all-linear"
        if is_gemma4
        else ["q_proj", "k_proj", "v_proj", "o_proj",
              "gate_proj", "up_proj", "down_proj"]
    )
    effective_dropout = 0.0 if is_moe else args.lora_dropout

    lora_cfg = LoraConfig(
        r=effective_rank,
        lora_alpha=effective_rank * 2,
        target_modules=target_modules,
        lora_dropout=effective_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model.enable_input_require_grads()
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    dataset = load_dataset(
        "json",
        data_files={"train": args.train_file, "dev": args.dev_file},
    )

    def fmt(rec):
        ids, plen = tokenize_example(
            tokenizer,
            {"instruction": rec["instruction"], "input": rec["input"], "output": rec["output"]},
            is_gemma, is_qwen3,
        )
        return {"input_ids": ids, "prompt_len": plen}

    dataset = dataset.map(fmt, batched=False, remove_columns=dataset["train"].column_names)

    collator = CompletionOnlyCollator(tokenizer)

    output_dir = f"outputs_span_model_{args.model_id}"
    save_dir   = f"lora_weights_span_model_{args.model_id}"

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=effective_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        seed=3407,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["dev"],
        data_collator=collator,
        args=training_args,
    )

    print(f"Training {base_model} on span detection...")
    trainer.train()

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    print(f"Saved LoRA → {save_dir}")

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    print("GPU freed. Running post-finetune evals...")

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    env = os.environ.copy()
    if cvd:
        env["CUDA_VISIBLE_DEVICES"] = cvd

    eval_cmds = [
        [sys.executable, "-u", "eval_task1.py",
         "--model_id", args.model_id, "--method", "decode",
         "--ft_lora", save_dir, "--data_file", "data/eval_tasks.csv"],
        [sys.executable, "-u", "eval_task1.py",
         "--model_id", args.model_id, "--method", "decode",
         "--ft_lora", save_dir, "--no_context",
         "--data_file", "data/eval_tasks.csv"],
        [sys.executable, "-u", "eval_task2.py",
         "--model_id", args.model_id, "--ft_lora", save_dir,
         "--data_file", "data/eval_tasks.csv"],
    ]

    for cmd in eval_cmds:
        print(f"\n{'='*20} EVAL: {' '.join(cmd[2:])} {'='*20}")
        ret = subprocess.run(cmd, env=env)
        if ret.returncode != 0:
            print(f"  WARNING: eval returned code {ret.returncode}")


if __name__ == "__main__":
    main()
