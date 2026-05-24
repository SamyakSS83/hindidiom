import os
import re
import sys
import json
import random
import argparse
import warnings
import csv

warnings.filterwarnings("ignore")
import transformers
transformers.logging.set_verbosity_error()

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoProcessor
from tqdm import tqdm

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

GEMMA_IDS = {"12", "13", "14", "15", "16", "17", "18", "19"}
QWEN3_IDS = {"1", "2", "3", "4", "5", "6", "7"}

LABELS = ["A", "B", "C"]

INSTRUCTION = (
    "नीचे एक हिंदी मुहावरा और तीन वाक्य दिए गए हैं। इनमें से केवल एक वाक्य मुहावरे का "
    "सही और उचित प्रयोग करता है — अर्थात् मुहावरे का लाक्षणिक अर्थ संदर्भ के अनुसार "
    "सटीक बैठता है। बाकी दो वाक्य या तो मुहावरे का शाब्दिक अर्थ लेते हैं या विषय से "
    "हटे हुए हैं।\n\n"
    "Below is a Hindi idiom and three sentences. Only ONE sentence uses the idiom "
    "correctly in its figurative (idiomatic) sense — the phrase carries its culturally "
    "understood meaning and fits naturally in context. The other two either take the "
    "words literally (as if they mean exactly what they say) or use the phrase in an "
    "unrelated way.\n\n"
    "Think briefly about each option, then end your response with exactly:\n"
    "Answer: <X>\n"
    "where <X> is A, B, or C."
)

INSTRUCTION_FT = (
    "आपको हिंदी मुहावरों की लाक्षणिक पहचान का विशेष प्रशिक्षण दिया गया है — आप जानते हैं "
    "कि किसी वाक्य में मुहावरा अपने लाक्षणिक अर्थ में प्रयुक्त हो रहा है या शाब्दिक अर्थ में।\n\n"
    "You have been specially trained to detect whether a Hindi idiom is used in its "
    "FIGURATIVE (idiomatic) sense or its LITERAL sense in a given sentence — you know "
    "how to read context and identify when a phrase carries its deeper, culturally "
    "understood meaning versus when it is taken at face value.\n\n"
    "Apply that exact skill here: three sentences are given, each containing the idiom. "
    "For each one, ask yourself — 'Is this idiom being used figuratively here, the way "
    "I was trained to detect? Would I output Idiomatic: <span> or None for this sentence?' "
    "Exactly ONE option would give you an idiomatic span — that is your answer.\n\n"
    "Think through each option carefully, then end your response with exactly:\n"
    "Answer: <X>\n"
    "where <X> is A, B, or C."
)


def load_task2_csv(path):
    samples = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idiom = row["idiom"].strip()
            s1    = row["scenario1"].strip()
            s2    = row["scenario2"].strip()
            s3    = row["scenario3"].strip()
            if idiom and s1 and s2 and s3:
                samples.append({
                    "idiom":      idiom,
                    "correct":    s1,
                    "literal":    s2,
                    "distractor": s3,
                })
    return samples


def build_user_text(idiom, options, ft_mode=False):
    opts  = "\n".join(f"{lbl}. {opt}" for lbl, opt in zip(LABELS, options))
    instr = INSTRUCTION_FT if ft_mode else INSTRUCTION
    return (
        f"{instr}\n\n"
        f"मुहावरा / Idiom: {idiom}\n\n"
        f"विकल्प / Options:\n{opts}"
    )


def build_prompt(tokenizer, user_text, enable_thinking):
    messages = [{"role": "user", "content": user_text}]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tokenizer.apply_chat_template(
            messages, enable_thinking=enable_thinking, **kwargs
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


THINK_RE    = re.compile(r"<think>.*?</think>", re.DOTALL)
ANSWER_RE   = re.compile(r"answer\s*[:\-]?\s*([ABC])", re.IGNORECASE)
FALLBACK_RE = re.compile(r"\b([ABC])\b")


def extract_answer(text):
    body = THINK_RE.sub("", text).strip()
    m = ANSWER_RE.findall(body)
    if m:
        return m[-1].upper()
    m = FALLBACK_RE.findall(body)
    if m:
        return m[-1].upper()
    return None


@torch.inference_mode()
def score_logit(model, tokenizer, prompt):
    device = next(model.parameters()).device
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    out = model(**enc)
    log_probs = torch.log_softmax(out.logits[0, -1, :], dim=-1)
    return {
        lbl: log_probs[tokenizer.encode(lbl, add_special_tokens=False)[0]].item()
        for lbl in LABELS
    }


@torch.inference_mode()
def generate_batch(model, tokenizer, prompts, max_new_tokens=512):
    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    enc = tokenizer(
        prompts, return_tensors="pt", padding=True,
        truncation=True, max_length=2048,
    ).to(device)
    padded_len = enc["input_ids"].shape[1]

    pad_id = (tokenizer.pad_token_id
              if tokenizer.pad_token_id is not None
              else tokenizer.eos_token_id)

    out_ids = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=pad_id,
    )
    tokenizer.padding_side = orig_side
    return [
        tokenizer.decode(out_ids[i, padded_len:], skip_special_tokens=True).strip()
        for i in range(len(prompts))
    ]


def evaluate(model, tokenizer, samples, enable_thinking, seed,
             max_new_tokens, batch_size, ft_mode=False):
    rng = random.Random(seed)

    all_prompts = []
    all_meta    = []
    for s in samples:
        options = [s["correct"], s["literal"], s["distractor"]]
        indexed = list(enumerate(options))
        rng.shuffle(indexed)
        shuffled_indices, shuffled_options = zip(*indexed)
        correct_pos   = list(shuffled_indices).index(0)
        correct_label = LABELS[correct_pos]

        user_text = build_user_text(s["idiom"], list(shuffled_options), ft_mode=ft_mode)
        prompt    = build_prompt(tokenizer, user_text, enable_thinking=enable_thinking)
        all_prompts.append(prompt)
        all_meta.append({
            "idiom":            s["idiom"],
            "correct_scenario": s["correct"],
            "shuffled_options": list(shuffled_options),
            "correct_label":    correct_label,
        })

    def chunks(lst, n):
        for i in range(0, len(lst), n):
            yield lst[i:i + n]

    all_raws = []
    for batch in tqdm(list(chunks(all_prompts, batch_size)), desc="Task2 eval"):
        all_raws.extend(
            generate_batch(model, tokenizer, batch, max_new_tokens=max_new_tokens)
        )

    correct_count  = 0
    fallback_count = 0
    results        = []

    for meta, prompt, raw in zip(all_meta, all_prompts, all_raws):
        pred = extract_answer(raw)
        fallback_scores = None
        if pred is None:
            fallback_scores = score_logit(model, tokenizer, prompt)
            pred = max(fallback_scores, key=fallback_scores.get)
            fallback_count += 1

        is_correct = (pred == meta["correct_label"])
        correct_count += int(is_correct)
        record = {**meta, "raw_output": raw, "pred_label": pred,
                  "is_correct": is_correct}
        if fallback_scores is not None:
            record["fallback_scores"] = fallback_scores
        results.append(record)

    n = len(samples)
    return {
        "accuracy":  correct_count / n if n else 0.0,
        "n":         n,
        "correct":   correct_count,
        "fallbacks": fallback_count,
        "results":   results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id",       type=str, default="4")
    parser.add_argument("--data_file",      type=str, default="data/eval_tasks.csv")
    parser.add_argument("--seed",           type=int, default=42)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--batch_size",     type=int, default=8)
    parser.add_argument("--no_thinking",    action="store_true")
    parser.add_argument("--ft_lora",        type=str, default=None)
    args = parser.parse_args()

    base_model = MODEL_MAP.get(args.model_id)
    if base_model is None:
        print(f"ERROR: unknown model_id '{args.model_id}'. Valid IDs: {sorted(MODEL_MAP)}")
        sys.exit(1)

    is_gemma        = args.model_id in GEMMA_IDS
    is_qwen3        = args.model_id in QWEN3_IDS
    enable_thinking = is_qwen3 and not args.no_thinking
    ft_mode         = args.ft_lora is not None
    compute_dtype   = (torch.bfloat16
                       if torch.cuda.is_bf16_supported() else torch.float16)

    print(f"Loading {base_model}  [dtype={compute_dtype}]...")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=compute_dtype,
        device_map="auto",
    )

    if ft_mode:
        from peft import PeftModel
        print(f"Loading LoRA adapter from {args.ft_lora} ...")
        model = PeftModel.from_pretrained(model, args.ft_lora)

    model.eval()

    if is_gemma:
        try:
            tokenizer = AutoProcessor.from_pretrained(base_model).tokenizer
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(base_model)
    else:
        tokenizer = AutoTokenizer.from_pretrained(base_model)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    samples = load_task2_csv(args.data_file)
    print(f"Loaded {len(samples)} idioms from {args.data_file}")
    print(f"thinking={enable_thinking}  ft_mode={ft_mode}  "
          f"batch_size={args.batch_size}  max_new_tokens={args.max_new_tokens}")

    out = evaluate(
        model, tokenizer, samples,
        enable_thinking=enable_thinking,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        ft_mode=ft_mode,
    )

    print(f"\n─── Task 2 Results ───")
    print(f"Model    : {base_model}  {'[FT]' if ft_mode else '[nor]'}")
    print(f"Accuracy : {out['accuracy']:.3f}  ({out['correct']}/{out['n']})")
    print(f"Fallbacks: {out['fallbacks']}  (extraction failed → logit fallback)")

    ft_tag   = "_ft" if ft_mode else ""
    out_file = f"task2_results_model_{args.model_id}{ft_tag}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({
            "model":     base_model,
            "model_id":  args.model_id,
            "ft_mode":   ft_mode,
            "ft_lora":   args.ft_lora,
            "accuracy":  out["accuracy"],
            "correct":   out["correct"],
            "n":         out["n"],
            "fallbacks": out["fallbacks"],
            "thinking":  enable_thinking,
            "seed":      args.seed,
            "results":   out["results"],
        }, f, ensure_ascii=False, indent=2)
    print(f"Saved → {out_file}")


if __name__ == "__main__":
    main()
