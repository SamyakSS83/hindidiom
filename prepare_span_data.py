import csv, json, random
from pathlib import Path
from itertools import groupby

SEED = 42

SPAN_INSTRUCTION = (
    "नीचे एक हिंदी वाक्य और एक मुहावरा दिया गया है। आपको यह निर्धारित करना है कि "
    "इस वाक्य में मुहावरे का प्रयोग लाक्षणिक (idiomatic) रूप में हो रहा है या "
    "शाब्दिक (literal) रूप में।\n\n"
    "Below is a Hindi sentence and a Hindi idiom. Your task is to determine whether "
    "the idiom is used in its FIGURATIVE (idiomatic) sense or its LITERAL sense.\n\n"
    "Key distinction:\n"
    "  FIGURATIVE — the phrase carries a culturally understood meaning that goes beyond "
    "what its individual words literally say. The sentence is expressing something "
    "metaphorical or idiomatic.\n"
    "  LITERAL — the words of the phrase are being used at face value, meaning exactly "
    "what they say with no figurative or metaphorical layer.\n\n"
    "Output rules (follow exactly):\n"
    "  If FIGURATIVE → output exactly:  Idiomatic: <idiom phrase>\n"
    "  If LITERAL    → output exactly:  None\n\n"
    "Copy the idiom phrase word-for-word as it appears in the Idiom field below."
)


def load_eval_idioms(path="data/eval_tasks.csv"):
    idioms = set()
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            v = row.get("idiom", "").strip()
            if v:
                idioms.add(v)
    return idioms


def load_benchmark(path="data/benchmark.csv"):
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append({
                "phrase": row["idiom"].strip(),
                "sentence": row["sentence"].strip(),
                "label": row["label"].strip(),
                "split": row["split"].strip(),
            })
    return rows


def to_sft(rec):
    inp = f"Sentence: {rec['sentence']}\nIdiom: {rec['phrase']}"
    out = f"Idiomatic: {rec['phrase']}" if rec["label"] == "idiomatic" else "None"
    return {
        "instruction": SPAN_INSTRUCTION,
        "input": inp,
        "output": out,
        "phrase": rec["phrase"],
        "label": rec["label"],
    }


def interleave_by_phrase(records):
    result = []
    for _, group in groupby(
        sorted(records, key=lambda r: r["phrase"]), key=lambda r: r["phrase"]
    ):
        items = list(group)
        idiom = [x for x in items if x["label"] == "idiomatic"]
        liter = [x for x in items if x["label"] == "literal"]
        for i in range(max(len(idiom), len(liter))):
            if i < len(idiom):
                result.append(idiom[i])
            if i < len(liter):
                result.append(liter[i])
    return result


def stats(lst):
    return {
        "total": len(lst),
        "idiomatic": sum(1 for r in lst if r["label"] == "idiomatic"),
        "literal": sum(1 for r in lst if r["label"] == "literal"),
        "phrases": len(set(r["phrase"] for r in lst)),
    }


def main():
    random.seed(SEED)
    Path("data").mkdir(exist_ok=True)

    eval_idioms = load_eval_idioms()
    all_rows = load_benchmark()

    rows = [r for r in all_rows if r["phrase"] not in eval_idioms]
    print(f"After eval filter: {len(rows)} rows (removed {len(all_rows)-len(rows)})")

    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]

    train_lits = [r for r in train if r["label"] == "literal"]
    train = train + train_lits[:int(len(train_lits) * 0.5)]

    train = interleave_by_phrase(train)

    print("Train:", stats(train))
    print("Test: ", stats(test))

    with open("data/span_train.jsonl", "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(to_sft(r), ensure_ascii=False) + "\n")

    with open("data/span_test.jsonl", "w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps(to_sft(r), ensure_ascii=False) + "\n")

    print("Written → data/span_train.jsonl  data/span_test.jsonl")


if __name__ == "__main__":
    main()
