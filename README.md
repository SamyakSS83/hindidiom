# Hindi Idiom Evaluation

## Data

- `data/benchmark.csv` — span detection dataset (1540 rows, 456 idioms): `idiom, sentence, label, split`
- `data/eval_tasks.csv` — MCQ benchmark (122 idioms): `idiom, meaning, wrong1, wrong2, sentence1, sentence2, scenario1, scenario2, scenario3`

## Setup

```bash
pip install torch transformers datasets peft tqdm pandas bitsandbytes
```

## Prepare span training data

Generates `data/span_train.jsonl` and `data/span_test.jsonl` from `benchmark.csv`, filtering out eval idioms.

```bash
python prepare_span_data.py
```

## Finetune

```bash
# single model
python finetune_span.py --model_id 4

# all models across GPUs (runs evals automatically after each)
bash run_finetune.sh
N_GPUS=8 bash run_finetune.sh
bash run_finetune.sh "4 10 11"
```

Model IDs: 1=Qwen3-0.6B, 2=Qwen3-1.7B, 3=Qwen3-4B, 4=Qwen3-8B, 5=Qwen3-14B, 6=Qwen3-32B, 7=Qwen3-30B-MoE, 8=Llama-3.2-1B, 9=Llama-3.2-3B, 10=Llama-3.1-8B, 11=Llama-3.1-70B, 12=Gemma-3-1B, 13=Gemma-3-4B, 14=Gemma-3-12B, 15=Gemma-3-27B, 16=Gemma4-E2B, 17=Gemma4-E4B, 18=Gemma4-26B-MoE, 19=Gemma4-31B

## Evaluate

### Task 1 (meaning selection)

```bash
# single model
python eval_task1.py --model_id 4
python eval_task1.py --model_id 4 --no_context
python eval_task1.py --model_id 4 --ft_lora lora_weights_span_model_4

# all models
bash run_task1.sh
NO_CONTEXT=1 bash run_task1.sh
FT_LORA=1 bash run_task1.sh
```

### Task 2 (scenario selection)

```bash
# single model
python eval_task2.py --model_id 4
python eval_task2.py --model_id 4 --ft_lora lora_weights_span_model_4

# all models
bash run_task2.sh
FT_LORA=1 bash run_task2.sh
```

### Runner options (all three scripts share the same interface)

```bash
bash run_task1.sh status             # check running jobs
bash run_task1.sh monitor            # live tail
bash run_task1.sh kill               # kill all
bash run_task1.sh "1 4 11"          # run subset
GPU_IDS="2 3 4 5" bash run_task1.sh # explicit GPU IDs
```

