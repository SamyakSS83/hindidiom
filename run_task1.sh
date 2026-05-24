#!/bin/bash
# Task 1 parallel runner — no quantization, bfloat16.
#
# Models and approximate GPU memory (bf16):
#   1  Qwen/Qwen3-0.6B                     ~1.2 GB   single GPU
#   2  Qwen/Qwen3-1.7B                     ~3.4 GB   single GPU
#   3  Qwen/Qwen3-4B                       ~8 GB     single GPU
#   4  Qwen/Qwen3-8B                       ~16 GB    single GPU
#   5  Qwen/Qwen3-14B                      ~28 GB    single GPU
#   6  Qwen/Qwen3-32B                      ~64 GB    single 80 GB GPU
#   7  Qwen/Qwen3-30B-A3B  (MoE)           ~60 GB    single 80 GB GPU
#   8  meta-llama/Llama-3.2-1B-Instruct    ~2 GB     single GPU
#   9  meta-llama/Llama-3.2-3B-Instruct    ~6 GB     single GPU
#  10  meta-llama/Llama-3.1-8B-Instruct    ~16 GB    single GPU
#  11  meta-llama/Llama-3.1-70B-Instruct   ~140 GB   *** 2× GPU ***
#  12  google/gemma-3-1b-it                ~2 GB     single GPU
#  13  google/gemma-3-4b-it                ~8 GB     single GPU
#  14  google/gemma-3-12b-it               ~24 GB    single GPU
#  15  google/gemma-3-27b-it               ~54 GB    single 80 GB GPU
#  16  google/gemma-4-E2B-it               ~4 GB     single GPU
#  17  google/gemma-4-E4B-it               ~8 GB     single GPU
#  18  google/gemma-4-26B-A4B-it (MoE)     ~52 GB    single 80 GB GPU
#  19  google/gemma-4-31B-it               ~62 GB    single 80 GB GPU
#
# Model 11 (70B) needs 2 GPUs; assigned first 2 GPUs in pool.
# All other models distributed round-robin across remaining GPUs.
#
# Usage:
#   bash run_task1.sh                        # all 19 models, N_GPUS=4
#   N_GPUS=8 bash run_task1.sh              # 8 GPUs
#   GPU_IDS="0 1 2 3" bash run_task1.sh    # explicit GPU IDs
#   bash run_task1.sh "1 4 7 11"           # subset
#   METHOD=logit bash run_task1.sh         # logit scoring
#   bash run_task1.sh status               # check running jobs
#   bash run_task1.sh monitor              # live monitor (ctrl-c to quit)
#   bash run_task1.sh kill                 # kill all
#
# Logs:    logs/task1_gpu<id>.log
# Monitor: tail -f logs/task1_gpu*.log

set -u

ACTION="${1:-run}"
LOGDIR="logs"
PIDFILE="$LOGDIR/task1.pids"
mkdir -p "$LOGDIR"

METHOD="${METHOD:-decode}"       # decode | logit
NO_CONTEXT="${NO_CONTEXT:-0}"   # 1 = idiom-only mode (no sentence in prompt)
FT_LORA="${FT_LORA:-0}"         # 1 = load lora_weights_span_model_{id} adapter
DATA="${DATA:-data/eval_tasks.csv}"

# Model 11 (70B) requires 2 consecutive GPUs from the pool.
HEAVY_MODELS="${HEAVY_MODELS:-11}"
HEAVY_GPU_COUNT=2

# ── GPU pool ──────────────────────────────────────────────────────────────────
if [[ -n "${GPU_IDS:-}" ]]; then
    read -ra GPU_POOL <<< "$GPU_IDS"
else
    N_GPUS="${N_GPUS:-4}"
    GPU_POOL=()
    for ((i=0; i<N_GPUS; i++)); do GPU_POOL+=("$i"); done
fi
N_POOL="${#GPU_POOL[@]}"

# ── Helpers ───────────────────────────────────────────────────────────────────
log_for_cvd() {
    echo "$LOGDIR/task1_gpu$(echo "$1" | tr ',' '-').log"
}

# ── status ────────────────────────────────────────────────────────────────────
if [[ "$ACTION" == "status" ]]; then
    [[ -f "$PIDFILE" ]] || { echo "no pidfile"; exit 0; }
    while read cvd pid models; do
        log=$(log_for_cvd "$cvd")
        last=$(tail -n1 "$log" 2>/dev/null | cut -c1-100)
        if kill -0 "$pid" 2>/dev/null; then
            echo "GPUs [$cvd]  pid $pid  RUNNING  models=[$models]  | $last"
        else
            echo "GPUs [$cvd]  pid $pid  DONE/DEAD  models=[$models]"
        fi
    done < "$PIDFILE"
    exit 0
fi

# ── monitor ───────────────────────────────────────────────────────────────────
if [[ "$ACTION" == "monitor" ]]; then
    [[ -f "$PIDFILE" ]] || { echo "no pidfile — nothing running"; exit 0; }
    INTERVAL="${2:-5}"
    tput civis 2>/dev/null
    trap 'tput cnorm 2>/dev/null; echo' EXIT INT TERM
    while true; do
        n_workers=$(wc -l < "$PIDFILE")
        clear_lines=$(( n_workers * 2 + 4 ))
        if [[ -n "${first_done:-}" ]]; then
            tput cuu "$clear_lines" 2>/dev/null
            tput ed  2>/dev/null
        fi
        first_done=1
        echo "── Task1 monitor  $(date '+%H:%M:%S')  (refresh ${INTERVAL}s, ctrl-c to quit) ──"
        all_done=1
        while read cvd pid models; do
            log=$(log_for_cvd "$cvd")
            last=$(tail -n1 "$log" 2>/dev/null | cut -c1-100)
            if kill -0 "$pid" 2>/dev/null; then
                all_done=0
                printf "  GPUs %-6s  \e[32mRUNNING\e[0m  [%s]\n    └─ %s\n" \
                    "$cvd" "$models" "$last"
            else
                printf "  GPUs %-6s  \e[90mDONE   \e[0m  [%s]\n    └─ %s\n" \
                    "$cvd" "$models" "$last"
            fi
        done < "$PIDFILE"
        echo "────────────────────────────────────────────────────────────────────"
        if [[ "$all_done" == "1" ]]; then
            echo "All workers finished."
            tput cnorm 2>/dev/null
            exit 0
        fi
        sleep "$INTERVAL"
    done
fi

# ── kill ──────────────────────────────────────────────────────────────────────
if [[ "$ACTION" == "kill" ]]; then
    if [[ -f "$PIDFILE" ]]; then
        echo "Force killing tracked processes..."
        while read cvd pid models; do
            if kill -0 "$pid" 2>/dev/null; then
                kill -TERM -- -"$pid" 2>/dev/null
                sleep 0.5
                kill -9 -- -"$pid" 2>/dev/null && echo "  force killed [$cvd] pgid $pid"
            fi
        done < "$PIDFILE"
    else
        echo "no pidfile"
    fi

    if pgrep -f "eval_task1.py" > /dev/null; then
        echo "Killing stray eval_task1.py processes..."
        pkill -9 -f "eval_task1.py"
    fi

    rm -f "$PIDFILE"
    echo "Done."
    exit 0
fi

# ── model list ────────────────────────────────────────────────────────────────
if [[ "$ACTION" == "run" ]]; then
    MODELS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19"
else
    MODELS="$ACTION"
fi

# ── Separate heavy (multi-GPU) and light (single-GPU) models ─────────────────
declare -a HEAVY_LIST=()
declare -a LIGHT_LIST=()
for m in $MODELS; do
    if [[ " ${HEAVY_MODELS} " == *" ${m} "* ]]; then
        HEAVY_LIST+=("$m")
    else
        LIGHT_LIST+=("$m")
    fi
done

# ── Assign GPUs ───────────────────────────────────────────────────────────────
slot=0
declare -A HEAVY_GPU_MAP

for m in "${HEAVY_LIST[@]}"; do
    if (( slot + HEAVY_GPU_COUNT - 1 >= N_POOL )); then
        echo "WARNING: not enough GPUs for model $m (needs ${HEAVY_GPU_COUNT}); skipping"
        continue
    fi
    cvd=""
    for ((k=0; k<HEAVY_GPU_COUNT; k++)); do
        cvd+="${GPU_POOL[$((slot+k))]},"
    done
    cvd="${cvd%,}"
    HEAVY_GPU_MAP[$m]="$cvd"
    slot=$((slot + HEAVY_GPU_COUNT))
done

LIGHT_POOL=("${GPU_POOL[@]:$slot}")
N_LIGHT="${#LIGHT_POOL[@]}"

if (( ${#LIGHT_LIST[@]} > 0 && N_LIGHT == 0 )); then
    echo "ERROR: no GPUs left for light models. Increase N_GPUS or reduce HEAVY models."
    exit 1
fi

declare -A LIGHT_ASSIGN
for g in "${LIGHT_POOL[@]}"; do LIGHT_ASSIGN[$g]=""; done
i=0
for m in "${LIGHT_LIST[@]}"; do
    g="${LIGHT_POOL[$((i % N_LIGHT))]}"
    LIGHT_ASSIGN[$g]+=" $m"
    i=$((i+1))
done

# ── Print assignment ──────────────────────────────────────────────────────────
echo "── GPU pool: [${GPU_POOL[*]}]  method=$METHOD  no_context=$NO_CONTEXT  ft_lora=$FT_LORA ──"
for m in "${!HEAVY_GPU_MAP[@]}"; do
    echo "  GPUs ${HEAVY_GPU_MAP[$m]} → model $m  (heavy, ${HEAVY_GPU_COUNT}-GPU)"
done
for g in "${LIGHT_POOL[@]}"; do
    echo "  GPU  $g → ${LIGHT_ASSIGN[$g]:-  (idle)}"
done
echo

# ── per-model runner ──────────────────────────────────────────────────────────
run_one_model() {
    local mid=$1
    local nc_flag=""
    local ft_flag=""
    [[ "$NO_CONTEXT" == "1" ]] && nc_flag="--no_context"
    [[ "$FT_LORA"    == "1" ]] && ft_flag="--ft_lora lora_weights_span_model_${mid}"
    echo "================ MODEL $mid : start ================"
    python3 -u eval_task1.py \
        --model_id  "$mid" \
        --method    "$METHOD" \
        --data_file "$DATA" \
        $nc_flag $ft_flag \
        || echo "  MODEL $mid FAILED"
    echo "================ MODEL $mid : done ================"
}
export -f run_one_model
export METHOD NO_CONTEXT FT_LORA DATA

# ── Launch workers ────────────────────────────────────────────────────────────
> "$PIDFILE"

# Heavy (multi-GPU) workers
for m in "${!HEAVY_GPU_MAP[@]}"; do
    cvd="${HEAVY_GPU_MAP[$m]}"
    log=$(log_for_cvd "$cvd")
    echo "Launching heavy model $m on GPUs [$cvd]  (log: $log)"
    setsid bash -c "
        export CUDA_VISIBLE_DEVICES=${cvd}
        run_one_model ${m}
        echo '── DONE ──'
    " > "$log" 2>&1 &
    echo "${cvd} $! ${m}" >> "$PIDFILE"
done

# Light (single-GPU) workers
for g in "${LIGHT_POOL[@]}"; do
    models="${LIGHT_ASSIGN[$g]}"
    [[ -z "${models// }" ]] && continue
    log=$(log_for_cvd "$g")
    echo "Launching GPU $g →$models  (log: $log)"
    setsid bash -c "
        export CUDA_VISIBLE_DEVICES=${g}
        for m in ${models}; do
            run_one_model \$m
        done
        echo '── ALL DONE ──'
    " > "$log" 2>&1 &
    echo "${g} $! ${models# }" >> "$PIDFILE"
done

echo
echo "GPU pool   : ${GPU_POOL[*]}"
echo "Method     : $METHOD"
echo "PIDs       : $PIDFILE"
echo "Monitor    : bash $0 monitor"
echo "Status     : bash $0 status"
echo "Logs       : tail -f $LOGDIR/task1_gpu*.log"
echo "Kill       : bash $0 kill"
