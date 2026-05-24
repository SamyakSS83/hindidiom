#!/bin/bash
# Span detection finetuning parallel runner.
# Model 11 (70B, ~140 GB bf16) gets 2 GPUs. All others: single GPU.
#
# Usage:
#   bash run_finetune.sh                       # all 19 models, N_GPUS=4
#   N_GPUS=8 bash run_finetune.sh
#   GPU_IDS="0 1 2 3" bash run_finetune.sh
#   bash run_finetune.sh "4 5 11"             # subset
#   bash run_finetune.sh status
#   bash run_finetune.sh monitor
#   bash run_finetune.sh kill
#
# Logs: logs/finetune_gpu<id>.log

set -u

ACTION="${1:-run}"
LOGDIR="logs"
PIDFILE="$LOGDIR/finetune.pids"
mkdir -p "$LOGDIR"

EPOCHS="${EPOCHS:-3}"
LORA_R="${LORA_R:-16}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"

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

log_for_cvd() { echo "$LOGDIR/finetune_gpu$(echo "$1" | tr ',' '-').log"; }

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
    INTERVAL="${2:-10}"
    tput civis 2>/dev/null
    trap 'tput cnorm 2>/dev/null; echo' EXIT INT TERM
    while true; do
        n_workers=$(wc -l < "$PIDFILE")
        clear_lines=$(( n_workers * 2 + 4 ))
        if [[ -n "${first_done:-}" ]]; then
            tput cuu "$clear_lines" 2>/dev/null; tput ed 2>/dev/null
        fi
        first_done=1
        echo "── Finetune monitor  $(date '+%H:%M:%S')  (refresh ${INTERVAL}s, ctrl-c to quit) ──"
        all_done=1
        while read cvd pid models; do
            log=$(log_for_cvd "$cvd")
            last=$(tail -n1 "$log" 2>/dev/null | cut -c1-100)
            if kill -0 "$pid" 2>/dev/null; then
                all_done=0
                printf "  GPUs %-6s  \e[32mRUNNING\e[0m  [%s]\n    └─ %s\n" "$cvd" "$models" "$last"
            else
                printf "  GPUs %-6s  \e[90mDONE   \e[0m  [%s]\n    └─ %s\n" "$cvd" "$models" "$last"
            fi
        done < "$PIDFILE"
        echo "────────────────────────────────────────────────────────────────────"
        if [[ "$all_done" == "1" ]]; then
            echo "All workers finished."
            tput cnorm 2>/dev/null; exit 0
        fi
        sleep "$INTERVAL"
    done
fi

# ── kill ──────────────────────────────────────────────────────────────────────
if [[ "$ACTION" == "kill" ]]; then
    if [[ -f "$PIDFILE" ]]; then
        while read cvd pid models; do
            if kill -0 "$pid" 2>/dev/null; then
                kill -TERM -- -"$pid" 2>/dev/null; sleep 0.5
                kill -9 -- -"$pid" 2>/dev/null && echo "  killed [$cvd] pgid $pid"
            fi
        done < "$PIDFILE"
    fi
    pkill -9 -f "finetune_span.py" 2>/dev/null
    rm -f "$PIDFILE"; echo "Done."; exit 0
fi

# ── model list ────────────────────────────────────────────────────────────────
if [[ "$ACTION" == "run" ]]; then
    MODELS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19"
else
    MODELS="$ACTION"
fi

# ── Heavy / light split ───────────────────────────────────────────────────────
declare -a HEAVY_LIST=() LIGHT_LIST=()
for m in $MODELS; do
    if [[ " ${HEAVY_MODELS} " == *" ${m} "* ]]; then HEAVY_LIST+=("$m")
    else LIGHT_LIST+=("$m"); fi
done

slot=0
declare -A HEAVY_GPU_MAP
for m in "${HEAVY_LIST[@]}"; do
    if (( slot + HEAVY_GPU_COUNT - 1 >= N_POOL )); then
        echo "WARNING: not enough GPUs for model $m; skipping"; continue
    fi
    cvd=""
    for ((k=0; k<HEAVY_GPU_COUNT; k++)); do cvd+="${GPU_POOL[$((slot+k))],}"; done
    cvd="${cvd%,}"
    HEAVY_GPU_MAP[$m]="$cvd"; slot=$((slot + HEAVY_GPU_COUNT))
done

LIGHT_POOL=("${GPU_POOL[@]:$slot}")
N_LIGHT="${#LIGHT_POOL[@]}"
if (( ${#LIGHT_LIST[@]} > 0 && N_LIGHT == 0 )); then
    echo "ERROR: no GPUs left for light models."; exit 1
fi

declare -A LIGHT_ASSIGN
for g in "${LIGHT_POOL[@]}"; do LIGHT_ASSIGN[$g]=""; done
i=0
for m in "${LIGHT_LIST[@]}"; do
    g="${LIGHT_POOL[$((i % N_LIGHT))]}"; LIGHT_ASSIGN[$g]+=" $m"; i=$((i+1))
done

echo "── GPU pool: [${GPU_POOL[*]}]  epochs=$EPOCHS  lora_r=$LORA_R ──"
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
    echo "================ MODEL $mid : finetune start ================"
    python3 -u finetune_span.py \
        --model_id   "$mid" \
        --epochs     "$EPOCHS" \
        --lora_r     "$LORA_R" \
        --batch_size "$BATCH_SIZE" \
        --grad_accum "$GRAD_ACCUM" \
        || echo "  MODEL $mid FAILED"
    echo "================ MODEL $mid : finetune done ================"
}
export -f run_one_model
export EPOCHS LORA_R BATCH_SIZE GRAD_ACCUM

# ── Launch workers ────────────────────────────────────────────────────────────
> "$PIDFILE"

for m in "${!HEAVY_GPU_MAP[@]}"; do
    cvd="${HEAVY_GPU_MAP[$m]}"; log=$(log_for_cvd "$cvd")
    echo "Launching heavy model $m on GPUs [$cvd]  (log: $log)"
    setsid bash -c "
        export CUDA_VISIBLE_DEVICES=${cvd}
        run_one_model ${m}
        echo '── DONE ──'
    " > "$log" 2>&1 &
    echo "${cvd} $! ${m}" >> "$PIDFILE"
done

for g in "${LIGHT_POOL[@]}"; do
    models="${LIGHT_ASSIGN[$g]}"
    [[ -z "${models// }" ]] && continue
    log=$(log_for_cvd "$g")
    echo "Launching GPU $g →$models  (log: $log)"
    setsid bash -c "
        export CUDA_VISIBLE_DEVICES=${g}
        for m in ${models}; do run_one_model \$m; done
        echo '── ALL DONE ──'
    " > "$log" 2>&1 &
    echo "${g} $! ${models# }" >> "$PIDFILE"
done

echo
echo "GPU pool   : ${GPU_POOL[*]}"
echo "PIDs       : $PIDFILE"
echo "Monitor    : bash $0 monitor"
echo "Status     : bash $0 status"
echo "Logs       : tail -f $LOGDIR/finetune_gpu*.log"
echo "Kill       : bash $0 kill"
