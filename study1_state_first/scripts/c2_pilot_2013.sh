#!/bin/bash
# C2 (study1_state_first/c2_other_families/PROTOCOL.md §4 step 2): feasibility run of the three comparators on 2013 (train -> dev customers).
# For each model: settings (timing, vocabulary ladder, epoch rule) -> one fit -> two generations for the 2013 DEV customers.
# GPU use: one job at a time, started only on a GPU that shows NO compute process of anyone on FOUR polls 60 s apart. The C1 dispatcher
# starts after two polls, so C1 always takes a free GPU first and a C2 job never shares a GPU with a REaLTabFormer fit.
# Other users' jobs are never touched. No sealed file is read (2013 development customers only).
# Run inside tmux:  tmux new -d -s c2pilot 'bash <abs>/study1_state_first/scripts/c2_pilot_2013.sh'
set -u
GPUS="${GPUS:-0 1 2}"
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
PY=environments/cofseq/bin/python; S="$W/study1_state_first/scripts/c2_models.py"; R="$W/study1_state_first/c2_other_families/reports"; A="$W/artifacts/study1/c2_other_families"
LOGD="$W/logs/study1_c2"; mkdir -p "$LOGD"; LOG="$LOGD/pilot_2013.log"
free_gpus() {
  local busy; busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r idx uuid mem; do
    if ! grep -q "$uuid" <<< "$busy" && [ "$mem" -lt 1500 ]; then echo "$idx"; fi
  done
}
wait_gpu() {   # prints the index of a GPU seen free on four consecutive polls
  declare -A seen=()
  while true; do
    FREE=" $(free_gpus | tr '\n' ' ')"
    for g in $GPUS; do
      if [[ "$FREE" == *" $g "* ]]; then seen[$g]=$(( ${seen[$g]:-0} + 1 )); else seen[$g]=0; fi
      if [ "${seen[$g]}" -ge 4 ]; then echo "$g"; return; fi
    done
    sleep 60
  done
}
echo "START $(date)" >> "$LOG"
m_id() { case "$1" in ctgan) echo 1;; cpar) echo 2;; tad) echo 3;; esac; }
for m in ctgan cpar tad; do
  seed=$(( 2013 * 100 + 20 * $(m_id "$m") + 1 ))
  if [ ! -f "$R/SETTINGS_$m.json" ]; then
    g=$(wait_gpu); echo "LAUNCH gpu $g settings $m $(date)" >> "$LOG"
    CUDA_VISIBLE_DEVICES="$g" $PY "$S" settings --model "$m" > "$LOGD/settings_$m.log" 2>&1 || { echo "FAILED settings $m $(date)" >> "$LOG"; continue; }
    echo "DONE settings $m $(date)" >> "$LOG"
  fi
  if [ ! -f "$A/2013/$m/fit_$seed/FIT.json" ]; then
    g=$(wait_gpu); echo "LAUNCH gpu $g fit $m $seed $(date)" >> "$LOG"
    CUDA_VISIBLE_DEVICES="$g" $PY "$S" fit --model "$m" --year 2013 --seed "$seed" > "$LOGD/fit_${m}_$seed.log" 2>&1 || { echo "FAILED fit $m $(date)" >> "$LOG"; continue; }
    echo "DONE fit $m $seed $(date)" >> "$LOG"
  fi
  g=$(wait_gpu); echo "LAUNCH gpu $g generate $m $seed $(date)" >> "$LOG"
  CUDA_VISIBLE_DEVICES="$g" $PY "$S" generate --model "$m" --year 2013 --seed "$seed" > "$LOGD/gen_${m}_$seed.log" 2>&1 && echo "DONE generate $m $seed $(date)" >> "$LOG" || echo "FAILED generate $m $(date)" >> "$LOG"
done
echo "PILOT_DONE $(date)" >> "$LOG"
