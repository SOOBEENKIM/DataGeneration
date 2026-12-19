#!/bin/bash
# ibm_rtf_reseed_v1: the comparator RTF + transition table (existing fits, unchanged generation code) for the same 24 generation seeds as
# RA, then the evaluations into docs/ibm_rtf_reseed_v1/. Earlier outputs stay.
# GPU use: one generation per GPU, started only on a GPU that shows NO compute process of anyone on two polls 60 s apart (a first
# version checked memory only and started next to another user's small-memory jobs; it was stopped by hand before anything finished).
set -u
GPUS="${GPUS:-0 1 2}"      # run note 2: GPUS="0 1" leaves one GPU to another user
SHARE="${SHARE:-}"         # run note 3: SHARE="0" = the user allowed running next to another user's job on GPU 0
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
LOG="$W/logs/rtf_reseed_all.log"; RTF=environments/realtabformer/bin/python; RUNS="$W/artifacts/ibm_realtabformer_v1/runs"
S08=(20261100 20261101 20261102 20261103 20261200 20261201 20261202 20261203 20261204 20261205 20261206 20261207)
S09=(20261110 20261111 20261112 20261113 20261300 20261301 20261302 20261303 20261304 20261305 20261306 20261307)
free_gpus() {  # indices of GPUs with no compute process at all
  local busy; busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r idx uuid mem; do
    if ! grep -q "$uuid" <<< "$busy" && [ "$mem" -lt 1500 ]; then echo "$idx"; fi
  done
}
share_ok() {  # run note 3: on a GPU listed in SHARE, start next to another user's job when that job is small (GPU memory in use < 3 GB)
  [[ " $SHARE " == *" $1 "* ]] || return 1
  [ "$(nvidia-smi -i "$1" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 3000 ]
}
missing() {  # "fit seed" lines whose generation does not exist yet
  local s
  for s in "${S08[@]}"; do [ -f "$RUNS/rtf_table_20261108/generated_validation_$s.parquet" ] || echo "20261108 $s"; done
  for s in "${S09[@]}"; do [ -f "$RUNS/rtf_table_20261109/generated_validation_$s.parquet" ] || echo "20261109 $s"; done
}
dispatch() {  # one pass over the missing generations
  local JOBS=() next=0 g fit seed alive; declare -A PID=() SEEN=()
  mapfile -t JOBS < <(missing)
  while true; do
    alive=0; for g in "${!PID[@]}"; do kill -0 "${PID[$g]}" 2>/dev/null && alive=1; done
    [ "$next" -ge "${#JOBS[@]}" ] && [ "$alive" -eq 0 ] && break
    FREE=" $(free_gpus | tr '\n' ' ')"
    for g in $GPUS; do
      if { [[ "$FREE" == *" $g "* ]] || share_ok "$g"; } && ! { [ -n "${PID[$g]:-}" ] && kill -0 "${PID[$g]}" 2>/dev/null; }; then
        while [ "$next" -lt "${#JOBS[@]}" ]; do read -r fit seed <<< "${JOBS[$next]}"; [ -f "$RUNS/rtf_table_$fit/generated_validation_$seed.parquet" ] || break; next=$((next + 1)); done
        if [ "${SEEN[$g]:-0}" -ge 1 ] && [ "$next" -lt "${#JOBS[@]}" ]; then
          read -r fit seed <<< "${JOBS[$next]}"; next=$((next + 1)); SEEN[$g]=0
          CUDA_VISIBLE_DEVICES="$g" $RTF "$W/scripts/run_realtabformer_ibm.py" generate --fit "$fit" --arm rtf_table --seeds "$seed" >> "$W/logs/rtf_reseed_gen_gpu$g.log" 2>&1 &
          PID[$g]=$!; echo "LAUNCH gpu $g fit $fit seed $seed ($next/${#JOBS[@]}) $(date)" >> "$LOG"
        else SEEN[$g]=$(( ${SEEN[$g]:-0} + 1 )); fi
      else SEEN[$g]=0; fi
    done
    sleep 60
  done
}
if [ -n "${OLDPID:-}" ]; then  # run note 2: take over from a frozen earlier launcher once its running generations have finished
  while pgrep -u "$(id -un)" -f "run_realtabformer_ibm[.]py generate" > /dev/null; do sleep 20; done
  kill -KILL "$OLDPID" 2>/dev/null; echo "TOOK_OVER from launcher $OLDPID $(date)" >> "$LOG"
fi
echo "WAITING (strict: no compute process on the GPU; gpus $GPUS; shared with others: ${SHARE:-none}) $(date)" >> "$LOG"
dispatch
if [ -n "$(missing)" ]; then echo "RETRY $(missing | wc -l) missing $(date)" >> "$LOG"; dispatch; fi
C=$((24 - $(missing | wc -l))); echo "GENERATED $C/24 $(date)" >> "$LOG"
[ "$C" -eq 24 ] || { echo "GENERATE_INCOMPLETE $(date)" >> "$LOG"; exit 1; }
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8
D="$W/docs/ibm_rtf_reseed_v1"; mkdir -p "$D/generations"
for s in "${S08[@]}"; do cp "$RUNS/rtf_table_20261108/generation_validation_$s.json" "$D/generations/rtf_table_20261108_$s.json"; done
for s in "${S09[@]}"; do cp "$RUNS/rtf_table_20261109/generation_validation_$s.json" "$D/generations/rtf_table_20261109_$s.json"; done
./run python "$W/scripts/run_fraud_utility.py" --dataset ibm_rtf --detector stable > "$W/logs/rtf_reseed_u_stable.log" 2>&1
./run python "$W/scripts/run_fraud_utility.py" --dataset ibm_rtf --detector logistic > "$W/logs/rtf_reseed_u_lg.log" 2>&1
echo "UTILITY $(date)" >> "$LOG"
./run python "$W/scripts/run_fraud_structure.py" --dataset ibm_rtf > "$W/logs/rtf_reseed_fs.log" 2>&1 &
./run python "$W/scripts/run_rare_state_persistence.py" --dataset ibm_rtf > "$W/logs/rtf_reseed_st.log" 2>&1 &
OMP_NUM_THREADS=4 ./run python "$W/scripts/diag_time_structure.py" --t4 --t4-arm RTF --out docs/ibm_rtf_reseed_v1 --jobs 8 > "$W/logs/rtf_reseed_t4.log" 2>&1 &
wait
OMP_NUM_THREADS=4 ./run python "$W/scripts/diag_time_structure.py" --t6 --t4-arm RTF --out docs/ibm_rtf_reseed_v1 --jobs 8 > "$W/logs/rtf_reseed_t6.log" 2>&1 &
OMP_NUM_THREADS=4 ./run python "$W/scripts/diag_time_structure.py" --t1 --arms RTF --out docs/ibm_rtf_reseed_v1 --jobs 8 > "$W/logs/rtf_reseed_t1.log" 2>&1 &
wait
OMP_NUM_THREADS=4 ./run python "$W/scripts/diag_time_structure.py" --t5 --arms RA RTF --out docs/ibm_rtf_reseed_v1 --jobs 12 > "$W/logs/rtf_reseed_t5.log" 2>&1
./run python "$W/scripts/run_ibm_rtf_reseed.py" summary > "$W/logs/rtf_reseed_summary.log" 2>&1
echo "RTF_RESEED_DONE $(date)" >> "$LOG"
