#!/bin/bash
# C1 (study1_state_first/c1_confirmation_years, FREEZE.md parts 1 and 2): the single arbiter of every GPU job of the experiment.
# It replaces c1_rtf_fits_all.sh (stopped before any fit had started) so that two dispatchers never put two of our jobs on one GPU:
# the REaLTabFormer fit measures the time of one epoch to set its epoch cap, so it must never share a GPU with another job.
#   queue, in order:  argn <year>          the 5 native TabularARGN fits of the year, then the 5 fraud-only output heads (about 25 minutes)
#                     rtffit <year> <seed> one REaLTabFormer fit and its approved checkpoint clean-up (registered order: fit number first)
#                     rtfgen <year> <seed> REaLTabFormer generation for the TEST customers, arms rtf_native and rtf_table
# rtfgen reads sealed test files. It becomes eligible only when the gate file exists; the gate is created by hand after FREEZE.md
# part 2b is committed, never by this script.
# GPU use: one job per GPU, started only on a GPU that shows NO compute process of anyone on two polls 60 s apart.
# Other users' jobs are never touched. A failed job is logged and not retried by this run.
# Run inside tmux:  tmux new -d -s c1gpu 'bash <abs>/study1_state_first/scripts/c1_gpu_all.sh'
set -u
GPUS="${GPUS:-0 1 2}"
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
RTF=environments/realtabformer/bin/python; SD="$W/study1_state_first/scripts"; A="$W/artifacts/study1/c1_confirmation_years"
LOGD="$W/logs/study1_c1"; mkdir -p "$LOGD"; LOG="$LOGD/gpu_all.log"; GATE="$A/OPEN_SEALED"
YEARS=(2015 2016 2018 2019)
JOBS=()
for y in "${YEARS[@]}"; do JOBS+=("argn $y 0"); done
for f in 1 2 3 4; do for y in "${YEARS[@]}"; do JOBS+=("rtffit $y $((y * 100 + f))"); done; done
for f in 1 2 3 4; do for y in "${YEARS[@]}"; do JOBS+=("rtfgen $y $((y * 100 + f))"); done; done

is_done() {  # kind year seed
  case "$1" in
    argn)   [ -f "$A/$2/argn/GPU_DONE" ] ;;
    rtffit) [ -f "$A/$2/rtf/report/CLEANUP_$3.json" ] ;;
    rtfgen) [ -f "$A/$2/rtf/report/GEN_DONE_$3" ] ;;
  esac
}
is_ready() {  # kind year seed
  case "$1" in
    argn|rtffit) return 0 ;;
    rtfgen) [ -f "$GATE" ] && [ -f "$A/$2/rtf/report/CLEANUP_$3.json" ] && [ -f "$A/$2/rtf/prepared/test_parent.parquet" ] && [ -f "$A/$2/transition_table.json" ] ;;
  esac
}
run_job() {  # kind year seed gpu
  case "$1" in
    argn)
      for f in 1 2 3 4 5; do CUDA_VISIBLE_DEVICES="$4" ./run python "$SD/argn_year.py" --year "$2" fit --seed $(( $2 * 100 + 10 + f )) || return 1; done
      for f in 1 2 3 4 5; do CUDA_VISIBLE_DEVICES="$4" ./run python "$SD/argn_year.py" --year "$2" heads --seed $(( $2 * 100 + 10 + f )) || return 1; done
      touch "$A/$2/argn/GPU_DONE" ;;
    rtffit)
      CUDA_VISIBLE_DEVICES="$4" $RTF "$SD/rtf_year.py" --year "$2" fit --seed "$3" && $RTF "$SD/rtf_year.py" --year "$2" cleanup --seed "$3" ;;
    rtfgen)
      CUDA_VISIBLE_DEVICES="$4" $RTF "$SD/rtf_year_generate.py" --year "$2" --seed "$3" --open-sealed generate && touch "$A/$2/rtf/report/GEN_DONE_$3" ;;
  esac
}
free_gpus() {  # indices of GPUs with no compute process at all
  local busy; busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r idx uuid mem; do
    if ! grep -q "$uuid" <<< "$busy" && [ "$mem" -lt 1500 ]; then echo "$idx"; fi
  done
}

echo "START $(date) jobs ${#JOBS[@]}" >> "$LOG"
declare -A GPID=() SEEN=() STATE=() JPID=()
while true; do
  pending=0; alive=0
  for i in "${!JOBS[@]}"; do
    read -r k y s <<< "${JOBS[$i]}"
    if [ "${STATE[$i]:-}" = running ] && ! kill -0 "${JPID[$i]}" 2>/dev/null; then
      if is_done "$k" "$y" "$s"; then STATE[$i]=done; else STATE[$i]=failed; fi
    fi
    if [ -z "${STATE[$i]:-}" ] && is_done "$k" "$y" "$s"; then STATE[$i]=done; fi
    [ -z "${STATE[$i]:-}" ] && pending=1
    [ "${STATE[$i]:-}" = running ] && alive=1
  done
  [ "$pending" -eq 0 ] && [ "$alive" -eq 0 ] && break
  FREE=" $(free_gpus | tr '\n' ' ')"
  for g in $GPUS; do
    if [[ "$FREE" == *" $g "* ]] && ! { [ -n "${GPID[$g]:-}" ] && kill -0 "${GPID[$g]}" 2>/dev/null; }; then
      if [ "${SEEN[$g]:-0}" -ge 1 ]; then
        for i in "${!JOBS[@]}"; do
          read -r k y s <<< "${JOBS[$i]}"
          if [ -z "${STATE[$i]:-}" ] && is_ready "$k" "$y" "$s"; then
            ( run_job "$k" "$y" "$s" "$g" && echo "DONE $k $y $s $(date)" >> "$LOG" || echo "FAILED $k $y $s $(date)" >> "$LOG" ) >> "$LOGD/${k}_${y}_${s}.log" 2>&1 &
            GPID[$g]=$!; JPID[$i]=$!; STATE[$i]=running; SEEN[$g]=0
            echo "LAUNCH gpu $g $k $y $s $(date)" >> "$LOG"; break
          fi
        done
      else SEEN[$g]=$(( ${SEEN[$g]:-0} + 1 )); fi
    else SEEN[$g]=0; fi
  done
  sleep 60
done
echo "GPU_ALL_DONE $(date)" >> "$LOG"
