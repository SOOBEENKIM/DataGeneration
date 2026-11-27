#!/bin/bash
# C1 (study1_state_first/c1_confirmation_years/FREEZE.md part 1): the 16 REaLTabFormer fits of the confirmation years
# (4 years x 4 fits), each followed by the approved checkpoint clean-up. Reads only train / validation customers of each year.
# GPU use: one job per GPU, started only on a GPU that shows NO compute process of anyone on two polls 60 s apart.
# Other users' jobs are never touched. Run inside tmux:  tmux new -d -s c1rtf 'bash <abs>/study1_state_first/scripts/c1_rtf_fits_all.sh'
set -u
GPUS="${GPUS:-0 1 2}"
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
RTF=environments/realtabformer/bin/python; S="$W/study1_state_first/scripts/rtf_year.py"; A="$W/artifacts/study1/c1_confirmation_years"
LOGD="$W/logs/study1_c1"; mkdir -p "$LOGD"; LOG="$LOGD/rtf_all.log"
YEARS=(2015 2016 2018 2019)
echo "START $(date)" >> "$LOG"
for y in "${YEARS[@]}"; do
  if [ ! -f "$A/$y/rtf/report/PREPARE.json" ]; then
    $RTF "$S" --year "$y" prepare >> "$LOGD/prepare_$y.log" 2>&1 || { echo "PREPARE_FAILED $y $(date)" >> "$LOG"; exit 1; }
    echo "PREPARED $y $(date)" >> "$LOG"
  fi
done
free_gpus() {  # indices of GPUs with no compute process at all
  local busy; busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r idx uuid mem; do
    if ! grep -q "$uuid" <<< "$busy" && [ "$mem" -lt 1500 ]; then echo "$idx"; fi
  done
}
JOBS=()   # fit number first, so that every year gets its first fit before any year gets its second
for f in 1 2 3 4; do for y in "${YEARS[@]}"; do s=$((y * 100 + f)); [ -f "$A/$y/rtf/report/CLEANUP_$s.json" ] || JOBS+=("$y $s"); done; done
echo "PENDING ${#JOBS[@]} $(date)" >> "$LOG"
next=0; declare -A PID=() SEEN=()
while true; do
  alive=0; for g in "${!PID[@]}"; do kill -0 "${PID[$g]}" 2>/dev/null && alive=1; done
  [ "$next" -ge "${#JOBS[@]}" ] && [ "$alive" -eq 0 ] && break
  FREE=" $(free_gpus | tr '\n' ' ')"
  for g in $GPUS; do
    if [[ "$FREE" == *" $g "* ]] && ! { [ -n "${PID[$g]:-}" ] && kill -0 "${PID[$g]}" 2>/dev/null; }; then
      if [ "${SEEN[$g]:-0}" -ge 1 ] && [ "$next" -lt "${#JOBS[@]}" ]; then
        read -r y s <<< "${JOBS[$next]}"; next=$((next + 1)); SEEN[$g]=0
        ( CUDA_VISIBLE_DEVICES="$g" $RTF "$S" --year "$y" fit --seed "$s" && $RTF "$S" --year "$y" cleanup --seed "$s" \
            && echo "DONE $y $s $(date)" >> "$LOG" || echo "FAILED $y $s $(date)" >> "$LOG" ) >> "$LOGD/fit_${y}_$s.log" 2>&1 &
        PID[$g]=$!; echo "LAUNCH gpu $g year $y seed $s ($next/${#JOBS[@]}) $(date)" >> "$LOG"
      else SEEN[$g]=$(( ${SEEN[$g]:-0} + 1 )); fi
    else SEEN[$g]=0; fi
  done
  sleep 60
done
echo "RTF_FITS_DONE $(date)" >> "$LOG"
