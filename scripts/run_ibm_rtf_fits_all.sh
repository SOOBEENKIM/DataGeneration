#!/bin/bash
# ibm_rtf_fits_v1 (docs/ibm_rtf_fits_v1/PROTOCOL.md): six more fits of the comparator REaLTabFormer (same command as the two existing
# fits), three rtf_table dev generations per new fit, then the utility evaluation and the summary. Existing fits and outputs stay.
# GPU use: one job per GPU, started only on a GPU that shows NO compute process of anyone on two polls 60 s apart.
set -u
GPUS="${GPUS:-0 1 2}"
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
LOG="$W/logs/rtf_fits_all.log"; RTF=environments/realtabformer/bin/python; A="$W/artifacts/ibm_realtabformer_v1"; RUNS="$A/runs"; REP="$A/report"
FITS=(20261502 20261503 20261504 20261505 20261506 20261507)   # fit number i = last digit (2..7)
gen_seeds() { local i=$(( $1 % 10 )); echo $((20261100 + 10 * i)) $((20261100 + 10 * i + 1)) $((20261100 + 10 * i + 2)); }
free_gpus() {  # indices of GPUs with no compute process at all
  local busy; busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r idx uuid mem; do
    if ! grep -q "$uuid" <<< "$busy" && [ "$mem" -lt 1500 ]; then echo "$idx"; fi
  done
}
pending() {  # "kind fit seed" lines that are not done yet; generations only for fits that exist
  local f s
  if [ "$1" = fit ]; then
    for f in "${FITS[@]}"; do [ -f "$REP/FIT_$f.json" ] || echo "fit $f 0"; done
  else
    for f in "${FITS[@]}"; do
      [ -f "$REP/FIT_$f.json" ] || continue
      for s in $(gen_seeds "$f"); do [ -f "$RUNS/rtf_table_$f/generated_validation_$s.parquet" ] || echo "gen $f $s"; done
    done
  fi
}
dispatch() {  # one pass over the pending jobs of one kind
  local JOBS=() next=0 g kind fit seed alive; declare -A PID=() SEEN=()
  mapfile -t JOBS < <(pending "$1")
  while true; do
    alive=0; for g in "${!PID[@]}"; do kill -0 "${PID[$g]}" 2>/dev/null && alive=1; done
    [ "$next" -ge "${#JOBS[@]}" ] && [ "$alive" -eq 0 ] && break
    FREE=" $(free_gpus | tr '\n' ' ')"
    for g in $GPUS; do
      if [[ "$FREE" == *" $g "* ]] && ! { [ -n "${PID[$g]:-}" ] && kill -0 "${PID[$g]}" 2>/dev/null; }; then
        if [ "${SEEN[$g]:-0}" -ge 1 ] && [ "$next" -lt "${#JOBS[@]}" ]; then
          read -r kind fit seed <<< "${JOBS[$next]}"; next=$((next + 1)); SEEN[$g]=0
          if [ "$kind" = fit ]; then
            CUDA_VISIBLE_DEVICES="$g" $RTF "$W/scripts/run_realtabformer_ibm.py" fit --seed "$fit" >> "$W/logs/rtf_fits_fit_$fit.log" 2>&1 &
          else
            CUDA_VISIBLE_DEVICES="$g" $RTF "$W/scripts/run_realtabformer_ibm.py" generate --fit "$fit" --arm rtf_table --seeds "$seed" >> "$W/logs/rtf_fits_gen_gpu$g.log" 2>&1 &
          fi
          PID[$g]=$!; echo "LAUNCH $kind gpu $g fit $fit seed $seed ($next/${#JOBS[@]}) $(date)" >> "$LOG"
        else SEEN[$g]=$(( ${SEEN[$g]:-0} + 1 )); fi
      else SEEN[$g]=0; fi
    done
    sleep 60
  done
}
echo "WAITING (strict: no compute process on the GPU; gpus $GPUS) $(date)" >> "$LOG"
dispatch fit
NF=$((6 - $(pending fit | wc -l))); echo "FITTED $NF/6 $(date)" >> "$LOG"
[ "$NF" -eq 6 ] || echo "FIT_MISSING $(pending fit | tr '\n' ';') (not retried automatically; see logs/rtf_fits_fit_<seed>.log) $(date)" >> "$LOG"
dispatch gen
if [ -n "$(pending gen)" ]; then echo "RETRY $(pending gen | wc -l) missing generations $(date)" >> "$LOG"; dispatch gen; fi
C=$((3 * NF - $(pending gen | wc -l))); echo "GENERATED $C/$((3 * NF)) $(date)" >> "$LOG"
[ "$C" -eq $((3 * NF)) ] && [ "$NF" -ge 1 ] || { echo "GENERATE_INCOMPLETE $(date)" >> "$LOG"; exit 1; }
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8
D="$W/docs/ibm_rtf_fits_v1"; mkdir -p "$D/generations" "$D/fits"
for f in 20261108 20261109 "${FITS[@]}"; do
  [ -f "$REP/FIT_$f.json" ] || continue
  cp "$REP/FIT_$f.json" "$REP/TIMING_$f.json" "$D/fits/"
done
for f in "${FITS[@]}"; do
  [ -f "$REP/FIT_$f.json" ] || continue
  for s in $(gen_seeds "$f"); do cp "$RUNS/rtf_table_$f/generation_validation_$s.json" "$D/generations/rtf_table_${f}_$s.json"; done
done
./run python "$W/scripts/run_fraud_utility.py" --dataset ibm_rtf_fits --detector stable > "$W/logs/rtf_fits_u_stable.log" 2>&1
./run python "$W/scripts/run_fraud_utility.py" --dataset ibm_rtf_fits --detector logistic > "$W/logs/rtf_fits_u_lg.log" 2>&1
echo "UTILITY $(date)" >> "$LOG"
./run python "$W/scripts/run_ibm_rtf_fits.py" summary > "$W/logs/rtf_fits_summary.log" 2>&1
echo "RTF_FITS_DONE $(date)" >> "$LOG"
