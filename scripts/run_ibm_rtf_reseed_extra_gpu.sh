#!/bin/bash
# ibm_rtf_reseed_v1 run note 4: a second dispatcher for one more GPU while the main launcher (run_ibm_rtf_reseed_all.sh) keeps running.
# The main launcher walks the job list from the front and cannot see this one. So this one takes jobs from the BACK of the list, and
# only while more than MARGIN unclaimed jobs remain (the main launcher needs longer than one generation to start MARGIN jobs, so it
# cannot reach a job this one is running). The last MARGIN jobs are left to the main launcher. Generation only: same fits, arm,
# seeds and generation code; the main launcher runs the evaluations.
# GPU use: starts only when the GPU shows no compute process of anyone on two polls 60 s apart.
set -u
GPU="${GPU:-2}"; MARGIN="${MARGIN:-4}"
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
LOG="$W/logs/rtf_reseed_all.log"; RTF=environments/realtabformer/bin/python; RUNS="$W/artifacts/ibm_realtabformer_v1/runs"
S08=(20261100 20261101 20261102 20261103 20261200 20261201 20261202 20261203 20261204 20261205 20261206 20261207)
S09=(20261110 20261111 20261112 20261113 20261300 20261301 20261302 20261303 20261304 20261305 20261306 20261307)
ME="$(id -un)"
one() {  # prints "fit seed" when the generation has no output and no running process of mine
  [ -f "$RUNS/rtf_table_$1/generated_validation_$2.parquet" ] && return
  pgrep -u "$ME" -f "run_realtabformer_ibm[.]py generate --fit $1 --arm rtf_table --seeds $2" > /dev/null && return
  echo "$1 $2"
}
unclaimed() {  # in the main launcher's order
  local s
  for s in "${S08[@]}"; do one 20261108 "$s"; done
  for s in "${S09[@]}"; do one 20261109 "$s"; done
}
gpu_free() {  # no compute process of anyone on this GPU
  local uuid mem
  uuid=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader | tr -d ' ')
  mem=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [ -n "$uuid" ] && ! nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid" && [ "$mem" -lt 1500 ]
}
echo "EXTRA WAITING (gpu $GPU, strict: no compute process on the GPU; jobs from the back, margin $MARGIN) $(date)" >> "$LOG"
seen=0
while true; do
  mapfile -t U < <(unclaimed)
  n=${#U[@]}
  if [ "$n" -le "$MARGIN" ]; then echo "EXTRA_DONE gpu $GPU ($n unclaimed left to the main launcher) $(date)" >> "$LOG"; break; fi
  if gpu_free; then
    if [ "$seen" -ge 1 ]; then
      read -r fit seed <<< "${U[$((n - 1))]}"
      CUDA_VISIBLE_DEVICES="$GPU" $RTF "$W/scripts/run_realtabformer_ibm.py" generate --fit "$fit" --arm rtf_table --seeds "$seed" >> "$W/logs/rtf_reseed_gen_gpu$GPU.log" 2>&1 &
      pid=$!; echo "LAUNCH gpu $GPU fit $fit seed $seed (extra, from the back; $((n - 1)) unclaimed in front) $(date)" >> "$LOG"
      wait "$pid"; seen=0; continue
    else seen=$((seen + 1)); fi
  else seen=0; fi
  sleep 60
done
