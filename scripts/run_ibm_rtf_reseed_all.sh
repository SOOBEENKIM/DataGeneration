#!/bin/bash
# ibm_rtf_reseed_v1: the comparator RTF + transition table (existing fits, unchanged generation code) for the same 24 generation seeds as
# RA, on the GPUs that are free (other users' jobs are never touched), then the evaluations into docs/ibm_rtf_reseed_v1/. Earlier outputs stay.
set -u
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
LOG="$W/logs/rtf_reseed_all.log"; RTF=environments/realtabformer/bin/python; RUNS="$W/artifacts/ibm_realtabformer_v1/runs"
S08=(20261100 20261101 20261102 20261103 20261200 20261201 20261202 20261203 20261204 20261205 20261206 20261207)
S09=(20261110 20261111 20261112 20261113 20261300 20261301 20261302 20261303 20261304 20261305 20261306 20261307)
pick() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 4000 {print $1}' | head -n 3 | tr '\n' ' '; }
echo "WAITING $(date)" >> "$LOG"
while true; do G=($(pick)); if [ "${#G[@]}" -ge 1 ]; then sleep 30; G2=($(pick)); if [ "${#G2[@]}" -ge 1 ]; then G=("${G2[@]}"); break; fi; fi; sleep 120; done
N=${#G[@]}; echo "START gpus ${G[*]} $(date)" >> "$LOG"
worker() {  # $1 worker index, $2 gpu: every N-th seed of each fit
  local a=() b=() i
  for i in "${!S08[@]}"; do [ $((i % N)) -eq "$1" ] && a+=("${S08[$i]}"); done
  for i in "${!S09[@]}"; do [ $((i % N)) -eq "$1" ] && b+=("${S09[$i]}"); done
  [ "${#a[@]}" -gt 0 ] && CUDA_VISIBLE_DEVICES="$2" $RTF "$W/scripts/run_realtabformer_ibm.py" generate --fit 20261108 --arm rtf_table --seeds "${a[@]}" >> "$W/logs/rtf_reseed_gen_$1.log" 2>&1
  [ "${#b[@]}" -gt 0 ] && CUDA_VISIBLE_DEVICES="$2" $RTF "$W/scripts/run_realtabformer_ibm.py" generate --fit 20261109 --arm rtf_table --seeds "${b[@]}" >> "$W/logs/rtf_reseed_gen_$1.log" 2>&1
}
for k in "${!G[@]}"; do worker "$k" "${G[$k]}" & done
wait
C=0; for s in "${S08[@]}"; do [ -f "$RUNS/rtf_table_20261108/generated_validation_$s.parquet" ] && C=$((C + 1)); done
for s in "${S09[@]}"; do [ -f "$RUNS/rtf_table_20261109/generated_validation_$s.parquet" ] && C=$((C + 1)); done
echo "GENERATED $C/24 $(date)" >> "$LOG"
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
