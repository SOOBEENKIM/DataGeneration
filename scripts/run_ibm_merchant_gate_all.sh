#!/bin/bash
# ibm_merchant_gate_v1: arm S (= R + the merchant gate at 26 position bins) for the same 24 seeds as ibm_normal_impl_v1 (CPU, same
# conditions), the amount decoding stage (SA), then the evaluations of RA vs SA into docs/ibm_merchant_gate_v1/. Earlier outputs stay.
set -u
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
export CUDA_VISIBLE_DEVICES=
LOG="$W/logs/gate_all.log"; echo "START $(date)" >> "$LOG"
./run python "$W/scripts/run_ibm_normal_impl.py" generate --set g1 --arms S --fit 20261108 > "$W/logs/gate_gen_20261108.log" 2>&1 &
./run python "$W/scripts/run_ibm_normal_impl.py" generate --set g1 --arms S --fit 20261109 > "$W/logs/gate_gen_20261109.log" 2>&1 &
wait
N=$(ls "$W"/artifacts/ibm_normal_impl_v1/runs/S_2026110[89]/generated_validation_*.parquet 2>/dev/null | wc -l)
echo "GENERATED $N/24 $(date)" >> "$LOG"
[ "$N" -eq 24 ] || { echo "GENERATE_INCOMPLETE $(date)" >> "$LOG"; exit 1; }
export OMP_NUM_THREADS=8
./run python "$W/scripts/run_ibm_normal_impl.py" decode --set g1 --arms SA > "$W/logs/gate_decode.log" 2>&1 || { echo "DECODE_FAILED $(date)" >> "$LOG"; exit 1; }
./run python "$W/scripts/run_fraud_utility.py" --dataset ibm_gate --detector stable > "$W/logs/gate_u_stable.log" 2>&1
./run python "$W/scripts/run_fraud_utility.py" --dataset ibm_gate --detector logistic > "$W/logs/gate_u_lg.log" 2>&1
echo "UTILITY $(date)" >> "$LOG"
./run python "$W/scripts/run_ibm_normal_impl.py" measure --set g1 --arms RA SA > "$W/logs/gate_measure.log" 2>&1 &
./run python "$W/scripts/run_fraud_structure.py" --dataset ibm_gate > "$W/logs/gate_fs.log" 2>&1 &
./run python "$W/scripts/run_rare_state_persistence.py" --dataset ibm_gate > "$W/logs/gate_st.log" 2>&1 &
OMP_NUM_THREADS=4 ./run python "$W/scripts/diag_time_structure.py" --t4 --t4-arm SA --out docs/ibm_merchant_gate_v1 --jobs 8 > "$W/logs/gate_t4.log" 2>&1 &
wait
OMP_NUM_THREADS=4 ./run python "$W/scripts/diag_time_structure.py" --t5 --arms RA SA --out docs/ibm_merchant_gate_v1 --jobs 12 > "$W/logs/gate_t5.log" 2>&1
./run python "$W/scripts/run_ibm_merchant_gate.py" summary > "$W/logs/gate_summary.log" 2>&1
echo "GATE_DONE $(date)" >> "$LOG"
