#!/bin/bash
# C1 (study1_state_first/c1_confirmation_years, FREEZE.md part 2b): the one-shot opening of the four confirmation years.
# THIS SCRIPT READS THE SEALED TEST FILES. It is started by hand, once, only after FREEZE.md part 2b is committed:
#   tmux new -d -s c1open 'bash <abs>/study1_state_first/scripts/c1_open_all.sh --open-sealed'
# It may be started while fits are still running: it first waits until every registered fit and output head has finished.
#   1. creates the gate file that lets the GPU arbiter (c1_gpu_all.sh) start the REaLTabFormer generation jobs
#   2. REaLTabFormer test windows (CPU)                3. TabularARGN generation of the four arms (CPU, one process per fit)
#   4. waits for every REaLTabFormer generation        5. utility scoring per year, bootstrap, summary, fidelity (CPU)
# Nothing is selected, retried with other settings, or regenerated. A step that fails stops the script; the log says where.
set -u
[ "${1:-}" = "--open-sealed" ] || { echo "refusing to run: pass --open-sealed, only after FREEZE.md part 2b is committed"; exit 1; }
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
RTF=environments/realtabformer/bin/python; SD="$W/study1_state_first/scripts"; A="$W/artifacts/study1/c1_confirmation_years"
LOGD="$W/logs/study1_c1"; mkdir -p "$LOGD"; LOG="$LOGD/open_all.log"
YEARS=(2015 2016 2018 2019)
export CUDA_VISIBLE_DEVICES=
step() { echo "$1 $(date)" >> "$LOG"; }
fail() { echo "FAILED $1 $(date)" >> "$LOG"; exit 1; }

# Nothing sealed is read before every registered fit and output head has finished normally: 4 x (5 TabularARGN fits + 5 heads), 16 REaLTabFormer fits.
step "WAITING_FOR_TRAINING"
for y in "${YEARS[@]}"; do
  until [ -f "$A/$y/argn/GPU_DONE" ]; do sleep 120; done
  for f in 1 2 3 4; do until [ -f "$A/$y/rtf/report/CLEANUP_$(( y * 100 + f )).json" ]; do sleep 120; done; done
done
[ -f "$A/OPEN_SEALED" ] || date > "$A/OPEN_SEALED"; step "GATE_OPEN"
for y in "${YEARS[@]}"; do
  [ -f "$A/$y/rtf/prepared/test_parent.parquet" ] || $RTF "$SD/rtf_year_generate.py" --year "$y" --open-sealed prepare_test >> "$LOGD/rtf_prepare_test_$y.log" 2>&1 || fail "rtf_prepare_test $y"
done; step "RTF_TEST_WINDOWS"
for y in "${YEARS[@]}"; do
  until [ -f "$A/$y/argn/GPU_DONE" ]; do sleep 60; done
  pids=()
  for f in 1 2 3 4 5; do
    s=$(( y * 100 + 10 + f ))
    ./run python "$SD/argn_year_generate.py" --year "$y" --seed "$s" --open-sealed > "$LOGD/argn_gen_${y}_$s.log" 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || fail "argn_generate $y"; done
  step "ARGN_GENERATED $y"
done
for f in 1 2 3 4; do for y in "${YEARS[@]}"; do until [ -f "$A/$y/rtf/report/GEN_DONE_$(( y * 100 + f ))" ]; do sleep 120; done; done; done; step "RTF_GENERATED"
for y in "${YEARS[@]}"; do
  ./run python "$SD/c1_evaluate.py" score --year "$y" --open-sealed --jobs 12 --threads 4 > "$LOGD/eval_score_$y.log" 2>&1 || fail "score $y"; step "SCORED $y"
done
./run python "$SD/c1_evaluate.py" bootstrap --jobs 12 > "$LOGD/eval_bootstrap.log" 2>&1 || fail "bootstrap"; step "BOOTSTRAP"
./run python "$SD/c1_evaluate.py" summary > "$LOGD/eval_summary.log" 2>&1 || fail "summary"; step "SUMMARY"
for y in "${YEARS[@]}"; do
  ./run python "$SD/c1_fidelity.py" --year "$y" --open-sealed > "$LOGD/eval_fidelity_$y.log" 2>&1 || fail "fidelity $y"; step "FIDELITY $y"
done
step "OPEN_ALL_DONE"
