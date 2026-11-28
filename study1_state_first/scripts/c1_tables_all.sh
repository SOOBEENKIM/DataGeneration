#!/bin/bash
# C1 (FREEZE.md part 2a): the train-estimated tables of the four confirmation years, on the CPU. Reads train customers only.
# Run inside tmux:  tmux new -d -s c1tables 'bash <abs>/study1_state_first/scripts/c1_tables_all.sh'
set -u
W=/home/ssd-990/soobeenkim/DataGeneration/workspace/research-argn-state-first
cd /home/ssd-990/soobeenkim/DataGeneration || exit 1
LOGD="$W/logs/study1_c1"; mkdir -p "$LOGD"; A="$W/study1_state_first/c1_confirmation_years/reports"
export CUDA_VISIBLE_DEVICES=
for y in 2015 2016 2018 2019; do
  if [ -f "$A/$y/TABLES.json" ]; then echo "TABLES exist $y" >> "$LOGD/tables_all.log"; continue; fi
  ./run python "$W/study1_state_first/scripts/argn_year.py" --year "$y" tables > "$LOGD/tables_$y.log" 2>&1 \
    && echo "TABLES_DONE $y $(date)" >> "$LOGD/tables_all.log" || echo "TABLES_FAILED $y $(date)" >> "$LOGD/tables_all.log"
done
echo "ALL_DONE $(date)" >> "$LOGD/tables_all.log"
