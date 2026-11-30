#!/bin/bash
# Reproduces every result and figure in the findings report.
# Usage: ./run_all.sh            (about 4-5 hours on 2 CPU cores)
set -e
cd "$(dirname "$0")"
mkdir -p results/logs figures
python3 -I tests/test_no_future_leak.py
for e in exp1_history_methods exp2_shuffled_history exp3_consecutive_missing exp5_operating_conditions \
         exp4_schedule_change exp6_calibration exp7_referral exp8_reliability exp9_forward_in_time exp10_metropt exp11_complete_with_history exp12_metropt_stress; do
  echo "== $e"; python3 -I experiments/$e.py > results/logs/$e.log 2>&1
done
python3 -I analysis/study1_stats.py > results/logs/study1_stats.log 2>&1
python3 -I analysis/figures.py > results/logs/figures.log 2>&1
echo "All results in results/, figures in figures/."
