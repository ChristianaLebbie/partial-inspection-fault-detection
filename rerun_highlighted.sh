#!/bin/bash
# Rerun the experiments behind the highlighted (earlier-run) values in Chapters 3 and 4. 29 Nov 2026.
set -o pipefail
cd "$(dirname "$0")"
PY=../.venv/Scripts/python.exe
for e in exp1_history_methods exp15_fixed_false_alarm exp9_forward_in_time exp11_complete_with_history exp5_operating_conditions; do
  echo "== $(date +%H:%M) $e"
  $PY -u experiments/$e.py > results/logs/rerun_$e.log 2>&1 || { echo "FAILED $e"; exit 1; }
done
echo "== $(date +%H:%M) study1_stats"; $PY -u analysis/study1_stats.py > results/logs/rerun_study1_stats.log 2>&1 || { echo "FAILED stats"; exit 1; }
echo "== $(date +%H:%M) sv_point3"; (cd analysis && ../$PY -u sv_point3.py > ../results/logs/rerun_sv_point3.log 2>&1) || { echo "FAILED sv_point3"; exit 1; }
echo "== $(date +%H:%M) all done"
