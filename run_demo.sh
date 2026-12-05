#!/usr/bin/env bash
# One requested calm/wave run; never reuse an evidence directory.
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/environment.sh"
if [[ ! -x "$USV_PYTHON" ]]; then echo 'Run bash scripts/setup_dependencies.sh first.' >&2; exit 1; fi
"$USV_PYTHON" scripts/check_runtime.py
if [[ ${1:-} == --check-only ]]; then exit 0; fi
if [[ $# != 2 ]] || [[ "$1/$2" != 0/2000 && "$1/$2" != 25/2000 && "$1/$2" != 25/5000 && "$1/$2" != 50/2000 && "$1/$2" != 50/5000 && "$1/$2" != 75/2000 ]]; then
    echo 'Usage: bash run_demo.sh {0|25|50|75} {2000|5000}; 0 and 75 use 2000.' >&2; exit 2
fi
CODE=experiments/wave_docking_recovery_50
OUT="$USV_ROOT/validation/0/waves_${1}_f2m_${2}_goal7m"
while [[ -e "$OUT" ]]; do OUT="$USV_ROOT/validation/0/waves_${1}_f2m_${2}_goal7m_$(date +%Y%m%d_%H%M%S)_${RANDOM}"; done
"$USV_PYTHON" "$CODE/slam_matrix.py" --waves "$1" --max-size "$2" --output "$OUT" --prepare-only
printf 'bash run_demo.sh %q %q\n' "$1" "$2" > "$OUT/launch_command.txt"
echo "Results: $OUT"
trap 'status=$?; echo "Run/check exited with $status. Evidence: $OUT" >&2; tail -10 "$OUT/tests.txt" "$OUT/offline_replay.log" 2>/dev/null || true' ERR
"$USV_PYTHON" -m pytest -q "$CODE/test_free_motion.py" "$CODE/test_path_progress.py" \
    "$CODE/test_near_quay.py" "$CODE/test_goal_selection_distance.py" --junitxml="$OUT/tests.xml" > "$OUT/tests.txt" 2>&1
"$USV_PYTHON" "$CODE/qualify.py" --output "$OUT" > "$OUT/offline_replay.log" 2>&1
printf '{"passed":true,"basis":"focused tests and saved-map/model qualification in this directory"}\n' > "$OUT/offline_pass.json"
echo "Checks passed. Starting visible ${1}% waves / F2M ${2}. Ctrl+C stops it."
"$USV_PYTHON" "$CODE/slam_matrix.py" --waves "$1" --max-size "$2" --output "$OUT" 2>&1 | tee "$OUT/run.log"
