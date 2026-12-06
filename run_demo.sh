#!/usr/bin/env bash
# One requested calm/wave run; never reuse an evidence directory.
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/environment.sh"
if [[ ! -x "$USV_PYTHON" ]]; then echo 'Run bash scripts/setup_dependencies.sh first.' >&2; exit 1; fi
"$USV_PYTHON" scripts/check_runtime.py
if [[ ${1:-} == --check-only ]]; then exit 0; fi
if [[ $# != 2 && $# != 4 ]] || [[ "$1/$2" != 0/2000 && "$1/$2" != 25/2000 && "$1/$2" != 25/5000 && "$1/$2" != 50/2000 && "$1/$2" != 50/5000 && "$1/$2" != 75/2000 && "$1/$2" != 75/5000 ]]; then
    echo 'Usage: bash run_demo.sh {0|25|50|75} {2000|5000} [--force-cap-n {15|40}]; 0 uses 2000.' >&2; exit 2
fi
FORCE_CAP_N=15
if [[ $# == 4 ]]; then
    if [[ "$3" != --force-cap-n || ( "$4" != 15 && "$4" != 40 ) ]]; then
        echo 'Expected --force-cap-n 15 or --force-cap-n 40.' >&2; exit 2
    fi
    FORCE_CAP_N="$4"
fi
CODE=experiments/wave_docking_recovery_50
OUT_BASE="$USV_ROOT/validation/0/waves_${1}_f2m_${2}_map15m_goal7m_fixedroute_predictive"
if [[ "$FORCE_CAP_N" != 15 ]]; then OUT_BASE="${OUT_BASE}_${FORCE_CAP_N}N"; fi
OUT="$OUT_BASE"
while [[ -e "$OUT" ]]; do OUT="${OUT_BASE}_$(date +%Y%m%d_%H%M%S)_${RANDOM}"; done
"$USV_PYTHON" "$CODE/slam_matrix.py" --waves "$1" --max-size "$2" --force-cap-n "$FORCE_CAP_N" --output "$OUT" --prepare-only
printf 'bash run_demo.sh %q %q --force-cap-n %q\n' "$1" "$2" "$FORCE_CAP_N" > "$OUT/launch_command.txt"
echo "Results: $OUT"
trap 'status=$?; echo "Run/check exited with $status. Evidence: $OUT" >&2; tail -10 "$OUT/tests.txt" "$OUT/offline_replay.log" 2>/dev/null || true' ERR
"$USV_PYTHON" -m pytest -q "$CODE/test_free_motion.py" "$CODE/test_path_progress.py" \
    "$CODE/test_near_quay.py" "$CODE/test_goal_selection_distance.py" \
    "$CODE/test_public_control_profile.py" "$CODE/test_tracking_continuity.py" \
    "$CODE/test_single_docking_route.py" "$CODE/test_predictive_tracking.py" \
    --junitxml="$OUT/tests.xml" > "$OUT/tests.txt" 2>&1
"$USV_PYTHON" "$CODE/qualify.py" --output "$OUT" > "$OUT/offline_replay.log" 2>&1
printf '{"passed":true,"basis":"focused tests and saved-map/model qualification in this directory"}\n' > "$OUT/offline_pass.json"
echo "Checks passed. Starting visible ${1}% waves / F2M ${2}. Ctrl+C stops it."
"$USV_PYTHON" "$CODE/slam_matrix.py" --waves "$1" --max-size "$2" --force-cap-n "$FORCE_CAP_N" --output "$OUT" 2>&1 | tee "$OUT/run.log"
