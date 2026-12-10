#!/usr/bin/env bash
# One requested calm/wave run; never reuse an evidence directory.
set -eo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/environment.sh"
if [[ ! -x "$USV_PYTHON" ]]; then echo 'Run bash scripts/setup_dependencies.sh first.' >&2; exit 1; fi
"$USV_PYTHON" scripts/check_runtime.py
if [[ ${1:-} == --check-only ]]; then exit 0; fi
if [[ $# -lt 2 ]]; then
    echo 'Usage: bash run_demo.sh WAVES F2M [--force-cap-n {15|40}] [--correction-cap-n N] [--force-tau-s S] [--controller {legacy|stsmc}]' >&2; exit 2
fi
WAVES="$1"; F2M="$2"; shift 2
OPTIONS=("$@")
CODE=experiments/wave_docking_recovery_50
OUT_BASE="$USV_ROOT/validation/0/waves_${WAVES}_f2m_${F2M}_stsmc_update"
OUT="$OUT_BASE"
while [[ -e "$OUT" ]]; do OUT="${OUT_BASE}_$(date +%Y%m%d_%H%M%S)_${RANDOM}"; done
"$USV_PYTHON" "$CODE/slam_matrix.py" --waves "$WAVES" --max-size "$F2M" "${OPTIONS[@]}" --output "$OUT" --prepare-only
{ printf 'bash run_demo.sh %q %q ' "$WAVES" "$F2M"; printf '%q ' "${OPTIONS[@]}"; printf '
'; } > "$OUT/launch_command.txt"
echo "Results: $OUT"
trap 'status=$?; echo "Run/check exited with $status. Evidence: $OUT" >&2; tail -10 "$OUT/tests.txt" "$OUT/offline_replay.log" 2>/dev/null || true' ERR
"$USV_PYTHON" -m pytest -q "$CODE/test_free_motion.py" "$CODE/test_path_progress.py" \
    "$CODE/test_near_quay.py" "$CODE/test_goal_selection_distance.py" \
    "$CODE/test_public_control_profile.py" "$CODE/test_tracking_continuity.py" \
    "$CODE/test_single_docking_route.py" "$CODE/test_predictive_tracking.py" \
    "$CODE/test_stsmc.py" "$CODE/test_entry_localisation.py" \
    --junitxml="$OUT/tests.xml" > "$OUT/tests.txt" 2>&1
"$USV_PYTHON" "$CODE/qualify.py" --output "$OUT" > "$OUT/offline_replay.log" 2>&1
printf '{"passed":true,"basis":"focused tests and saved-map/model qualification in this directory"}\n' > "$OUT/offline_pass.json"
echo "Checks passed. Starting visible ${WAVES}% waves / F2M ${F2M}. Ctrl+C stops it."
"$USV_PYTHON" "$CODE/slam_matrix.py" --waves "$WAVES" --max-size "$F2M" "${OPTIONS[@]}" --output "$OUT" 2>&1 | tee "$OUT/run.log"
