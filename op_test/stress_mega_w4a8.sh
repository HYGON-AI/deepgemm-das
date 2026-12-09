#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Run full W4A8 matrix rounds for approximately HOURS, finishing the last round.
# Example: bash op_test/stress_mega_w4a8.sh 8 /path/to/session
set -euo pipefail
cd "$(dirname "$0")/.."
export TZ=Asia/Shanghai
HOURS=${1:-8}
SESSION=${2:-$PWD/op_test/results/w4a8_stress_$(date +%Y%m%d_%H%M%S)}
DURATION=$(python3 -c 'import sys; n=float(sys.argv[1]); assert n>0; print(max(1,round(n*3600)))' "$HOURS")
mkdir -p "$SESSION"
STARTED=$(date +%s)
DEADLINE=${W4A8_STRESS_DEADLINE_EPOCH:-$((STARTED + DURATION))}
ACTIVE_ROUND=
cleanup() {
    local exit_status=$?
    if [[ -n "$ACTIVE_ROUND" ]]; then
        kill -TERM -- "-$ACTIVE_ROUND" 2>/dev/null || true
        wait "$ACTIVE_ROUND" 2>/dev/null || true
    fi
    if (( exit_status == 130 || exit_status == 143 )); then
        python3 op_test/summarize_mega_w4a8_stress.py "$SESSION" --status INTERRUPTED > "$SESSION/summary_update.log"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "start=$(date -Iseconds) hours=$HOURS deadline_epoch=$DEADLINE pid=$$" | tee "$SESSION/INDEX.txt"
git rev-parse HEAD > "$SESSION/commit.txt"
sha256sum deepgemm/mega/_C.cpython-310-x86_64-linux-gnu.so > "$SESSION/binary.sha256"
python3 op_test/summarize_mega_w4a8_stress.py "$SESSION" --status RUNNING > "$SESSION/summary_update.log"
round=0
while (( round == 0 || $(date +%s) < DEADLINE )); do
    round=$((round+1))
    round_dir="$SESSION/round_$round"
    mkdir -p "$round_dir"
    before=$(date +%s)
    # Clean performance measurements in random mode; interference and
    # barrier-free launches apply only to the hang-reproduction scenarios.
    setsid env W4A8_TEST_RUNS=1 W4A8_TEST_SEED=$((2026 + round*100)) \
        W4A8_TEST_LOG_DIR="$round_dir" W4A8_INTERFERE=1 \
        W4A8_STRESS_DEADLINE_EPOCH="$DEADLINE" \
        W4A8_STRESS_SESSION_DIR="$SESSION" \
        W4A8_NDISP=$((32 + ((round-1)%3)*16)) \
        bash op_test/test_mega_w4a8.sh > "$round_dir/controller.log" 2>&1 &
    ACTIVE_ROUND=$!
    if wait "$ACTIVE_ROUND"; then rc=0; else rc=$?; fi
    ACTIVE_ROUND=
    if (( rc == 0 )); then verdict=PASS
    elif (( rc == 124 )); then verdict=REPRO-HANG
    elif (( rc == 20 )); then verdict=BUDGET-END
    else verdict=BAD; fi
    echo "round=$round verdict=$verdict rc=$rc elapsed_s=$(( $(date +%s) - before )) log=$round_dir/controller.log" | tee -a "$SESSION/rounds.txt"
    [[ $verdict != BUDGET-END ]] || break
    # A timeout is retained as a hang even if its retry succeeded. Continue
    # the campaign to gather more reproductions; other errors stop the run.
    if [[ $verdict == BAD ]]; then
        python3 op_test/summarize_mega_w4a8_stress.py "$SESSION" --status FAILED > "$SESSION/summary_update.log"
        exit "$rc"
    fi
    python3 op_test/summarize_mega_w4a8_stress.py "$SESSION" --status RUNNING > "$SESSION/summary_update.log"
done
python3 op_test/summarize_mega_w4a8_stress.py "$SESSION" --status COMPLETE > "$SESSION/summary_update.log"
echo "end=$(date -Iseconds) rounds=$round elapsed_s=$(( $(date +%s) - STARTED )) status=COMPLETE" | tee -a "$SESSION/INDEX.txt"
