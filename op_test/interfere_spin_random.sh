#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# Guide-style random occupancy, scoped to this daemon's own child process.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG_DIR=${1:?log directory required}
INTERVAL=${2:-5}
IFS=',' read -ra DEVICES <<< "${3:-${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/random_$(date +%Y%m%d_%H%M%S).log"
if [[ ! -x op_test/spin_occupier ]]; then
    hipcc -O2 --offload-arch=gfx938 op_test/spin_occupier.hip -o op_test/spin_occupier
fi
SPIN_PID=
stop_spin() {
    if [[ -n "$SPIN_PID" ]]; then
        local child=$SPIN_PID
        # Clear ownership first: TERM may interrupt wait and invoke EXIT.
        SPIN_PID=
        kill -KILL "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
}
trap stop_spin EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
while true; do
    device=${DEVICES[$((RANDOM % ${#DEVICES[@]}))]}
    blocks=$((30 + RANDOM % 43))
    # Use physical IDs even with a non-contiguous visible-device list.
    HIP_VISIBLE_DEVICES="$device" ./op_test/spin_occupier 0 "$blocks" >> "$LOG" 2>&1 &
    SPIN_PID=$!
    echo "$(date -Iseconds) dev=$device blocks=$blocks pid=$SPIN_PID" >> "$LOG"
    sleep "$INTERVAL"
    if ! kill -0 "$SPIN_PID" 2>/dev/null; then
        echo "occupier exited unexpectedly" >> "$LOG"
        exit 1
    fi
    stop_spin
done
