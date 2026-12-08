#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

# 16 ranks x 16 experts/rank, topk=8, hidden=6144, intermediate=2048.
# 4096 tokens per rank, full DeepEP golden path (CHECK_RST=1) + fused W4A8.
#
# Usage:
#   bash op_test/run_w4a8_ep16_4096.sh
#
# Useful overrides:
#   HIP_VISIBLE_DEVICES   default 0..15
#   CHECK_RST             default 1 (do not skip golden)
#   TIMEOUT_SEC           default 1800
#   SKIP_GPU_CHECK=1      bypass the free-GPU precheck
#   GPU_MAX_USED_MIB      default 20000
#
# The current machine may be shared: by default the script refuses to start
# unless every card is idle (HCU 0 and VRAM used <= GPU_MAX_USED_MIB).
set -u

cd "$(dirname "$0")/.." || exit 1

export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# DeepEP normal-path knob requested for the 16-rank run.
export DEEP_EP_NORMAL_MNVL=1

# Model / test dimensions.
export W4A8_H=6144
export W4A8_IH=2048
export DG_LOCAL_EXPERTS=16
export DG_NUM_TOPK=8

# Keep the golden DeepEP path enabled.
export CHECK_RST="${CHECK_RST:-1}"
export W4A8_HOST_LOG="${W4A8_HOST_LOG:-1}"

# Refuse to run while another job is using the cards.
if [ "${SKIP_GPU_CHECK:-0}" != "1" ]; then
    hcu_max=$(rocm-smi --showuse 2>/dev/null | grep 'HCU use' | sed 's/.*: //' | sort -n | tail -1)
    vram_max=$(rocm-smi --showmeminfo vram 2>/dev/null | grep 'Total Used' | sed 's/.*: //' | sort -n | tail -1)
    kfd_count=$(ls /sys/class/kfd/kfd/proc 2>/dev/null | wc -l)
    echo "GPU check: hcu_max=${hcu_max:-NA} vram_max=${vram_max:-NA} MiB kfd=${kfd_count}"
    if [ "${hcu_max:-NA}" != "0.0" ] || [ "${vram_max:-999999}" -gt "${GPU_MAX_USED_MIB:-20000}" ]; then
        echo "GPU is busy; wait for it to be released or set SKIP_GPU_CHECK=1." >&2
        exit 2
    fi
fi

LOG_DIR="${LOG_DIR:-$PWD/op_test/results}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/w4a8_ep16_4096_$(date +%Y%m%d_%H%M%S).log"
TIMEOUT_SEC="${TIMEOUT_SEC:-1800}"

echo "W4A8 EP 16 ranks / 16 experts / 4096 tokens"
echo "  CHECK_RST=$CHECK_RST DEEP_EP_NORMAL_MNVL=$DEEP_EP_NORMAL_MNVL"
echo "  HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES"
echo "  log=$LOG"

set +e
timeout "$TIMEOUT_SEC" python3 op_test/test_mega_moe_w4a8_ep.py 16 specific 4096 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
set -e

echo "W4A8 EP 16 ranks finished: exit=$rc log=$LOG"
exit "$rc"
