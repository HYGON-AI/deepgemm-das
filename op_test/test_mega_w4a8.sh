#!/usr/bin/env bash
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" DEEP_EP_NORMAL_MNVL=1
export TZ=Asia/Shanghai
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export W4A8_H=6144 W4A8_IH=2048 DG_LOCAL_EXPERTS=16 DG_NUM_TOPK=8
export DG_PREALLOC_SYMM=0 CHECK_RST=1 W4A8_GOLDEN_REF=lightop W4A8_GOLDEN_ACT=lightop
export W4A8_BALANCED_TOPK=0 W4A8_HOST_SYNC=0 W4A8_HOST_LOG=0 W4A8_SPIN_TRAP=0
export GOLDEN_WARMUP=${GOLDEN_WARMUP:-10} GOLDEN_ITERS=${GOLDEN_ITERS:-50}
export FUSED_WARMUP=${FUSED_WARMUP:-10} FUSED_ITERS=${FUSED_ITERS:-50}
export CORRECTNESS_ITERS=${CORRECTNESS_ITERS:-3}
export BENCH_REF_CUDAGRAPH_NORMAL=0 BENCH_FUSED_CUDAGRAPH=0
export W4A8_STAGE_TIMING=0 W4A8_PROFILE=0 BENCH_KINETO=0
export W4A8_FAIL_FAST=1
unset W4A8_L1_NGROUP W4A8_L1_PREPULL_EXPERTS W4A8_L1_PULL_SMS

# Keep the original repeat loop; choose coverage with environment variables.
# W4A8_TEST_SCENARIOS=random,hot_rank,zero_token; W4A8_TEST_RUNS=10
# W4A8_TEST_TOKENS must be one comma-separated argument for Python's CLI.
# W4A8_INTERFERE=1 adds random occupancy only to hang tests, never performance.
# W4A8_CASE_TIMEOUT=300, W4A8_CASE_RETRIES=1: snapshot, kill, retry same config.
NR=${W4A8_TEST_RANKS:-16}
RUNS=${W4A8_TEST_RUNS:-10}
TOKENS=${W4A8_TEST_TOKENS:-512,1024,2048,4096,8192}
IFS=',' read -ra TOKEN_CASES <<< "$TOKENS"
STRESS_NDISP=${W4A8_NDISP:-48}
IFS=',' read -ra SCENARIOS <<< "${W4A8_TEST_SCENARIOS:-random,hot_rank,zero_token}"
LOG_ROOT=${W4A8_TEST_LOG_DIR:-$PWD/op_test/results/w4a8_matrix_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$LOG_ROOT"
ACTIVE_TEST= INTERFERENCE_PID= HAD_HANG=0

stop_interference() {
    local status=0
    if [[ -n "$INTERFERENCE_PID" ]]; then
        local daemon=$INTERFERENCE_PID
        INTERFERENCE_PID=
        if ! kill -0 "$daemon" 2>/dev/null; then
            echo "[matrix] interference daemon exited unexpectedly" >&2
            status=1
        fi
        kill -TERM -- "-$daemon" 2>/dev/null || true
        wait "$daemon" 2>/dev/null || true
        sleep 3
    fi
    return "$status"
}
cleanup() {
    if [[ -n "$ACTIVE_TEST" ]]; then
        # Every runner owns a private session, including its worker groups.
        pkill -TERM -s "$ACTIVE_TEST" 2>/dev/null || true
        wait "$ACTIVE_TEST" 2>/dev/null || true
        pkill -KILL -s "$ACTIVE_TEST" 2>/dev/null || true
    fi
    stop_interference || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

start_interference() {
    [[ ${W4A8_INTERFERE:-0} == 1 ]] || return 0
    if [[ ! -x op_test/spin_occupier ]]; then
        hipcc -O2 --offload-arch=gfx938 op_test/spin_occupier.hip -o op_test/spin_occupier
    fi
    setsid bash op_test/interfere_spin_random.sh "$LOG_ROOT/interfere" \
        "${W4A8_INTERFERE_INTERVAL:-5}" "$HIP_VISIBLE_DEVICES" &
    INTERFERENCE_PID=$!
    sleep 1
    kill -0 "$INTERFERENCE_PID"
}
run_case() {
    local tag=$1 marker=$2
    shift 2
    if [[ -n ${W4A8_STRESS_DEADLINE_EPOCH:-} ]] && \
        (( $(date +%s) >= W4A8_STRESS_DEADLINE_EPOCH )); then
        echo "[matrix] campaign deadline reached before $tag"
        return 20
    fi
    local case_dir="$LOG_ROOT/$tag" started rc verdict
    mkdir -p "$case_dir"
    export W4A8_CSV_DIR="$case_dir"
    started=$(date +%s)
    echo "[matrix] start $tag time=$(date -Iseconds)"
    setsid python3 -u op_test/run_w4a8_stress_case.py \
        --case-dir "$case_dir" --timeout "${W4A8_CASE_TIMEOUT:-300}" \
        --retries "${W4A8_CASE_RETRIES:-1}" --marker "$marker" -- "$@" \
        > "$case_dir/runner.log" 2>&1 &
    ACTIVE_TEST=$!
    if wait "$ACTIVE_TEST"; then rc=0; else rc=$?; fi
    ACTIVE_TEST=
    if [[ $rc == 124 || $rc == 10 ]]; then verdict=REPRO-HANG; HAD_HANG=1
    elif [[ $rc == 0 ]]; then verdict=PASS
    else verdict=BAD; fi
    echo "verdict=$verdict rc=$rc elapsed_s=$(( $(date +%s) - started )) tag=$tag log=$case_dir/runner.log" | tee -a "$LOG_ROOT/verdicts.txt"
    if [[ -n ${W4A8_STRESS_SESSION_DIR:-} ]]; then
        python3 op_test/summarize_mega_w4a8_stress.py "$W4A8_STRESS_SESSION_DIR" \
            --status RUNNING > "$W4A8_STRESS_SESSION_DIR/summary_update.log"
    fi
    if [[ $verdict == BAD ]]; then
        [[ $rc != 0 ]] || rc=1
        return "$rc"
    fi
}

for ((i=1; i<=RUNS; i++)); do
    echo "===== W4A8 run $i/$RUNS ====="
    export DG_TEST_SEED_OFFSET=$(( ${W4A8_TEST_SEED:-2026} + i - 1 ))
    for scenario in "${SCENARIOS[@]}"; do
        export DG_TEST_ZERO_TOKEN_RANK=-1 DG_TEST_HOT_RANKS= BENCH_ITER_BARRIER=0
        case "$scenario" in
            random)
                stop_interference
                export BENCH_ITER_BARRIER=1 W4A8_NDISP=48
                ;;
            hot_rank)
                export W4A8_NDISP=$STRESS_NDISP
                export DG_TEST_HOT_RANKS=${W4A8_HOT_RANKS:-0,$((NR/2))}
                export DG_TEST_HOT_RATIO=${W4A8_HOT_RATIO:-1.75}
                start_interference
                ;;
            zero_token)
                export W4A8_NDISP=$STRESS_NDISP
                export DG_TEST_ZERO_TOKEN_RANK=${W4A8_ZERO_TOKEN_RANK:-$((NR-1))}
                start_interference
                ;;
            *) echo "unknown W4A8_TEST_SCENARIOS entry: $scenario" >&2; exit 2 ;;
        esac
        # One token configuration per process: the 300s deadline must not
        # include five healthy configurations' combined startup/test time.
        for tokens in "${TOKEN_CASES[@]}"; do
            run_case "r${i}_${scenario}/t${tokens}" 'W4A8 EP test PASS' \
                python3 -u op_test/test_mega_moe_w4a8_ep.py "$NR" specific "$tokens"
        done
        stop_interference
    done
done

if [[ ${W4A8_RUN_COMM_SYNC:-1} == 1 ]]; then
    start_interference
    SYNC=(python3 -u op_test/test_mega_moe_w4a8_comm_sync.py)
    run_case smoke8 '[sync-test] PASS' "${SYNC[@]}" --ranks 8 --shape v41 \
        --tokens 128 --iterations 4 --batch 4 --spin-trap 1
    run_case mixed_ndisp '[sync-test] PASS' "${SYNC[@]}" --ranks "$NR" --shape v42 \
        --tokens 512 --iterations 32 --batch 8 --mixed-ndisp --spin-trap 1
    run_case full_pull '[sync-test] PASS' "${SYNC[@]}" --ranks "$NR" --shape v42 \
        --tokens 512 --iterations 64 --batch 32 --prepull off --spin-trap 0
    if [[ ${W4A8_RUN_ACTIVATION_SYNC:-1} == 1 ]]; then
        # Large signed gate/up values exercise the asymmetric input clamp;
        # ordinary sparse communication inputs stay below the default 10.
        run_case clamp_swiglu '[sync-test] PASS' "${SYNC[@]}" --ranks "$NR" --shape v42 \
            --tokens 128 --iterations 8 --batch 4 --mixed-ndisp --spin-trap 0 \
            --activation-scale 16 --signed-input --fast-math off \
            --activation-clamp "${DG_W4A8_CLAMP:-10}"
    fi
    # Source rank0 has 1.75x input; last rank has no input. Destinations and
    # launch delays are random. Dense tests above cover hot/empty destinations.
    INPUT_COUNTS=$(python3 -c 'import sys; n=int(sys.argv[1]); print(",".join(map(str,[896]+[512]*(n-2)+[0])))' "$NR")
    run_case skewed_input '[sync-test] PASS' "${SYNC[@]}" --ranks "$NR" --shape v42 \
        --tokens 896 --token-counts "$INPUT_COUNTS" --routing random \
        --iterations 64 --batch 8 --mixed-ndisp --spin-trap 0 --launch-skew-ms 4 \
        --seed "${W4A8_TEST_SEED:-2026}"
    stop_interference
fi
if (( HAD_HANG )); then
    echo "[matrix] completed with recorded timeouts; logs=$LOG_ROOT"
    exit 124
fi
echo "[matrix] PASS logs=$LOG_ROOT"
