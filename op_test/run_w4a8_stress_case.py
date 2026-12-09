# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Run one configuration with a bounded watchdog and preserve every attempt.

Exit codes: 0=PASS, 10=PASS after a recorded timeout, 124=all attempts timed
out, 1=other failure. Call under setsid to give the runner a private session.
"""
import argparse
import json
import os
import signal
import subprocess
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def stop_process_group(proc):
    # The group includes torch.multiprocessing workers, even if their parent
    # exits before they do. Always kill remaining group members after grace.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=10)


def snapshot(proc, directory, log_path, elapsed):
    directory.mkdir()
    save_json(directory / 'trigger.json', dict(
        observed_at=now(), elapsed_s=elapsed, pid=proc.pid, pgid=proc.pid,
        reason='process did not exit before the per-configuration deadline'))
    with log_path.open(errors='replace') as f:
        (directory / 'last_log.txt').write_text(''.join(deque(f, maxlen=100)))
    commands = {
        'gpu.txt': ['rocm-smi', '--showuse', '--showpids'],
        # comm avoids collecting unrelated processes' command arguments.
        'processes.txt': ['ps', '-eo', 'pid,ppid,pgid,sid,stat,etimes,wchan:32,comm'],
    }
    for filename, command in commands.items():
        try:
            result = subprocess.run(command, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, timeout=10)
            output = result.stdout
        except (OSError, subprocess.TimeoutExpired) as exc:
            output = str(exc) + '\n'
        (directory / filename).write_text(output)


def main(args):
    args.case_dir.mkdir(parents=True, exist_ok=True)
    records, proc, record, directory = [], None, None, None

    def interrupted(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        for attempt in range(1, args.retries + 2):
            directory = args.case_dir / f'attempt_{attempt}'
            directory.mkdir()  # Never overwrite an earlier attempt's evidence.
            log_path = directory / 'run.log'
            environment = os.environ.copy()
            environment['W4A8_CSV_DIR'] = str(directory.resolve())
            environment['W4A8_CASE_REPORT'] = str((directory / 'report.json').resolve())
            environment['W4A8_CASE_ATTEMPT'] = str(attempt)
            record = dict(attempt=attempt, started_at=now(), timeout_s=args.timeout,
                          command=args.command, log=str(log_path), status='RUNNING',
                          runner_pid=os.getpid(), session_id=os.getsid(0),
                          environment={key: environment.get(key) for key in (
                              'HIP_VISIBLE_DEVICES', 'W4A8_H', 'W4A8_IH',
                              'DG_LOCAL_EXPERTS', 'DG_NUM_TOPK', 'DG_TEST_SEED_OFFSET',
                              'DG_TEST_HOT_RANKS', 'DG_TEST_HOT_RATIO', 'DG_TEST_ZERO_TOKEN_RANK',
                              'W4A8_NDISP', 'W4A8_SPIN_TRAP', 'W4A8_HOST_SYNC',
                              'W4A8_L1_PREPULL_EXPERTS', 'W4A8_L1_PULL_SMS',
                              'BENCH_ITER_BARRIER', 'GOLDEN_WARMUP', 'GOLDEN_ITERS',
                              'FUSED_WARMUP', 'FUSED_ITERS', 'CORRECTNESS_ITERS')})
            save_json(directory / 'result.json', record)
            started = time.monotonic()
            with log_path.open('w') as log:
                # Child gets its own process group within the runner session.
                # Watchdog kills that group; outer cancellation kills session.
                proc = subprocess.Popen(args.command, env=environment,
                                        preexec_fn=os.setpgrp, stdout=log,
                                        stderr=subprocess.STDOUT)
                record['pid'] = proc.pid
                record['pgid'] = proc.pid
                save_json(directory / 'result.json', record)
                try:
                    rc = proc.wait(timeout=args.timeout)
                    timed_out = False
                except subprocess.TimeoutExpired:
                    timed_out = True
                    # Capture live GPU/process state BEFORE terminating workers.
                    snapshot(proc, directory / 'watchdog', log_path,
                             time.monotonic() - started)
                    stop_process_group(proc)
                    rc = proc.returncode
            if timed_out:
                status = 'REPRO-HANG'
            elif rc == 0 and args.marker in log_path.read_text(errors='replace'):
                status = 'PASS'
            else:
                status = 'BAD'
            record.update(status=status, returncode=rc, timed_out=timed_out,
                          ended_at=now(), elapsed_s=time.monotonic() - started)
            save_json(directory / 'result.json', record)
            records.append(record)
            result = dict(status=status, had_timeout=any(r['timed_out'] for r in records),
                          attempts=records, timeout_s=args.timeout)
            if status == 'PASS' and result['had_timeout']:
                result['status'] = 'RECOVERED_HANG'
            save_json(args.case_dir / 'result.json', result)
            print(f"[watchdog] attempt={attempt} status={status} "
                  f"elapsed_s={record['elapsed_s']:.1f} log={log_path}", flush=True)
            stop_process_group(proc)
            proc = None
            if status == 'PASS':
                return 10 if result['had_timeout'] else 0
            if status == 'BAD':
                return 1
            if attempt <= args.retries:
                print('[watchdog] retrying the same configuration after timeout', flush=True)
                time.sleep(args.retry_delay)
        return 124
    except SystemExit:
        if proc is not None and record is not None:
            record.update(status='INTERRUPTED', timed_out=False,
                          ended_at=now(), elapsed_s=time.monotonic() - started)
            save_json(directory / 'result.json', record)
            save_json(args.case_dir / 'result.json', dict(
                status='INTERRUPTED', had_timeout=any(r.get('timed_out') for r in records),
                attempts=records + [record], timeout_s=args.timeout))
        raise
    finally:
        if proc is not None:
            stop_process_group(proc)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-dir', required=True, type=Path)
    parser.add_argument('--timeout', type=float, default=300)
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--retry-delay', type=float, default=3)
    parser.add_argument('--marker', required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    arguments = parser.parse_args()
    if arguments.command[:1] == ['--']:
        arguments.command = arguments.command[1:]
    if not arguments.command or arguments.timeout <= 0 or arguments.retries < 0 or arguments.retry_delay < 0:
        parser.error('command, positive timeout, nonnegative retries/delay required')
    raise SystemExit(main(arguments))
