# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""CPU process-control tests; induced sleeps are not GPU hang observations."""
import json
import contextlib
import csv
import io
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from summarize_mega_w4a8_stress import summarize


RUNNER = Path(__file__).with_name('run_w4a8_stress_case.py')


def alive(pid):
    try:
        # A reparented zombie has exited and cannot retain a running GPU task.
        return Path(f'/proc/{pid}/stat').read_text().split()[2] != 'Z'
    except FileNotFoundError:
        return False


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.case = Path(self.temporary.name) / 'case'

    def tearDown(self):
        self.temporary.cleanup()

    def command(self, code, timeout='0.5', retries='1'):
        return [sys.executable, str(RUNNER), '--case-dir', str(self.case),
                '--timeout', timeout, '--retries', retries, '--retry-delay', '0',
                '--marker', 'CASE PASSED', '--', sys.executable, '-u', '-c', code]

    def test_timeout_keeps_live_snapshot_kills_workers_and_retries(self):
        code = """
import os, subprocess, sys, time
if os.environ['W4A8_CASE_ATTEMPT'] == '1':
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    print('worker=' + str(child.pid), flush=True)
    time.sleep(60)
else:
    print('CASE PASSED', flush=True)
"""
        result = subprocess.run(self.command(code), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 10, result.stdout + result.stderr)
        summary = json.loads((self.case / 'result.json').read_text())
        self.assertEqual(summary['status'], 'RECOVERED_HANG')
        self.assertEqual([r['status'] for r in summary['attempts']], ['REPRO-HANG', 'PASS'])
        first = self.case / 'attempt_1'
        worker = int((first / 'run.log').read_text().split('worker=')[1].split()[0])
        self.assertFalse(alive(worker))
        self.assertIn(str(worker), (first / 'watchdog/processes.txt').read_text())
        self.assertIn('worker=', (first / 'watchdog/last_log.txt').read_text())
        self.assertTrue((first / 'watchdog/gpu.txt').exists())
        self.assertEqual(summary['attempts'][0]['command'], summary['attempts'][1]['command'])

    def test_repeated_timeout_preserves_both_attempts(self):
        result = subprocess.run(self.command('import time; time.sleep(60)'),
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 124, result.stdout + result.stderr)
        summary = json.loads((self.case / 'result.json').read_text())
        self.assertEqual([r['status'] for r in summary['attempts']], ['REPRO-HANG', 'REPRO-HANG'])
        self.assertTrue((self.case / 'attempt_2/watchdog/trigger.json').exists())

    def test_other_failure_is_not_relabelled_as_hang(self):
        result = subprocess.run(self.command('raise SystemExit(7)'),
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 1)
        summary = json.loads((self.case / 'result.json').read_text())
        self.assertEqual(summary['status'], 'BAD')
        self.assertEqual(len(summary['attempts']), 1)
        self.assertFalse(summary['had_timeout'])

    def test_cancellation_terminates_the_test_group(self):
        proc = subprocess.Popen(self.command('import time; time.sleep(60)', timeout='60'),
                                start_new_session=True, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        try:
            metadata = self.case / 'attempt_1/result.json'
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if metadata.exists():
                    try:
                        info = json.loads(metadata.read_text())
                    except json.JSONDecodeError:
                        continue
                    if 'pid' in info:
                        break
                time.sleep(0.02)
            else:
                self.fail('runner did not start its child')
            os.kill(proc.pid, signal.SIGTERM)
            self.assertEqual(proc.wait(timeout=15), 143)
            self.assertFalse(alive(info['pid']))
            self.assertEqual(json.loads((self.case / 'result.json').read_text())['status'], 'INTERRUPTED')
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    def test_summary_keeps_recovered_timeouts_out_of_clean_performance(self):
        round_dir = self.case / 'round_1'
        for tokens, statuses in [(512, ['PASS']), (1024, ['REPRO-HANG', 'PASS'])]:
            case = round_dir / 'r1_random' / f't{tokens}'
            for number, status in enumerate(statuses, 1):
                attempt = case / f'attempt_{number}'
                attempt.mkdir(parents=True)
                (attempt / 'result.json').write_text(json.dumps(dict(status=status)))
                with (attempt / 'specific_fixture.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['kind', 'status', 'local_tokens', 'fused_ms', 'speedup'])
                    writer.writerow(['case', 'PASS', tokens, 2, 2])
                (attempt / 'run.log').write_text(
                    f'######## mode=specific local_tokens={tokens} ########\n'
                    "[rank 0] fused W4A8 {'p95': 2.5} ms\n")
            (case / 'result.json').write_text(json.dumps(dict(
                status='PASS' if len(statuses) == 1 else 'RECOVERED_HANG',
                had_timeout=len(statuses) > 1, attempts=[dict(attempt=len(statuses))])))
        (round_dir / 'verdicts.txt').write_text('verdict=PASS\nverdict=REPRO-HANG\n')
        (self.case / 'rounds.txt').write_text('verdict=REPRO-HANG elapsed_s=603\n')
        with contextlib.redirect_stdout(io.StringIO()):
            result = summarize(self.case, 'COMPLETE')
        self.assertEqual(result['status'], 'COMPLETE_WITH_HANGS')
        self.assertEqual(result['recovered_hang_cases'], 1)
        self.assertEqual(result['attempt_counts']['REPRO-HANG'], 1)
        self.assertEqual([r['tokens_per_rank'] for r in result['performance']], [512])


if __name__ == '__main__':
    unittest.main()
