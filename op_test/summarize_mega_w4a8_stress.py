# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Summarize completed stress rounds; performance uses only clean random routing.

The performance table aggregates per-round rank0 statistics, not pooled
per-iteration samples. Hot/zero-load timings and retried cases are excluded.
"""
import argparse
import ast
import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def summarize(session, status):
    counts = Counter()
    for path in session.glob('round_*/verdicts.txt'):
        counts.update(re.findall(r'verdict=(PASS|REPRO-HANG|BAD)', path.read_text()))
    rounds_file = session / 'rounds.txt'
    round_rows = rounds_file.read_text() if rounds_file.exists() else ''
    round_counts = Counter(re.findall(r'verdict=(PASS|REPRO-HANG|BAD|BUDGET-END)', round_rows))
    durations = [int(n) for n in re.findall(r'elapsed_s=(\d+)', round_rows)]
    perf = defaultdict(list)
    # Legacy sweep logs and the per-token/per-attempt watchdog layout.
    csv_paths = list(session.glob('round_*/r*_random/specific_*.csv'))
    for case in session.glob('round_*/r*_random/t*/result.json'):
        result = json.loads(case.read_text())
        if result['status'] == 'PASS' and not result.get('had_timeout'):
            directory = case.parent / f"attempt_{result['attempts'][-1]['attempt']}"
            csv_paths.extend(directory.glob('specific_*.csv'))
    for path in csv_paths:
        with path.open(newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['kind'] == 'case' and r['status'] == 'PASS']
        body = (path.parent / 'run.log').read_text()
        parts = re.split(r'######## mode=specific local_tokens=(\d+) ########', body)
        chunks = {int(parts[i]): parts[i+1] for i in range(1, len(parts), 2)}
        for row in rows:
            token_count = int(row['local_tokens'])
            match = re.search(r'\[rank 0\] fused W4A8 (\{[^\n]*?\}) ms', chunks[token_count])
            stats = ast.literal_eval(match.group(1)) if match else {}
            perf[token_count].append((float(row['fused_ms']), float(row['speedup']), stats.get('p95')))
    performance = []
    for tokens, rows in sorted(perf.items()):
        medians = [r[0] for r in rows]
        tails = [r[2] for r in rows if r[2] is not None]
        performance.append(dict(
            tokens_per_rank=tokens, completed_rounds=len(rows),
            median_of_rank0_round_medians_ms=statistics.median(medians),
            min_rank0_round_median_ms=min(medians), max_rank0_round_median_ms=max(medians),
            median_of_rank0_round_p95_ms=statistics.median(tails) if tails else None,
            geomean_speedup_vs_golden=math.exp(sum(math.log(r[1]) for r in rows)/len(rows))))
    hot_ratios = []
    hot_logs = list(session.glob('round_*/r*_hot_rank/run.log'))
    hot_logs.extend(session.glob('round_*/r*_hot_rank/t*/attempt_*/run.log'))
    for path in hot_logs:
        for value in re.findall(r'measured_ratios=(\{[^\n]*?\})', path.read_text()):
            hot_ratios.extend(ast.literal_eval(value).values())
    attempts, recovered = Counter(), 0
    for path in session.glob('round_*/**/result.json'):
        result = json.loads(path.read_text())
        if 'attempts' in result:
            recovered += result['status'] == 'RECOVERED_HANG'
        else:
            attempts[result['status']] += 1
    has_hangs = bool(counts['REPRO-HANG'] or attempts['REPRO-HANG'])
    data = dict(
        status='COMPLETE_WITH_HANGS' if status == 'COMPLETE' and has_hangs else status,
        updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        round_counts={k: round_counts[k] for k in ('PASS', 'REPRO-HANG', 'BAD', 'BUDGET-END')},
        case_group_counts={k: counts[k] for k in ('PASS', 'REPRO-HANG', 'BAD')},
        attempt_counts={k: attempts[k] for k in ('PASS', 'REPRO-HANG', 'BAD', 'RUNNING', 'INTERRUPTED')},
        recovered_hang_cases=recovered, has_hangs=has_hangs,
        completed_round_seconds=durations,
        estimated_round_seconds=statistics.median(durations) if durations else None,
        hot_destination_ratio_range=[min(hot_ratios), max(hot_ratios)] if hot_ratios else None,
        performance_scope='NDISP=48, no occupier; per-round rank0 event statistics; random routing only',
        performance=performance)
    temporary = session / '.summary.json.tmp'
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(session / 'summary.json')
    if performance:
        with (session / 'random_performance.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=performance[0].keys())
            writer.writeheader()
            writer.writerows(performance)
    print(json.dumps(data, indent=2))
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--status', choices=('RUNNING', 'COMPLETE', 'FAILED', 'INTERRUPTED'), default='RUNNING')
    args = parser.parse_args()
    summarize(args.session, args.status)
