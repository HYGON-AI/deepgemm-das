# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""W4A8 hang snapshots. DG_HANG_WATCHDOG_S=<positive seconds> enables dumps.

DG_WATCHDOG_DIR selects the output directory (default: log/hang_watchdog).
Device instrumentation is compiled on by default, independently of this sampler.
Reads use the same host-accessible uncached IPC mapping as the FP8 watchdog;
no HIP calls, device copies or GPU synchronization are issued by the thread.
Snapshots are observational, not a deadlock verdict. An outer timeout owns exit.
"""
import collections
import contextlib
import ctypes
import faulthandler
import json
import math
import os
from pathlib import Path
import struct
import threading
import time

SITES = {1: 'entry', 2: 'rank_barrier', 3: 'grid_barrier', 4: 'pull_send_count',
         5: 'L1wait', 6: 'L2wait', 7: 'SiLUwait', 10: 'token_pull',
         20: 'L1_compute', 30: 'L2_compute', 40: 'cleanup/combine', 50: 'finished'}


def decode_records(first, second, layout):
    """Reject torn records; retain per-wave launch numbers rather than assuming
    all CTAs have reached the same launch (including when replaying a graph).
    """
    words = layout['record_words']
    stride = words * 4
    records = []
    unstable = 0
    for slot in range(layout['max_blocks'] * layout['max_warps']):
        offset = slot * stride
        r = struct.unpack_from('<16I', first, offset)
        version = struct.unpack_from('<I', second, offset)[0]
        if r[0] & 1 or r[0] != version:
            unstable += 1
            continue
        block, warp = divmod(slot, layout['max_warps'])
        if not r[1] or not r[2] or block >= r[14] or warp >= r[15]:
            continue
        records.append(dict(block=block, warp=warp, version=r[0], launch=r[1],
                            site=SITES.get(r[2], str(r[2])), site_id=r[2], bm=r[3],
                            a=r[4], b=r[5], c=r[6], wait_ptr=r[8] | r[9] << 32,
                            expected=r[10] | r[11] << 32,
                            clock=r[12] | r[13] << 32, grid=r[14], warps=r[15]))
    return records, unstable


class HangWatchdog:
    def __init__(self, sym_buffer, rank, nr, experts, capacity, topk, period, directory):
        from deepgemm.mega import _C
        if not hasattr(_C, "get_w4a8_watchdog_layout"):
            raise RuntimeError("Rebuild the MegaMoE extension to enable the W4A8 watchdog")
        self.layout = dict(_C.get_w4a8_watchdog_layout(
            sym_buffer.handle.buffer_ptr, nr, experts, capacity, topk))
        # Retain the owner, and always join before the caller destroys its memory.
        self.owner = sym_buffer
        self.signal_ptr = sym_buffer.handle.signal_buffer_ptr
        self.rank, self.nr, self.experts = rank, nr, experts
        self.period = period
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.prefix = f'rank_idx{rank}.pid{os.getpid()}.{time.time_ns()}'
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name='w4a8-watchdog', daemon=True)

    @staticmethod
    def read(ptr, size):
        return ctypes.string_at(ptr, size)

    def snapshot(self):
        d = self.layout
        first = self.read(d['record_ptr'], d['record_bytes'])
        second = self.read(d['record_ptr'], d['record_bytes'])
        records, unstable = decode_records(first, second, d)
        prefix = self.read(d['workspace_ptr'], d['prefix_bytes'])
        npb, epr = d['pool_blocks'], self.experts // self.nr

        def values(fmt, offset, count):
            return struct.unpack_from(f'<{count}{fmt}', prefix, offset)

        send = values('Q', d['send_offset'], self.experts)
        recv = values('Q', d['recv_offset'], self.experts)
        sums = values('Q', d['sum_offset'], epr)
        l1 = values('I', d['l1_offset'], npb)
        l2 = values('Q', d['l2_offset'], npb)
        quant = values('i', d['quant_offset'], npb)
        signals = struct.unpack(f'<{self.nr * 4}i', self.read(self.signal_ptr, self.nr * 16))
        tickets = struct.unpack('<4I', self.read(d['ticket_ptr'], 16))
        # Only dereference validated local workspace addresses. Never follow an
        # arbitrary pointer from a racing or malformed record.
        begin, end = d['workspace_ptr'], d['workspace_ptr'] + d['prefix_bytes']
        for r in records:
            if r['site_id'] in (3, 5, 6, 7):
                size = 8 if r['site_id'] == 6 else 4
                ptr = r['wait_ptr']
                if begin <= ptr and ptr + size <= end:
                    r['observed'] = int.from_bytes(self.read(ptr, size), 'little')
            r['wait_ptr'] = hex(r['wait_ptr'])
        return dict(rank=self.rank, time_ns=time.time_ns(), pool_blocks=npb,
                    note='Independent live reads; per-wave launch counters may differ. '
                         'Records in unused slots can belong to earlier launches.',
                    grid_sync=[dict(count=v & 0xffff, epoch=v >> 16)
                               for v in values('I', 0, 3)],
                    send_count=list(send), recv_count=list(recv), recv_sum=list(sums),
                    recv_per_src=[sum(v & 0xffffffff for v in recv[r*epr:(r+1)*epr])
                                  for r in range(self.nr)],
                    signals=[signals[t*self.nr:(t+1)*self.nr] for t in range(4)],
                    l1_nonzero=sum(v != 0 for v in l1),
                    l2_mask_hist=dict(collections.Counter(l2)),
                    quant_hist=dict(collections.Counter(quant)),
                    tickets=dict(l2=tickets[0], l1=tickets[2]),
                    phase_hist=dict(collections.Counter(r['site'] for r in records)),
                    unstable_records=unstable, records=records)

    def _run(self):
        i = 0
        while not self.stop_event.wait(self.period):
            base = self.directory / f'{self.prefix}.{i}'
            i += 1
            try:
                with open(str(base) + '.stack.txt', 'w') as f:
                    faulthandler.dump_traceback(f, all_threads=True)
                data = self.snapshot()
                Path(str(base) + '.json').write_text(json.dumps(data, indent=2) + '\n')
            except Exception as exc:
                Path(str(base) + '.err.txt').write_text(repr(exc) + '\n')

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        self.thread.join()


@contextlib.contextmanager
def hang_watchdog(sym_buffer, rank, nr, experts, capacity, topk):
    value = os.environ.get('DG_HANG_WATCHDOG_S', '').strip()
    if not value:
        yield None
        return
    period = float(value)
    if not math.isfinite(period) or period <= 0:
        raise ValueError('DG_HANG_WATCHDOG_S must be finite and > 0')
    directory = os.environ.get('DG_WATCHDOG_DIR') or Path(__file__).resolve().parents[1] / 'log/hang_watchdog'
    watchdog = HangWatchdog(sym_buffer, rank, nr, experts, capacity, topk, period, directory)
    watchdog.start()
    try:
        yield watchdog
    finally:
        watchdog.close()
