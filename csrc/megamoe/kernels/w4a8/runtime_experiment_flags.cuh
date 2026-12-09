// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Standalone builds default to baseline; setup.py supplies the production
// profile (runtime=17, scheduler=1) with explicit build-time overrides.
#ifndef DG_W4A8_RUNTIME_OPT
#define DG_W4A8_RUNTIME_OPT 0
#endif
#ifndef DG_W4A8_SCHED_OPT
#define DG_W4A8_SCHED_OPT 0
#endif
// Runtime bits: 1 scatter2, 2 pull2, 4 omit unused route-weight copy,
// 8 NG3 full-M epilogue, 16 L1 cross-K B lookahead, 32 paired INT4 shifts,
// 64 topk chunk prefetch.
