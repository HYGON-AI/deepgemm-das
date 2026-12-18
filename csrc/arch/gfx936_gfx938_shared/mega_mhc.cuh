// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的 gfx936/gfx938 共用实现入口。
// Python 接口在 deepgemm/mega_mhc.py。host 契约和 workspace 在 mega_mhc_dispatch.cu。
// 计算分为 main + reduce 两个 launch。本文件只按依赖顺序汇入私有头。
//
// 两个架构的 TU 会链接进同一个 deepgemm.op。
// 共享头里的 kernel 与 launch 入口都取 TU 内链接。
// 这样每个架构只发起本 TU 的 host stub。
// M16 与 M1/H64 只在 gfx936 实例化。BW1101 M16 只在 gfx938 实例化。
#pragma once

#include "mega_mhc/mega_mhc_common.cuh"
#include "mega_mhc/mega_mhc_intrinsics.cuh"
#include "mega_mhc/mega_mhc_math.cuh"
#include "mega_mhc/mega_mhc_pack_fn.cuh"
#include "mega_mhc/mega_mhc_epilogue.cuh"
#include "mega_mhc/mega_mhc_main.cuh"
#include "mega_mhc/mega_mhc_main_m16.cuh"
#include "mega_mhc/mega_mhc_launch.cuh"
