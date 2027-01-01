# MegaMoE AutoTune 框架文档

MegaMoE AutoTune 是面向 MegaMoE 的**离线自动调优 + 在线零开销查表分发**框架：

- **离线阶段**：在多卡上对 C++ 注册表中的候选内核执行静态裁剪、精度门禁、冷/热 L2 计时与运行期参数坐标下降，聚合产出多级 JSON 配置表与阶段切换策略（`init_policy`）。
- **在线阶段**：`SymmBuffer` 初始化时一次性加载配置表至内存，前向热路径仅做 O(1)/二分查表；未命中、表损坏或无合法候选时安全回退到同布局 C++ 默认启发式，对未接入精度零影响。

| 章节 | 适用读者 | 跳转 |
| :--- | :--- | :--- |
| 一、架构总览与核心机制 | 所有开发者 | [#architecture](#architecture) |
| 二、快速上手（4 步标准流程） | 调优执行者 | [#quickstart](#quickstart) |
| 三、命令、环境变量与回归测试速查 | 日常使用 / 排障 | [#cli](#cli) |
| 四、新精度 / 新内核接入指南 | 算子接入开发者 | [#adaptation](#adaptation) |
| 五、实现标准与防模板爆炸规范 | **代码评审 / Agent 必读** | [#standard](#standard) |
| 六、常见问题与排障（FAQ） | 排障 | [#faq](#faq) |

---

<a id="architecture"></a>
## 一、架构总览与核心机制

### 1.1 端到端数据流

```text
┌───────────────────────────── C++ 候选核注册表 ─────────────────────────────┐
│  make_kernel_meta<Contract, Problem, Tile>()  → 唯一 KernelID + 64位 SpecHash │
│  query_hw_attrs / supports_runtime / suggest_launch_axes / launch           │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ _C.list_mega_moe_kernels(...)
                                ▼
                       ┌────────────────┐
                       │   driver.py    │  GPU 空闲检查、统一用例展开、逐 case 子进程
                       │  (总入口/守护)  │  隔离、心跳看门狗、断点续跑、自动聚合
                       └───────┬────────┘
                               │ 每个 case 拉起多卡 worker
                               ▼
                       ┌────────────────┐
                       │ worker_bench.py │  L0 静态裁剪 → 精度门禁 → L1 快速筛选
                       │  (多卡测速)     │  → 正式计时 → Stage 2 坐标下降
                       └───────┬────────┘
                               │ raw_results.csv + raw_results.meta.json
                               ▼
                       ┌──────────────────┐
                       │aggregate_configs │  动态基准对比、偏斜/退化门禁、滞回平滑、
                       │  (聚合/发布)      │  Exact/Shape/DEFAULT/init_policy 原子写
                       └───────┬──────────┘
                               │ JSON 配置表 (+ codegen_aot_whitelist.py 发版裁剪)
                               ▼
┌─────────────────────────── 在线推理（Python + C++） ───────────────────────┐
│ MegaMoeDispatcher（SymmBuffer 初始化时加载一次）                             │
│   查表 → primary → fallbacks 链 → MoeTactic(kernel_handle, LaunchConfig)    │
│   未命中 / 表损坏 / 无合法候选 → kernel_handle=-1 → C++ 默认启发式            │
└────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 当前接入状态与单一阈值源

| 路径 | 状态 | 适用范围与运行期搜索轴 |
| :--- | :--- | :--- |
| **WFP4A8 Push Decode** | 已接入 | `decode_phased`，`gfx938`，`capacity ≤ 512`，V4.1 / V4.2 特化 + 对齐形状 Generic 兜底。<br>运行期轴：`split_k_threshold`（BM16、L1BN512、c≤2）、`fused_preprocess`（`T ≤ 64`）、`enable_ragg`（编译期门控 `BM ≥ 64` 且 `T ≥ 16`，复用 `split_k_threshold` 参数位）。 |
| **WFP4A8 Prefill** | 已接入 | `wfp4a8_prefill`，BM64 / Packed8 / `l1_ngroup=1` / FP8、INT8、BF16 回传，按容量和回传格式隔离 Exact 表。<br>运行期轴：`num_dispatch_ctas`、成对的 `(prepull_experts, pull_ctas)`。 |
| **WFP4A8 统一调优** | 已接入 | `buffer_layout: auto` 一次覆盖 `T=1..8192`，自动展开 Decode/Prefill 子用例并在重叠 Token 上生成 `init_policy_CU<cu>.json`（当前 V4.1/V4.2 切换点：`T≤128` 走 Decode，`T≥256` 走 Prefill）。 |
| **FP8 / INT8 / W4A8** | 未接入 | 沿用原有路径，完全不受影响。 |

> **单一阈值源**：全局阈值集中在 `deepgemm/mega/tune/policy.py`（`WFP4A8_DECODE_MAX_TOKENS = 512`、`WFP4A8_FUSED_PREPROCESS_MAX_TOKENS = 64`）。调整 `fused_preprocess` 上限时需同步更新 `csrc/megamoe/inst/inst_wfp4a8_decode.cu` 中的 `num_tokens <= 64` 守卫。

### 1.3 核心契约、命名与配置表层级

- **布局契约 (`InitContract`)**：由 `(quant_mode, weight_layout, buffer_layout, transport, scale_mode)` 唯一确定。`resolve_init_contract(...)` 结合 `init_policy_CU<cu>.json` 自动决定阶段与布局；权重打包后经 `stamp_weight_layout` 打标、前向经 `verify_weight_layout` 校验，防止错配。
- **唯一核名 (`KernelID` & `SpecHash`)**：由 C++ `make_kernel_meta<Contract, Problem, Tile>()` 自动生成（如 `wfp4a8_decode.m64k128_n512x512_w8_s2_c2` + 64 位 `spec_hash`），Python 白名单代码生成（`codegen_aot_whitelist.py`）与 C++ 共用同一套编码规则并由单测强制一致，**禁止手写核名**。
- **配置表层级与查表口径**（`schema_version: 2`，位于 `deepgemm/mega/configs/<arch>/<quant>/<transport>/<wlayout>/<blayout>/`）：

| 层级 | 文件名模式 | 分桶键与匹配策略 |
| :--- | :--- | :--- |
| **Exact** | `E{e}_EP{ep}_TK{tk}_H{h}_IH{ih}_CU{cu}.json`（Prefill 附 `_CAP{cap}`） | Decode：按 `epe = T × TopK × EP / E` 升序 `bisect_left`；<br>Prefill：仅 Exact 层，按本地实际行数 `T` 向上匹配，超过末桶回退 C++ 默认，额外校验 `capacity / input_bucket / return_format / l1_ngroup`。 |
| **Shape** | `TK{tk}_H{h}_IH{ih}_CU{cu}.json` | 同形状跨 EP 共享（Decode/通用）。 |
| **Default** | `DEFAULT_CU{cu}.json` | 同布局兜底（Decode/通用）。 |
| **Init Policy** | `init_policy_CU<cu>.json` / `init_policy.json` | 跨布局（Decode vs Prefill）切换规则，按 `max_tokens_per_rank` 匹配。 |

### 1.4 离线搜索、聚合门禁与运行期安全

| 阶段 | 核心机制与默认阈值 |
| :--- | :--- |
| **搜索与计时**（`worker_bench.py`） | 1. **L0 静态裁剪**：按 `num_regs / spill_bytes / max_occ_per_cu` 剔除 `spill > 128 B`（存在零 spill 同调度候选时）及 epe-BM 明显不匹配的核（`--no-prune` 可关闭启发式，仍保留全 rank CTA 驻留检查）。<br>2. **精度门禁**：均衡输入逐 rank 校验有限值、`cos_sim ≥ 0.999`、`rel_l2 ≤ 0.03`（跨 rank 取最差）。<br>3. **L1 快速筛选**：候选 > 5 时先 warm 粗测，保留基准、`≤ 1.15× best` 及 top-4。<br>4. **正式计时**：均衡 + 热点偏斜（`skew_hot_expert`）双路由，默认冷 L2（每 iter 前 flush 256 MiB）、逐 iter barrier、跨 rank 取 MAX 后取中位数；综合分 `0.6 × bal + 0.4 × skew`，记录 `bal_cv / skew_cv / includes_preprocess`。<br>5. **Stage 2 坐标下降**：对前 `--stage2-topk 2` 个编译核，按 C++ `suggest_launch_axes` 逐轴搜索（均过精度门禁）。<br>6. **空 rank 检查**：`--check-rank-imbalance` 验证“末卡 0 token”无挂起、无 NaN/Inf（`fused_preprocess=1` 时自动传 `inputs`）。 |
| **聚合门禁**（`aggregate_configs.py`） | - **动态基准**：每档必须有本轮 `__cpp_heuristic__` 成绩，缺失则回退 C++ 默认。<br>- **热点防退化**：`med_skew > 1.03 × base_skew` 拒绝（`--skew-guard-ratio`）。<br>- **保守替换**：主选与 fallback 退化均 `≤ 0.5%`（`--max-regression`）。<br>- **滞回平滑**：相邻 epe 档收益 `< 1.5%`（`--min-gain`）不切核。<br>- **口径对齐与噪声标注**：跨布局拐点跳过 `includes_preprocess` 不一致的点；`max(bal_cv, skew_cv) > 0.05` 在报告标注 `(NOISY cv=...)`。<br>- **安全发布**：所有 JSON/报告经临时文件 + `fsync` + `os.replace` 原子写入；`--only-cases` 默认开启 `partial_run`，不覆盖共享 `DEFAULT_CU*` 与 `init_policy_CU*`。 |
| **运行期守护**（`driver.py` / `dispatcher.py`） | - **空闲门控（失败关闭）**：`hy-smi`/`rocm-smi` 双采样校验利用率 `≤ 5%`、显存 `≤ 2048 MiB`（`--max-idle-vram-mib`），采样失败或缺卡直接报错。<br>- **子进程看门狗**：逐 case 子进程隔离 + 心跳超时强杀进程组（启动 300s / 单候选 60s），仅有效候选超时记 `TIMEOUT_HANG` 并最多重试 8 次。<br>- **续跑溯源与防污染**：`raw_results.meta.json` 校验构建/硬件/参数一致性；启动前拦截 `DG_MEGA_TACTIC`、`DG_MEGA_CONFIG` 及 Prefill 手工 `W4A8_*` 覆盖。 |

---

<a id="quickstart"></a>
## 二、快速上手（4 步标准调优）

### 第 1 步：编译候选核（`tune_full`）

```bash
# 完整调优编译
DG_MEGA_BUILD_MODE=tune_full python3 setup.py build_ext --inplace

# 仅编译 WFP4A8（推荐日常开发，跳过 FP8/INT8/W4A8 以大幅缩短编译时间）
DG_BUILD_ONLY_MEGAMOE=1 DG_MEGA_BUILD_LL=0 DG_MEGA_SKIP_LL=1 \
DG_MEGA_BUILD_HT=0 DG_MEGA_SKIP_HT=1 DG_MEGA_BUILD_INT8=0 DG_MEGA_SKIP_INT8=1 \
DG_MEGA_BUILD_DECODE=0 DG_MEGA_SKIP_DECODE=1 DG_MEGA_BUILD_W4A8=0 \
DG_MEGA_BUILD_W4A8_MLS=0 DG_MEGA_BUILD_WFP4A8=1 \
DG_MEGA_BUILD_MODE=tune_full PYTORCH_ROCM_ARCH=gfx938 \
python3 setup.py build_ext --inplace
```

### 第 2 步：运行多卡调优

推荐使用统一用例（`wfp4a8_unified_cases.yml`，`buffer_layout: auto` 自动展开 `__decode` 与 `__prefill_cap*` 子用例，一次覆盖 `T=1..15` 及 `16..8192` 二次幂）：

```bash
out=$(mktemp -d /tmp/mega_tune.XXXXXXXX)

python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_unified_cases.yml \
  --output-dir "$out" --config-root "$out/configs" \
  --cache-mode cold --warmup 5 --iters 20 --repeats 5 \
  --check-rank-imbalance --wait-gpu-idle
```

- 单独调 Decode 或 Prefill 可改用 `cases/wfp4a8_decode_cases.yml` 或 `cases/wfp4a8_prefill_cases.yml`（可配合 `--only-cases`）。
- 运行 Prefill 前请核对[权重打包、回传格式与配置兼容性](#prefill)。

### 第 3 步：核验报告与查表结果

1. 检查 `$out/tune_report.md`：确认无 `INVALID_ACC` / `missing_baseline` / 异常 `NOISY`，再将 `$out/configs/` 同步到 `deepgemm/mega/configs/`（或直接指向正式 `--config-root` 执行 `--emit-only`）。
2. 使用 `inspect` 验证离线配置表加载与选核结果：

```bash
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --shape 6,5120,2304 --experts 384 --ep 8 \
  --tokens 1,4,16,32,64,128,256,512,1024,2048,4096,8192
```

### 第 4 步：发版精简编译与部署约束

```bash
# 仅编译配置表引用核 + BUILTIN_SAFE_FALLBACK_IDS 兜底核
DG_MEGA_BUILD_MODE=release_pruned python3 setup.py build_ext --inplace
```

部署约束：同一 EP 组须使用一致的 buffer 容量与调用顺序（空 rank 也须参与）；同一 buffer 的 preprocess / forward / graph replay 须在同一 stream 顺序执行或显式加 event；Push 路径按每专家最多 `EP × capacity` 预分配 IPC（E384/H5120/IH2304 下 EP8 约 `496 MiB/rank @ cap256`、`992 MiB/rank @ cap512`）。

---

<a id="cli"></a>
<a id="prefill"></a>
### WFP4A8 Prefill 调优

用 [统一用例](cases/wfp4a8_unified_cases.yml) 比较 Decode 和 Prefill。在两者都支持的档位，自动选路遵循统一离线调优生成的阶段策略。创建 SymmBuffer 时按对齐容量选择阶段，每次前向按实际输入行数 T 在该阶段内选核。

原 CU72 Prefill 表中的 `b512_fp8`、`b1024_fp8` 和 `b8192_fp8` 对应旧实例。原始文件保留为 `.json.retired`，不会参与 AOT 裁剪、打包或选核。该设备重新调优前，Prefill 使用原生默认实例。更新时请在目标设备上用新扩展重新生成并回放，不能直接替换旧表中的实例名。

用 [Prefill 专用用例](cases/wfp4a8_prefill_cases.yml) 分别调优三种回传格式。专用任务固定 `wfp4a8_decode=False`，仅生成按容量隔离的 Prefill 表。默认 FP8。可通过 YAML 顶层或单个 case 的 `return_format` 选择格式，命令行 `--combine-dtype` 优先。统一和 Decode 任务都不接受该覆盖项。每次更换格式或拓扑时使用独立的输出目录，重新生成配置时保持同样的选项。

```bash
# 在目标设备检查 V4.1 EP8 容量为 1024 时的候选和实际调度参数
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --buffer-layout wfp4a8_prefill --shape 6,5120,2304 \
  --experts 384 --ep 8 --capacity 1024 --tokens 256,1024

# 单独测 V4.1 EP8、CAP1024 的 INT8 回传
out=$(mktemp -d)
python3 op_test/mega_tune/driver.py \
  --cases op_test/mega_tune/cases/wfp4a8_prefill_cases.yml \
  --combine-dtype int8 \
  --only-cases v41_ep8_cap1024 --output-dir "$out" --config-root "$out/configs" \
  --cache-mode cold --warmup 5 --iters 20 --repeats 5 --check-rank-imbalance

# 在 64 CU 设备回放本次生成的表，检查实际加载路径及候选来源
table="$out/configs/gfx938/wfp4a8/ipc/hipc_n32_tile256_bf8/wfp4a8_prefill/E384_EP8_TK6_H5120_IH2304_CAP1024_CU64_int8.json"
test -f "$table" && DG_MEGA_CONFIG="$table" python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --buffer-layout wfp4a8_prefill --shape 6,5120,2304 \
  --experts 384 --ep 8 --capacity 1024 --tokens 1024 --combine-dtype int8
```

- YAML 每个 case 可指定 `capacity`，省略时取最大 T。向上对齐至 64 后校验所有 T。每个容量用不同的 case 名。`raw_results.meta.json` 记录各 case 的容量、输入布局、回传格式、已编译候选和空 rank 检查选项。Prefill 预处理统一写入 K8。共享 CSV 的 `input_bucket` 仅标记初始化时的首选调度，1024 对应常规调度（ID 保留 `matrix`），8192 对应 L2 与 Combine 重叠（`overlap`）。同一回传格式下，各模型已注册的调度共同参与选优。GEMM 按实际有效行数选择分块。旧 `m80` 表需要重新调优。
- V4.2 EP8 特化固定使用 NG1，允许不设置 `W4A8_L1_NGROUP` 或显式设为 1。命中特化时设置 NG4 会报错。
- WFP4A8 Prefill Generic 默认使用 NG1（每 256 列一组），与实际 token 数无关。可用 `W4A8_L1_NGROUP` 显式指定 1 至 4，要求 IH 能被 `256 × NGROUP` 整除。
- 传入原始 FP4 编码和通道级 FP32 缩放因子，在初始化时调用 `transform_weights_for_mega_moe(..., mode="wfp4a8", tile256=True)` 生成 Packed8 权重。默认只分配原始权重。显存允许时，可传入 `wfp4a8_prefill_cache=True`，额外常驻一个等大的权重平面，保存后四个 wave 使用的预展开 BF8 片段。V4.2 EP8、V4.1 EP8、V4.1 EP4 每层每卡分别增加 576、810、1620 MiB，不含转换时的临时空间。
- 若当前形状有可用的缓存实例，离线调优在计时前打包双平面权重。普通实例读平面 0，ID 中带 `_cache_` 的实例在大分块上同时使用平面 1。V4.2 EP8 支持 FP8 缓存实例，V4.1 支持 FP8、INT8。BF16 始终读取原始权重。`--cache-mode` 只控制计时前的硬件缓存状态。
- 运行时同一 SymmBuffer 可以服务不同层。Dispatcher 按本次权重选择同一桶内的合法候选，单平面跳过缓存实例，双平面可以使用两类实例。显式指定缓存实例须传入双平面权重。没有合法表项时，C++ 对已打包双平面且 T ≥ 2048 的特化优先查找缓存实例，其他情况使用原始权重。旧的单平面表仍会选择普通实例，如需比较两种读取方式请重新调优。
- Runner 固定 NG1，使用 Prefill CI 的分组 FP8 参考。先在均衡输入上逐 rank 校验有限值、余弦 ≥ 0.999 和相对 L2 ≤ 0.03。再对均衡与热点两种路由计时，分数为 0.6 × 均衡中位数 + 0.4 × 热点中位数。快速筛选、Stage 1 和 Stage 2 的 Graph 均捕获一次预处理和一次前向，包含 Prepare、通信、GEMM 与 Combine。C++ 默认与候选使用相同口径。权重打包、Graph 捕获和冷缓存清理不计时。成功行必须有 `includes_preprocess=1`。请用新目录调优，旧成绩不能用于续调或重新聚合。`--check-rank-imbalance` 在写入 OK 之前检查每个候选在含空 rank 的输入上有无 NaN 或 Inf，失败与超时的候选不参与选优。
- Stage 2 搜索 `num_dispatch_ctas` 以及成对的 `prepull_experts`、`pull_ctas`。省略该对参数使用本档默认值，0/0 关闭预拉取。运行前清除 `W4A8_GRID`、`W4A8_NDISP`、`W4A8_WFP4A8_W8`、`W4A8_L1_PREPULL_EXPERTS` 和 `W4A8_L1_PULL_SMS` 等手动覆盖。
- 配置按容量、拓扑、CU 与回传格式隔离。FP8 沿用 `_CU64.json`，INT8 和 BF16 分别以 `_CU64_int8.json` 和 `_CU64_bf16.json` 结尾。在同一容量内按本地实际行数 T 向上查找首个不小于 T 的桶。例如表中相邻桶为 3584 和 4096 时，3721 复用 4096 的配置，实际仍处理 3721 行。未指定的启动参数由 C++ 按实际 T 补齐。零行、超过末桶、元数据不匹配、显式回退或该桶无合法候选时走同阶段 C++ 默认，不跨桶搜索。建议将容量本身列入调优点。发布前另测含预处理的完整前向并核对各 rank 的派发。

## 三、常用命令、环境变量与回归测试速查

### 3.1 `inspect` / `driver.py` / `aggregate_configs.py`

```bash
# 不探测 GPU 离线查看（跳过硬件属性查询）
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --arch gfx938 --num-cus 72 --shape 6,5120,2304 --experts 384 --ep 8 --no-hw-query

# 查看 WFP4A8 Prefill 指定容量的候选与调度
python3 -m deepgemm.mega.tune inspect \
  --mode wfp4a8 --buffer-layout wfp4a8_prefill --shape 6,5120,2304 --experts 384 --ep 8 \
  --capacity 1024 --tokens 256,1024

# 独立聚合已有 CSV（仅合并部分用例加 --partial-run，容忍坏行加 --skip-bad-rows）
python3 op_test/mega_tune/aggregate_configs.py \
  --input-csv /tmp/mega_tune_out/raw_results.csv \
  --config-root deepgemm/mega/configs --report-md /tmp/mega_tune_report.md
```

`driver.py` 常用开关：

| 参数 | 作用 |
| :--- | :--- |
| `--cases` / `--output-dir` / `--config-root` | 用例 YAML（必填）/ CSV 与报告目录 / JSON 配置输出根目录 |
| `--only-cases a,b` | 仅跑指定用例（支持写原始名匹配子用例）；默认 `partial_run` 不覆盖共享表 |
| `--cache-mode cold\|warm` / `--warmup` / `--iters` / `--repeats` | 计时口径（默认 `cold`，`5 / 20 / 5`） |
| `--check-rank-imbalance` / `--adaptive-anchors` / `--gemm-only` / `--no-prune` | 空 rank 检查 / log 锚点加速 / 跳过 Stage 2 / 关闭启发式裁剪 |
| `--resume` / `--force-resume` / `--emit-only` / `--skip-aggregate` | 断点续跑（核对 `.meta.json`）/ 仅重聚合 / 仅测速 |
| `--wait-gpu-idle` / `--skip-idle-check` / `--max-idle-vram-mib 2048` | 空闲守卫控制（`≤0` 关闭显存判断） |
| `--allow-partial-shared-overwrite` / `--allow-missing-baseline` | 放宽保护门禁（**不建议用于正式发布**） |

**多机调优（`torchrun` + HIP Fabric）**：`worker_bench.py` 自动识别 `RANK`/`WORLD_SIZE`，多机可直接用 `torchrun ... op_test/mega_tune/worker_bench.py --transport fabric ...` 产出 CSV 后再运行 `aggregate_configs.py`（多机不经 `driver.py` 看门狗，需自行确保环境独占）。

### 3.2 线上排障环境变量

| 环境变量 | 用途 | 示例 |
| :--- | :--- | :--- |
| `DG_MEGA_LOG_TACTIC=1` | 打印加载的配置表与各档位首次命中的核 | `DG_MEGA_LOG_TACTIC=1 python3 ...` |
| `DG_MEGA_TACTIC` | 调试期强制选核（全名 / JSON / 通配符 + `:k=v`） | `DG_MEGA_TACTIC="*m64k128_n512x512_w8_s2_c2:enable_ragg=1"` |
| `DG_MEGA_CONFIG` | 指定单个外部 JSON 替代默认目录查找 | `DG_MEGA_CONFIG=/tmp/my.json` |
| `DG_MEGA_WFP4A8_DECODE` | 强制 WFP4A8 阶段：`1` Decode / `0` Prefill / `auto` | `DG_MEGA_WFP4A8_DECODE=0 python3 ...` |
| `W4A8_L1_NGROUP` | WFP4A8 Prefill 特化固定为 1，Generic 默认 1，允许显式指定 1 至 4 | `W4A8_L1_NGROUP=1 python3 ...` |

> 离线调优前请取消 `DG_MEGA_TACTIC`、`DG_MEGA_CONFIG` 及手工 `W4A8_*` 覆盖，否则 `worker_bench.py` 会主动报错拦截。

<a id="regression-tests"></a>
### 3.3 框架回归测试

```bash
# 1. C++ 命名与 64 位 SpecHash 双向唯一性测试（纯 CPU）
g++ -std=c++17 -O2 -DDG_MEGA_STANDALONE_TEST -Icsrc/megamoe \
  csrc/megamoe/core/mega_moe_registry.cpp \
  op_test/mega_tune/tests/test_kernel_descriptor_bijection.cpp \
  -o /tmp/test_megamoe_kernel_descriptor && /tmp/test_megamoe_kernel_descriptor

# 2. Python 框架测试（查表、回退、聚合、续跑、白名单、C++/Python launch 校验一致性）
pytest op_test/mega_tune/tests/test_tune_framework.py -q
```

---

<a id="adaptation"></a>
## 四、新精度 / 新内核接入指南

接入只需改动 **4 处**，**无需修改现有设备端 `.cuh` 算子代码**；未完成接入前老路径完全不受影响。

### 步骤 1：C++ 侧登记候选核

1. **定义契约与分块**：在 `csrc/megamoe/core/mega_moe_contract.h` 复用或新增 `QuantContract`、`ProblemSpec<TopK, Hidden, IH>` 与 `TileSpec`。
2. **编写薄 Wrapper 与 4 个回调**（参考 `csrc/megamoe/inst/inst_wfp4a8_decode.cu` / `inst_wfp4a8_prefill.cu`）：
   - `query_hw_attrs`（必填，依赖容量时用 `*_with_capacity`）：返回寄存器、spill、最大驻留块数及默认 grid；
   - `supports_runtime`（建议必填）：校验运行期参数合法性，规则须与 Python `dispatcher` 一致；
   - `suggest_launch_axes`（可选）：返回运行期搜索轴（无则 `nullptr`）；
   - `launch`（必填）：执行 `kernel<<<...>>>(...)`。
3. **显式登记并接入注册表与 `setup.py`**：

```cpp
template <typename Problem, typename Tile>
void register_one_tile(KernelRegistry& reg) {
    if constexpr (aot_kernel_enabled(
                      Tile::kSpecHash, Problem::kTopK, Problem::kHidden, Problem::kIH)) {
        using Wrapper = MyKernelWrapper<Problem, Tile>;
        auto meta = make_kernel_meta<MyContract, Problem, Tile>(kCuMaskAny);
        meta.query_hw_attrs      = &Wrapper::query_hw_attrs;
        meta.suggest_launch_axes = nullptr;  // 或 &Wrapper::suggest_launch_axes
        meta.supports_runtime    = &Wrapper::supports_runtime;
        meta.launch              = &Wrapper::launch;
        reg.register_kernel(std::move(meta));
    }
}
```

在 `csrc/megamoe/core/mega_moe_registry.cpp` 注册初始化、在 C++ 启动入口支持可选 `(kernel_handle, launch_config)`（`-1` 走原有默认逻辑），并将新 `.cu` 加入 `setup.py` 的 `mega_sources`。

### 步骤 2：Python 侧接入查表器

1. 在 `deepgemm/mega/tune/policy.py` 声明布局/阈值常量，并在 `deepgemm/mega/mega_moe.py` 权重打包后调用 `stamp_weight_layout`。
2. 在 `SymmBuffer.__init__` 中初始化一次 `MegaMoeDispatcher`（传入 `_C.list_mega_moe_kernels(...)` 与 `_C.build_mega_moe_launch_config`）。
3. 在 `deepgemm/mega/tune/dispatcher.py` 的 `_launch_is_supported` / `_prefill_launch_is_supported` 同步 C++ 合法性规则，并在 `deepgemm/mega/tune/__main__.py` 的 `_DEFAULT_CONTRACTS` 补充 `inspect` 映射。
4. 在 Forward 入口按优先级选核：**环境变量覆盖 > 显式 `tactic`（离线调优） > 查配置表 > C++ 默认**，并调用 `verify_weight_layout`。

### 步骤 3：离线 Runner 与场景 YAML

1. 在 `op_test/mega_tune/runners.py` 继承 `MegaMoeRunner` 并注册至 `RUNNER_TYPES`（实现 `contract_meta`、`build_symm_buffer`、`alloc_and_pack_weights`、`compute_reference`、`preprocess`、`launch`）。
   - `compute_reference` 须为纯 PyTorch + `torch.distributed` 实现，**不依赖 `deep_ep`/`rocshmem`**；
   - 若支持 `fused_preprocess=1`，`launch` 未收到 `inputs` 时必须显式抛 `ValueError`（失败关闭）。
2. 在 `op_test/mega_tune/cases/` 添加场景 YAML（参考 `wfp4a8_unified_cases.yml`）。多布局结果写入同一 CSV 即可由聚合器自动计算 `init_policy`。

### 步骤 4：白名单保护与自测

1. 将 C++ 默认兜底核名加入 `csrc/megamoe/codegen_aot_whitelist.py` 的 `BUILTIN_SAFE_FALLBACK_IDS`。
2. 如有新命名/枚举或新 launch 字段，同步更新 `codegen_aot_whitelist.py`、`test_kernel_descriptor_bijection.cpp` 与 `test_tune_framework.py`。
3. 依次验证：老精度测试无回归 → [3.3 节回归测试](#regression-tests)全绿 → `inspect` 正常 → `tune_full` 与 `release_pruned` 两种模式编译均通过。

---

<a id="standard"></a>
## 五、实现标准与防模板爆炸规范（Agent 必读）

本节对修改 `csrc/megamoe/`、`deepgemm/mega/tune/`、`op_test/mega_tune/` 具有强制约束：**MUST**（强制）、**SHOULD**（默认遵守，例外须说明原因）、**MUST NOT**（禁止）。所有人工评审与 Agent 自动改动均须逐条对照执行。

### 5.1 必要模块、职责边界与单向依赖

| 模块 | 必须负责 | 禁止 |
| :--- | :--- | :--- |
| `core/mega_moe_contract.h` | Layer 0 枚举、`QuantContract`/`ProblemSpec`/`TileSpec`/`KernelDescriptor`、`spec_hash`、`kernel_id` 编解码 | HIP 运行时调用、核实现、I/O |
| `core/mega_moe_args.h` | POD 参数 `MegaMoeTensorArgs`、`LaunchConfig`、`ExtraLaunchConfig`、`LaunchAxis` | 选核/查表/搜索逻辑 |
| `core/mega_moe_registry.{h,cpp}` | 登记、按契约/形状/CU 查询、按 hash 解析、热路径 O(1) 启动 | 精度策略、热路径字符串解析 |
| `core/mega_moe_aot.h` + `codegen_aot_whitelist.py` | 同一套命名/哈希协议、编译期裁剪白名单与 `BUILTIN_SAFE_FALLBACK_IDS` | 两套命名规则、手写核名 |
| `inst/inst_<route>.cu` | 薄 Wrapper、4 回调、`aot_kernel_enabled` 守卫下的显式实例化 | 设备端主循环（放 `kernels/`）、绕过守卫实例化 |
| `kernels/<route>/` | 设备端算子，仅消费编译期常量与运行期 POD 参数 | 感知注册表、dispatcher、配置表 |
| `deepgemm/mega/tune/policy.py` | 阈值常量、`resolve_init_contract`、权重布局标签 | 测速、搜索、聚合 |
| `deepgemm/mega/tune/dispatcher.py` | 初始化读表、内存二分查表、`primary→fallbacks`、launch 校验 | 热路径磁盘 I/O、写配置表 |
| `deepgemm/mega/tune/__main__.py` | `inspect` 只读诊断 | 任何写操作 |
| `op_test/mega_tune/{runners,driver,worker_bench,aggregate_configs}.py` | 按序分工：算子适配 / 监督守护 / 多卡测速写 CSV / 聚合原子写 JSON 与报告 | 越界写产物（如 worker 写 JSON、aggregator 跑 GPU） |
| `deepgemm/mega/configs/` | **纯生成产物**：聚合器输出的 `schema_version: 2` JSON | 手工编辑或绕过聚合器写入 |
| `op_test/mega_tune/tests/` | 双向哈希、查表、聚合、白名单、launch 一致性单测 | 依赖真实多卡或线上权重才能跑的 CI 单测 |

- **单向依赖**：`contract/args ← registry ← inst/kernels`，`policy ← dispatcher ← mega_moe`；`op_test` 可依赖运行时，但运行时与 C++ **MUST NOT** 反向依赖 `op_test`。
- **单一事实源**：阈值仅定义在 `policy.py`（及对应 C++ 守卫）；核名与 `spec_hash` 仅由 `KernelDescriptor` 生成；候选列表仅在 C++ 注册表维护；launch 合法性以 C++ `supports_runtime` 为准且 Python 校验经单测强一致。

### 5.2 代码规范（借鉴 CUTLASS 编译期/运行期分层）

- **分层原则**：`QuantContract`/`ProblemSpec`/`TileSpec` 对应 CUTLASS 的 shape/traits（仅 `static constexpr` 与 `static_assert`）；Wrapper 仅做参数检查、属性查询与 `<<<>>>` 启动；`KernelRegistry` 是**唯一**类型擦除层。
- **参数归属**：改变 LDS、寄存器占用、同步结构或指令路径的参数归编译期 `Tile`/`Problem`/trait；仅改变 grid、pull/split 阈值、融合或 ragg 开关等启动策略的参数一律放 `LaunchConfig`/`ExtraLaunchConfig`（`std::variant`）。
- **命名与头文件**：类型 `UpperCamelCase`、函数/变量/文件 `snake_case`、编译期常量 `kUpperCamelCase`、私有成员尾随 `_`、枚举 `UPPER_SNAKE`、namespace `deep_gemm::mega`、公开宏/环境变量 `DG_MEGA_` 前缀。新文件须含 MIT 版权头与 `#pragma once`，头文件 **MUST NOT** `using namespace`。
- **错误处理与热路径**：C++ 用 `TORCH_CHECK` / `std::invalid_argument`，Python 用明确异常，一律**失败关闭**（唯一允许的降级是文档化的 `primary → fallbacks → C++ 默认` 链）；JSON/报告须经 `_write_text_atomic` 写入。前向热路径 **MUST NOT** 做字符串解析、哈希、I/O、分配或默认日志。
- **语言与风格**：代码注释与报错用英文、用户文档用中文；Python 公开 API 带类型注解、`dataclass`、`pathlib`、`logging`（库代码禁 `print`），不引入第三方依赖；4 空格缩进、行宽 ≤ 100。

### 5.3 防模板爆炸 9 条硬规则

1. **模板参数白名单**：内核与 Wrapper 模板只保留 `Problem` 与 `Tile`；**MUST NOT** 为运行期搜索轴新增模板参数（如 `template <int SplitK, bool Fused, bool Ragg>`）。
2. **运行期轴优先**：能在运行期切换的策略一律走 `*ExtraLaunch` + `supports_runtime` + `suggest_launch_axes` + Python 校验同步，零新增模板实例。若新运行期开关与现有参数互斥且有寄存器压力约束，可复用已有参数位（如 `enable_ragg` 复用 `split_k_threshold` 并仅在编译期 `BM ≥ 64` 分支启用）。
3. **形状特化设上限**：每个 route 仅保留少量已发布热形状特化 + 1 个通用对齐实例 `ProblemSpec<..., 0, 0>`；**MUST NOT** 展开全形状笛卡尔积。
4. **特性用 traits/descriptor 表达**：可选特性写进 `KernelDescriptor` traits 位或 `TileSpec` 常量并用 `static_assert` 约束值域，而非嵌套布尔模板。
5. **显式清单 + AOT 守卫**：每个候选通过可读的 `register_one_tile<Problem, Tile>(reg)` 登记且完整包在 `if constexpr (aot_kernel_enabled(...))` 内；**MUST NOT** 用宏批量生成实例或在守卫外取核函数地址。
6. **类型擦除只在一处**：仅在 `KernelRegistry` 用函数指针 + `KernelHandle` 擦除；dispatcher/聚合器/Runner 均不得按核类型模板化。
7. **Wrapper 保持薄**：算子主循环留在 `kernels/<route>/`，Wrapper 内禁止运行期类型 `if` 链。
8. **候选须有入口与用途**：每个登记核必须能被用例或兜底路径选到，无明确收益的试验核不得留存注册表。
9. **守卫测试**：新增 `TileSpec` 或运行期轴必须补齐双向哈希单测（`test_kernel_descriptor_bijection.cpp`）与 Python 边界/白名单单测（`test_tune_framework.py`）。

**正例（零新增模板实例，且隔离低 BM 寄存器压力）**：
```cpp
// 1. mega_moe_args.h：运行期结构体加字段，默认值保持旧行为
struct Wfp4a8DecodeExtraLaunch {
    int32_t split_k_threshold = 0;  // 0 = auto, <0 = disabled, >0 = explicit cap
    int32_t fused_preprocess  = 0;  // 0 = separate, 1 = fused (T <= 64)
    int32_t enable_ragg       = -1; // -1 = auto (T >= 32), 0 = off, 1 = on (BM >= 64)
};

// 2. inst_wfp4a8_decode.cu：编译期仅对 BM >= 64 暴露该轴，复用互斥参数位
constexpr bool kTileSupportsRagg = (Tile::kBM >= 64u);
const int kernel_ctrl = kTileSupportsRagg ? enable_ragg : split_k_thresh;
```

**反例（禁止）**：`template <int SplitK, bool FusedPre, bool Ragg>` 核模板、宏展开 `Tile × Problem × 精度` 全组合、或在设备端内核里查配置表。

### 5.4 常见改动同步清单

| 改动类型 | 必须同步修改 |
| :--- | :--- |
| 新增运行期搜索轴 | `mega_moe_args.h` 字段 + Wrapper `supports_runtime` / `suggest_launch_axes` + `dispatcher` 校验 + `test_tune_framework.py` + 本 README |
| 新增候选 Tile / 形状 | `TileSpec`/`ProblemSpec` + `register_one_tile` 显式登记 + `cases/*.yml` + `BUILTIN_SAFE_FALLBACK_IDS` + 双编译模式与 `inspect` |
| 接入新精度 / 新布局 | `QuantContract` / 枚举 / 编解码 + `policy.py` + `dispatcher.py` + `runners.py` + `codegen_aot_whitelist.py` + 双向哈希单测 + 本 README |
| 修改 `KernelDescriptor` / 哈希 | C++ 与 Python 两侧编解码/哈希 + bijection 单测 + **重新生成全部配置表**（旧 `spec_hash` 失效） |
| 修改配置表 Schema | 升级 `schema_version` + 聚合器写入与加载器校验 + `meta` 字段 + 单测（禁止静默接受未知字段） |
| 修改门禁 / 阈值默认值 | `policy.py` / 聚合器常量 + C++ 对应守卫 + CLI help + 本 README |

### 5.5 Agent 提交前 8 项审核检查表

1. 改动严格落在 5.1 模块边界内，无反向依赖、无重复阈值/核名/配置表；
2. 未为搜索轴新增模板参数、未用宏批量实例化，所有候选均在 `if constexpr (aot_kernel_enabled(...))` 内；
3. 新运行期参数有默认值、C++/Python 一致边界校验与单测，错误路径失败关闭；
4. 若涉及哈希/命名/schema，已同步两侧实现与单测并说明是否需重生配置表；
5. 热路径无字符串/I/O/分配，初始化路径只读不写；
6. 命名、MIT 版权头、include 顺序、注释语言与排版符合 5.2；
7. 新增用例已入 `cases/`，`inspect` 可见，`tune_full` 与 `release_pruned` 编译均通过；
8. 已运行 [3.3 节回归测试](#regression-tests)（C++ bijection + `pytest test_tune_framework.py`）且全通过。

---

<a id="faq"></a>
## 六、常见问题与排障（FAQ）

- **V4.2 Prefill 是否需要手动设置 NG1？** 特化路径固定使用 NG1，无需设置环境变量。请清除旧的 NG4 覆盖项。
- **报告出现 `NOISY cv=...`**：重复采样变异系数 `> 5%`，可能受外部抢占或 CPU 负载波动影响；请确认全卡独占、低负载后复测该 case。
- **某档位回退 C++ 默认**：查看 `tune_report.md` 原因（缺基准、精度不达标、热点退化 `> 3%`、综合退化 `> 0.5%`）；不建议用 `--allow-missing-baseline` 绕过门禁直接发布。
- **`--only-cases` 未更新 `DEFAULT_CU*` / `init_policy_CU*`**：这是 `partial_run` 默认保护；全量数据就绪后去掉 `--only-cases` 执行 `--emit-only` 即可（或显式 `--allow-partial-shared-overwrite`）。
- **调优报错提示环境变量冲突**：取消 `DG_MEGA_TACTIC`、`DG_MEGA_CONFIG` 及 Prefill 手工 `W4A8_*` 覆盖后重跑。
- **空闲检查失败**：空闲门控默认失败关闭（采样失败、缺卡或显存超阈值均报错）；确认无外部进程占卡且 `hy-smi`/`rocm-smi` 可用，必要时调整 `--max-idle-vram-mib` 或显式 `--skip-idle-check`。
- **线上未命中新配置表**：开启 `DG_MEGA_LOG_TACTIC=1` 并结合 `inspect` 核对加载路径、epe/容量/输入桶/布局是否一致，同时排查 `DG_MEGA_CONFIG` / `DG_MEGA_TACTIC` 是否覆盖了默认查表。
- **仅编 MegaMoE 时 `python3 -m deepgemm.mega.tune` 报缺 `deepgemm.op`**：`DG_BUILD_ONLY_MEGAMOE=1` 未编 `deepgemm.op` 时，确保已安装完整 `deepgemm` 或通过 `PYTHONPATH` 提供纯 MegaMoE 入口。
