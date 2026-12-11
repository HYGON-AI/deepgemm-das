# Mega-MHC 回归与性能计时

下例从构建产物目录运行。`REPO` 指向源码目录，`BUILD_LIB` 指向包含 `deepgemm` 包及已构建 `deepgemm.op` 的目录。

```bash
cd "$BUILD_LIB"
PYTHONPATH="$BUILD_LIB" MEGA_MHC_TEST_FAST=0 python3 -m pytest -q \
  "$REPO/op_test/test_mega_mhc.py" \
  "$REPO/op_test/test_mega_mhc_primitives.py" \
  "$REPO/op_test/test_mega_mhc_reference.py" \
  "$REPO/op_test/test_mega_mhc_t1_h64.py"
```

| 文件 | 覆盖范围 |
| --- | --- |
| `test_mega_mhc.py` | 原生算子的数值、输入校验、打包发射次数、stream、Graph 和工作区复用 |
| `test_mega_mhc_primitives.py` | MMAC 片段映射、权重精度、BF16 舍入和 padding |
| `test_mega_mhc_reference.py` | PyTorch 参考计算的输出契约、SF 布局、确定性和数值矩阵 |
| `test_mega_mhc_t1_h64.py` | gfx936 单 token 路径、H32 尾片、非对齐回退、并发与发射次数 |

`mega_mhc_reference.py` 提供参考计算与输入输出构造。`mega_mhc_test_utils.py` 提供四组回归共用的设备判断、原生调用和 kernel 计数。

## 性能计时

使用 `bench_mega_mhc.py` 输出的 `e2e_us` 比较完整调用。默认每个样本预热 5 次，再用同一对 HIP event 包住 10 次连续调用。窗口结束后同步一次，总微秒数除以调用次数。`--reps` 重复测量窗口，`e2e_us` 为各样本的中位数，原始样本保存在 `samples_us`。

输入和输出缓冲在计时前创建。默认调用一次 `mega_mhc_prepare_fn`，热身和计时阶段复用同一个 packed Fn。传 `--per-call-pack` 时，每次调用都走临时打包路径，打包计入 `e2e_us`。同一配置下可以直接比较这两条调用路径。

```bash
PYTHONPATH="$BUILD_LIB" python3 "$REPO/op_test/bench_mega_mhc.py" \
  --tokens 1 --hidden 5120 --sf bf16 --reps 5

PYTHONPATH="$BUILD_LIB" python3 "$REPO/op_test/bench_mega_mhc.py" \
  --tokens 1 --hidden 5120 --sf bf16 --reps 5 --per-call-pack
```

`--shifted` 选择 shifted 模式。`--sf bf16` 只写 BF16，`--sf fp8` 只写 FP8 与 routed/shared SF，`--sf both` 写 BF16 和 FP8 与 routed/shared SF，`--sf col` 写 BF16 和 FP8 与列主序 SF。

对比两个构建时，使用同一脚本和设备，固定输入形状、随机种子、输出模式、打包方式和缓存选项。结果 JSON 记录参数以及实际加载的 `op_file`。可用 `--json <path>` 保存结果。
