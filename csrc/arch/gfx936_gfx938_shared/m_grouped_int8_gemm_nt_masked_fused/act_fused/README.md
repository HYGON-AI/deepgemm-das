# INT8 masked BM32 fused activation

BM32 × BN256 × BK128 INT8 pair32 GEMM with fused activation. The kernel retains the standalone INT8 BM32 A/B address optimizations: lane/panel offsets are prepared outside the K loop and round offsets use SGPRs.

Public API: `deepgemm.m_grouped_int8_gemm_nt_masked_act_fused`. This operator currently supports **MODE 1002 only**, independently of the standalone INT8 BM32 mode number.

```python
packed = deepgemm.marlin_i8_masked_weight(weight)  # weight: int8 [E,N,K]
deepgemm.m_grouped_int8_gemm_nt_masked_act_fused(
    (a, a_scale), (packed, b_scale), output, masked_m, expected_m,
    activation="swiglu", config={"MODE": 1002},
)
```

- A and weights: INT8; scales: FP32 per row/column; output: BF16.
- K must be positive and divisible by 128; GEMM N must be divisible by 256.
- Activations: `none`, `silu`, `gelu`, `gelu_tanh`, `swiglu`, `geglu`, `swiglustep`, `swiglu_gpt_oss`.
- Gated weights use `[gate, up]` halves along N; output shape is `[E,M,N/2]`. Non-gated output is `[E,M,N]`.
- Scale the INT32 GEMM result and round to BF16 before applying activation, matching a separate BF16 intermediate.
- `swiglustep` accepts `limit` (default 7); `swiglu_gpt_oss` accepts `alpha` (default 1.702) and `limit` (default 7), matching the FP8 fused API.
- Optional overlap signal shape: at least `E * ceil(M/64)` INT32 elements. Return value is `(64, 2 * (gemm_n/256))`; zero the signal before reuse.
- Runtime dispatch supports gfx936/gfx938. GPU execution was validated on gfx938 / 72 CU; gfx936 execution has not been validated in this change.

Validation: `op_test/unified_test/test_int8_masked_act_fused.py`. The isolated aicc build and test logs are in workspace `fused_opt/bm32/int8_fused/`; no whole-repository build is required for those development checks.

Prefer `m_grouped_int8_gemm_nt_masked_act_fused`. The Python name
`m_grouped_int8_gemm_nt_masked_actop_fused` remains an alias of the same function.
