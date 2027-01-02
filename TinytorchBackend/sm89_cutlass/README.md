# sm_89 CUTLASS 8-bit GEMM cubins

Opt-in, reusable CUTLASS `device::Gemm` / `kernel::Gemm` cubins measured through
`libtinynv` on the RTX 4080 eGPU. Nothing imports this package by default; existing
routing is unchanged.

## Contents

Unscaled epilogue (alpha=1, beta=0):

- `cubin/gemm_int8_int32.sm_89.cubin` — int8 x int8 -> int32, 128x128x64, S4, 128 threads
- `cubin/gemm_int8_bf16.sm_89.cubin` — int8 x int8 -> int32 -> bf16, 128x128x64, S4, 128 threads
- `cubin/gemm_fp8_bf16.sm_89.cubin` — E4M3 x E4M3 -> fp32 (FastAccum) -> bf16, 128x256x64, S3, 256 threads

Fused per-token x per-channel scale + optional bias epilogue:

- `cubin/int8_bf16_scaled_128x128.sm_89.cubin` — 128x128x64, S4, 128 threads, 246 regs
- `cubin/int8_bf16_scaled_64x128.sm_89.cubin` — 64x128x64, warp 32x64x64, S4, 128 threads, 152 regs
- `cubin/fp8_bf16_scaled_128x256.sm_89.cubin` — 128x256x64, S3, 256 threads, 226 regs
- `cubin/fp8_bf16_scaled_64x128.sm_89.cubin` — 64x128x64, warp 32x64x64, S4, 128 threads, 150 regs

Sources are in `src/`; `src/scaled_epilogue.cuh` is the fused-scale output iterator
and epilogue builder used by the two `*_scaled.cu` wrappers. `manifest.json` holds
layouts, tile/thread/shared-memory metadata, dispatch data and measurements.

## Layout convention

All kernels use:

- `A` row-major `[M, K]`, int8 or `float8_e4m3fn`
- `B` row-major `[N, K]` (equivalent to a `K x N` operand in column-major layout)
- `C` row-major `[M, N]`, int32 or bfloat16
- `C = A @ B.T`; no transpose flags in the ABI
- Tested and required for distribution: `K % 16 == 0`, `N % 8 == 0`. The measured
  shapes all also have `K % 64 == 0`, `N % 128 == 0`; untested tails rely on
  CUTLASS predication and are not performance-profiled.

## Usage: unscaled

```python
import torch
from sm89_cutlass import Kernel

k = Kernel("int8_bf16")
stream = torch.cuda.current_stream().cuda_stream
# A: int8 [M,K], B: int8 [N,K], C: bfloat16 [M,N] on the CUDA device
k.launch(A.data_ptr(), B.data_ptr(), C.data_ptr(), M, N, K, stream)
torch.cuda.synchronize()
k.close()
```

## Usage: fused scale + bias

```python
from sm89_cutlass import ScaledKernel

# A int8/FP8 [M,K], B int8/FP8 [N,K], C bfloat16 [M,N]
# row_scale float32 [M] (per token), col_scale float32 [N] (per channel)
# bias bfloat16 [N] (optional; pass 0 as the pointer when absent)
rs = row_scale.to(device)
cs = col_scale.to(device)
bias = bias_bf16.to(device)  # or None
with ScaledKernel("int8_bf16_scaled") as k:
    chosen = k.select(M)      # "small" for M <= 256, else "large"
    k.launch(A.data_ptr(), B.data_ptr(), C.data_ptr(),
             rs.data_ptr(), cs.data_ptr(), bias.data_ptr() if bias is not None else 0,
             M, N, K, torch.cuda.current_stream().cuda_stream)
```

The computation is:

```
C[m,n] = bf16( float(bf16(acc[m,n])) * row_scale[m] * col_scale[n] + float(bias[n]) )
```

The extra BF16 conversion comes from `LinearCombination` outputting BF16 before the
custom output iterator applies the scales. It is therefore within BF16 rounding but
not a single-rounded float epilogue. Measured max relative error against an ideal
FP32-scaled reference rounded to BF16 was ~4.7e-3–5.5e-3 for INT8 and ~5.2e-3–5.4e-3
for FP8 on 128/512 x 1024 x 1024 random-scale checks (up to ~7.4e-3 without bias in
the wider sweep), i.e. roughly one BF16 ULP. INT8 accumulation itself is exact.

## Measured through libtinynv, 8192 x 8192 x 8192

| kernel | peak burst | sustained after long warmup | accuracy |
|---|---:|---:|---|
| int8 -> int32 | 3.025 ms, 363.43 TOPS | 3.584 ms, 306.82 TOPS | exact vs CPU |
| int8 -> bf16 | 3.005 ms, 365.86 TOPS | 3.482 ms, 315.76 TOPS | exact after BF16 rounding |
| fp8 e4m3 -> bf16 | 2.991 ms, 367.66 TOPS | 3.645 ms, 301.61 TOPS | rel ~3.6e-3 (K=256) / ~5.0e-3 (K=8192) |
| int8 scaled -> bf16 | 3.145 ms, 349.63 TOPS (recent, not peak) | not measured in a long run | BF16 rounding + scaling, ~5e-3 |
| fp8 scaled -> bf16 | 3.302 ms, 333.03 TOPS (recent, not peak) | not measured in a long run | BF16 rounding + FastAccum + scaling, ~5e-3 |

The RTX 4080's throughput on this eGPU moved substantially with clock/thermal state:
the same int8 -> int32 cubin measured 359.89 TOPS with a 2-launch warmup and
287.65–292.72 TOPS after 50-launch warmups / repeated runs in one session. "Peak" is
not a sustained guarantee; the scaled rows use a single recent run with 3 warmups and
7 timed launches. The measured 512x11008x4096 large-tile int8 scaled result was
~100–109 TOPS across runs (vs ~350 TOPS at 8192³), showing small-M is still far below
the large-M ceiling.

FP8 uses `cutlass::arch::OpMultiplyAddFastAccum` deliberately. The default
`OpMultiplyAdd` enables CUTLASS's staged accumulation, which pushed the kernel to
255 registers with spills and only 79.8 TFLOPS; fast accumulation removed the spills
(226 registers, 0 spill) at a small accuracy cost. FP8 staged accuracy must not be
assumed for this cubin.

## Small-M dispatch (measured, not guessed)

`ScaledKernel` auto-selects `small` for `M <= 256` and `large` for `M > 256`. The
crossover was measured at N=11008, K=4096 with 3 warmups + 7 timed launches:

| M | int8 large | int8 small | fp8 large | fp8 small |
|---:|---:|---:|---:|---:|
| 128 | 33.12 | **34.73** | 35.25 | **35.92** |
| 256 | 61.64 | **61.78** | 60.11 | **63.85** |
| 512 | **100.41** | 99.78 | 100.33 | **100.70** |
| 1024 | **154.20** | 147.58 | **156.93** | 146.78 |
| 2048 | **212.78** | 195.24 | **179.80** | 170.74 |

The originally proposed "M <= 1024 uses 64x128" rule is not supported by these
measurements: from M=512 up the large tile wins or ties. Also, the 64x128 tile with
warp 64x64x64 (64 threads) was ~20% slower (~80 TOPS at M=512), so the shipped small
variant uses warp 32x64x64 (128 threads, 152/150 regs).

## Not done yet

No default hooks were added to `libtinycublas`, Torch-Macduda's `model_bridge.py`,
ComfyUI's `a8.py`, or Ninfer. This package is a direct Python/ctypes dispatch layer,
not a PyTorch op registration. The BF16 Triton GEMM / FlashAttention-2 and
RMSNorm/RoPE/SiLU-Mul offline cache from the previous round is also not packaged
here yet. Per-channel scales are fused correctly, but if strictly single-rounded
float-to-BF16 epilogue accuracy is needed, the scale multiply must be moved before
the accumulator-to-BF16 conversion.
