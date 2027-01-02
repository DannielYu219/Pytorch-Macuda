// sm_89 E4M3 -> BF16 GEMM with fused per-token x per-channel scale and optional BF16 bias.
// A: row-major float8_e4m3 [M,K]; B: row-major float8_e4m3 [N,K] (KxN column-major); C: bf16 [M,N].
// row_scale: float32 [M]; col_scale: float32 [N]; bias: bf16 [N] or null.
// Uses OpMultiplyAddFastAccum (no staged accumulation) to avoid spills; lower FP8 accuracy.
#include "cutlass/gemm/threadblock/default_mma.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/gemm/kernel/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "scaled_epilogue.cuh"
#include <cstdint>

#ifndef BM
#define BM 128
#endif
#ifndef BN
#define BN 256
#endif
#ifndef BK
#define BK 64
#endif
#ifndef WM
#define WM 64
#endif
#ifndef WN
#define WN 64
#endif
#ifndef WK
#define WK 64
#endif
#ifndef STAGES
#define STAGES 3
#endif

static int const kBM = BM;
static int const kBN = BN;
static int const kBK = BK;
static int const kWM = WM;
static int const kWN = WN;
static int const kWK = WK;

using ElementIn = cutlass::float_e4m3_t;
using ElementOut = cutlass::bfloat16_t;
using Operator = cutlass::arch::OpMultiplyAddFastAccum;
using ThreadblockShape = cutlass::gemm::GemmShape<kBM, kBN, kBK>;
using WarpShape = cutlass::gemm::GemmShape<kWM, kWN, kWK>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32>;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;

using Mma = typename cutlass::gemm::threadblock::DefaultMma<
    ElementIn, LayoutA, 16,
    ElementIn, LayoutB, 16,
    float, LayoutC,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm89,
    ThreadblockShape, WarpShape, InstructionShape, STAGES,
    Operator, false, cutlass::gemm::SharedMemoryClearOption::kNone,
    false, false,
    cutlass::layout::NoPermute, cutlass::layout::NoPermute
>::ThreadblockMma;

static int const kPartitionsK = kBK / kWK;
using OutputOp = cutlass::epilogue::thread::LinearCombination<ElementOut, 8, float, float>;
using Epilogue = typename cutlass::epilogue::threadblock::DefaultEpilogueTensorOpScaled<
    ThreadblockShape, typename Mma::Operator, kPartitionsK, OutputOp, OutputOp::kCount>::Epilogue;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;
using GemmKernel = cutlass::gemm::kernel::Gemm<Mma, Epilogue, Swizzle, false>;

extern "C" __global__ void __launch_bounds__(GemmKernel::kThreadCount)
cutlass_fp8_bf16_scaled_gemm(
    ElementIn* A, ElementIn* B, ElementOut* C,
    float const* row_scale, float const* col_scale, ElementOut const* bias,
    int M, int N, int K) {
  cutlass::gemm::GemmCoord problem_size(M, N, K);
  cutlass::gemm::GemmCoord grid_shape = Swizzle::get_tiled_shape(
      problem_size, cutlass::gemm::GemmCoord(kBM, kBN, kBK), 1);
  typename GemmKernel::Params params(
      problem_size, grid_shape,
      typename GemmKernel::Mma::IteratorA::TensorRef(A, LayoutA(K)),
      typename GemmKernel::Mma::IteratorB::TensorRef(B, LayoutB(K)),
      typename GemmKernel::Epilogue::OutputTileIterator::TensorRef(C, LayoutC(N)),
      typename GemmKernel::Epilogue::OutputTileIterator::TensorRef(C, LayoutC(N)),
      typename OutputOp::Params(1.0f, 0.0f),
      nullptr, nullptr, nullptr, nullptr);
  params.params_D.row_scale = row_scale;
  params.params_D.col_scale = col_scale;
  params.params_D.bias = bias;
  extern __shared__ __align__(16) unsigned char shared_bytes[];
  auto &shared_storage = *reinterpret_cast<typename GemmKernel::SharedStorage *>(shared_bytes);
  GemmKernel kernel;
  kernel(params, shared_storage);
}
