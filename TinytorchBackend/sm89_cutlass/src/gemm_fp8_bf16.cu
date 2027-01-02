#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/numeric_types.h"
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

using ElementIn = cutlass::float_e4m3_t;
using ElementOut = cutlass::bfloat16_t;
using Gemm = cutlass::gemm::device::Gemm<
    ElementIn, cutlass::layout::RowMajor,
    ElementIn, cutlass::layout::ColumnMajor,
    ElementOut, cutlass::layout::RowMajor,
    float,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm89,
    cutlass::gemm::GemmShape<BM, BN, BK>,
    cutlass::gemm::GemmShape<WM, WN, WK>,
    cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::epilogue::thread::LinearCombination<ElementOut, 8, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    STAGES,
    16, 16,
    false,
    cutlass::arch::OpMultiplyAddFastAccum
>;
using GemmKernel = Gemm::GemmKernel;

extern "C" __global__ void __launch_bounds__(GemmKernel::kThreadCount)
cutlass_fp8_bf16_gemm(ElementIn* A, ElementIn* B, ElementOut* C, int M, int N, int K) {
  using Swizzle = Gemm::ThreadblockSwizzle;
  cutlass::gemm::GemmCoord problem_size(M, N, K);
  cutlass::gemm::GemmCoord grid_shape = Swizzle::get_tiled_shape(
      problem_size, cutlass::gemm::GemmCoord(Gemm::ThreadblockShape::kM,
                                             Gemm::ThreadblockShape::kN,
                                             Gemm::ThreadblockShape::kK), 1);
  typename GemmKernel::Params params(
      problem_size, grid_shape,
      typename GemmKernel::Mma::IteratorA::TensorRef(A, Gemm::LayoutA(K)),
      typename GemmKernel::Mma::IteratorB::TensorRef(B, Gemm::LayoutB(K)),
      typename GemmKernel::Epilogue::OutputTileIterator::TensorRef(C, Gemm::LayoutC(N)),
      typename GemmKernel::Epilogue::OutputTileIterator::TensorRef(C, Gemm::LayoutC(N)),
      typename Gemm::EpilogueOutputOp::Params(1.0f, 0.0f),
      nullptr, nullptr, nullptr, nullptr);
  extern __shared__ __align__(16) unsigned char shared_bytes[];
  auto &shared_storage = *reinterpret_cast<typename GemmKernel::SharedStorage *>(shared_bytes);
  GemmKernel kernel;
  kernel(params, shared_storage);
}
