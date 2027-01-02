# Tinytorch · RTX 4080 原生预览版

支持 Apple Silicon、PCI 设备 10de:2704、TinyGPU.app 和已批准的 DriverKit 扩展。实测环境为 macOS 27.4。运行需要 Python 3.10 或更高版本，Torch 用例还需要 macOS 版 PyTorch（本机 2.12.0）。本地验证包包含机器上已校验的 NVIDIA GSP 570.144 固件。固件和 TinyGPU 遵循各自的上游条款。本包用于本机验证，未签名公证或发布。

## 在解压目录运行

先关闭其他占用同一张卡的推理进程。每次通过启动器运行一个程序。启动器检查设备、持有独占锁、启动 TinyGPU 服务并在程序退出后释放。

```sh
./tinycuda ./lib/vector
./tinycuda ./lib/runtime
./tinycuda ./lib/driver
./tinycuda ./lib/gemm 50
./tinycuda python3 native/tests/block.py
./tinycuda python3 native/tests/torch_ops.py
./tinycuda python3 native/tests/torch_bench.py
```

解压后的运行路径不需要容器、CUDA Toolkit、Triton、LLVM 或其他工程目录。可直接执行 `./tinycuda python3 your_script.py`。在仓库中运行时，启动器位于 `TinytorchBackend/native/tinycuda`，动态库和示例位于同级 `build/`。

## Torch 推理

```python
import torch
import tinytorch

with torch.inference_mode(), tinytorch.inference_bridge():
    model = torch.nn.Linear(128, 256).eval().bfloat16().to("cuda")
    x = torch.randn(32, 128, dtype=torch.bfloat16).cuda()
    result = model(x).cpu()
```

作用域内通过 TorchFunctionMode 处理 CPU Tensor 的 CUDA 转移。张量子类持有 GPU 存储，支持指定算子，不修改系统 PyTorch 或全局 torch.cuda。可用 `tinytorch.synchronize()` 同步。CUDA 工厂函数、训练、任意 stride、完整 torch.cuda 和未知算子尚未覆盖。未覆盖的算子会报错。

- 二维 BF16 mm、Linear、SiLU、同形状乘法和加法、RMSNorm、RoPE、SiLU-Mul、BF16 自注意力。GEMM 要求 K 为 16 的倍数，INT8 还要求输出宽度为 8 的倍数。Linear 的 bias 在 BF16 输出后相加。
- SDPA 支持相同形状的连续 BHLD 输入，D 为 64 或 128，支持因果开关。无 dropout、自定义 mask 或 GQA。RMSNorm 需要一维权重，宽度至多 8192。
- `torch._int_mm` 使用本机 cuBLAS 入口。`tinytorch.quantized_linear(x,w,dtype)` 以 INT8 或 FP8 E4M3 动态量化，复用本地 CUTLASS 缩放内核，支持最多 8192 列。FP8 使用 FastAccum。示例只量化 MLP 下投影。
- CPU PyTorch 是对照基准。整数用精确比对，浮点用测试源码中的容差。性能测试在输入和输出驻留显存后计时，包含提交与同步，排除首次加载、分配和上传。`gemm 50` 预热 3 次，短测 7 次，再连续测 50 组，每组 64 次。90% 目标按稠密精度和形状分别评估。

## CUDA C/C++ 接入

面向 macOS arm64 程序。使用标准 CUDA 13 头文件，链接 `-L/path/to/lib -lcuda -lcudart -lcublas`，配置 `@rpath` 指向该目录并用 `./tinycuda ./your_program` 启动。三个库名指向同一份 Mach-O 动态库，共享指针、单设备上下文和队列。示例源码在 `native/tests/`。可用 `nm -gUj lib/libcuda.dylib` 查看已导出符号。

支持常用设备查询、显存分配和传输、流与事件、加载本地 cubin、标准 kernel launch 以及部分 cuBLAS。原生 `cublasGemmEx` 的 INT8→INT32 和 BF16→BF16 优化路径适用于列主序 TN、紧密布局、alpha=1、beta=0、16 字节对齐的输入输出。其他浮点组合由本目录预编译的 tinycublas 处理。仅支持单设备，流共享底层队列，无独立上下文隔离。CUDA event 计时使用同一设备的硬件时间戳。完整 CUDA Graph、cuBLASLt、PTX JIT、VMM、cuDNN 和 NCCL 未覆盖。无法直接加载 Linux ELF 主程序。Ninfer 已用本地模型完成端到端生成。测试配置和限制见项目根目录的交接记录。llama.cpp 待验证。

## 从项目源目录构建

在 `TinytorchBackend/native` 运行 `python3 build.py`。需要 Xcode 命令行工具、LLVM 的 llvm-objcopy 和 CUDA 13 头文件（默认 `build/cuda-13/include`，可用 CUDA_HOME 指向 SDK）。仅链接项目内的三个静态库和 macOS 系统库。构建会核对链接映射并写出 `build/provenance.json`。新内核在开发阶段离线生成，安装端不编译。

- `python3 compile_cuda.py --container NAME tests/vector.cu -o build/vector` 在运行的构建容器中使用 nvcc 13 编译单文件设备代码，再用 Darwin clang 生成原生程序。支持 `-c` 和 `--fatbin FILE`。需要 CUDA 的 cuRAND 头文件供 Clang 使用。当前仅处理独立 .cu 文件。
- `../sm89_triton/compile.sh` 从已有的只读 torch-macuda-cu130 构建卷调用 Triton 3.7.0。INT8 调优脚本 `tune.py` 使用 NVCC_CONTAINER 中的 CUTLASS 4.9.1 头文件。候选输出在 build/tune，保留的内核位于 kernels。
- `python3 package.py` 在本地生成验证包。macuda 的许可位于 LICENSE-MACUDA。CUDA 头文件和构建工具不打包。
