# Tinytorch 交接说明

快照日期：2027-01-02

## 已迁入 `TinytorchBackend/`

- `sm89_cutlass/`：CUTLASS sm_89 8-bit GEMM 算子包（7 个 cubin、源码、loader、manifest、README）。
  - INT8 → INT32 / INT8 → BF16 / FP8 E4M3 → BF16（FastAccum）。
  - 融合 per-token × per-channel scale 与可选 BF16 bias 的 INT8/FP8 → BF16 版本；`M<=256` 自动走 64×128 小 tile，其余走大 tile。
  - `loader.py` 提供 `Kernel` 与 `ScaledKernel`；布局与精度限制见包内 README/manifest。
- `runtime/bin/`：预编译运行时文件，直接使用即可。
  - `macuda-driverd`（原生驱动服务，直接启动，默认性能路径已启用）
  - `libtinynv.a`、`libcuda.so.1`、`libtinycudart.a`、`libtinycublas.a`
- `runtime/torch_macuda/`：Torch-Macduda 通用运行时代码与构建脚本。

原始工作区保持原样；这里只保留可用副本和编译产物。

## 已验证数据

- CUTLASS 8-bit 8192³：峰值约 363–368 TOPS；带 scale 的近期实测约 349.6 TOPS（INT8）/ 333.0 TOPS（FP8）。
- 带 scale 的 epilogue 相对误差约 5e-3（多一次 BF16 舍入）；FP8 使用 FastAccum，误差约 3–7e-3。
- 小 M 档位只有 M=128/256 略快（约 2–6%），M=512 基本持平，M≥1024 大 tile 更快。
- 最终 `ScaledKernel` 已通过 libtinynv 的 128/512×1024×1024 校验；旧的不带 scale 的 `Kernel` 接口保持不变。

## 初始待办（进度见下方原生版本）

1. 建立 `sm89_triton/` 离线缓存：BF16 GEMM、BF16 FlashAttention-2（D=128/64，causal/non-causal）、RMSNorm、RoPE、SiLU-Mul。
2. 在 `runtime/torch_macuda/model_bridge.py` 增加 `MACUDA_FAST_KERNELS=1` 路由（默认 0，保留旧路径回退）。
3. 跑完整 Transformer Block 前向冒烟（BF16 与 INT8/FP8 混合），验证数值与吞吐。

## 注意

- 8192³ 性能受 GPU 频率/温度状态影响，峰值不等于持续值。
- 当前 `sm89_cutlass` 的带 scale epilogue 在 BF16 转换之后做缩放，严格单次舍入需把缩放提前到转换前。


## 2027-01-02 原生版本

- 开发阶段可以用容器编译，用户侧直接运行 Darwin arm64 程序。使用说明见 [native/README.md](TinytorchBackend/native/README.md)。原来的 Linux PyTorch 路径未改动。原生 Torch 从 `tinytorch.inference_bridge()` 进入，不依赖原有启动器或 `MACUDA_FAST_KERNELS` 环境变量。
- 仅使用当前项目 `runtime/bin` 的三个静态库。直接链接的 libtinynv.a SHA-256 为 `b3e688ead10cfdd430849a33e2b29fa272211bd09e95f2622d1aa06c5ace4767`。构建脚本检查链接器映射，见 `native/build/provenance.json`。
- `sm89_triton` 已缓存 21 个 cubin。原有 7 个 CUTLASS cubin 保留，另增加 128×256、3 stages、向量写出 4 个 INT32 的 CUTLASS 内核。当前原生 CUDA 入口覆盖 Driver、Runtime 和 cuBLAS 子集。
- 解压包实卡测试通过标准 CUDA C++ 启动、显存、流与事件、上下文、符号查询、29 项 Torch 对照和单头 Transformer Block 前向。混合测试只量化 MLP 下投影。CPU PyTorch 作为基准，优先排查加载、运行和接口错误。
- RTX 4080 8192³，输入输出驻留 GPU。原生 cuBLAS INT8→INT32 短测 392.88 TOPS，连续 3200 次平均 357.07 TOPS（91.58%）。Torch INT8 320 次平均 363.15 TOPS（93.14%）。BF16 cuBLAS 及 Torch 各 80 次平均 163.32、155.81 TFLOPS。复测用 `native/verify.sh`。
- 后续优先用当前工程新编译的程序验证 llama.cpp 和 Ninfer 全流程。尚未覆盖完整 CUDA ABI、cuBLASLt、PTX JIT 和多流并发。不要把上述 8192³ 结果推广到任意尺寸、算子或整模型。


## Ninfer 实卡验证

- Tinytorch 基线提交 `3ab5e23` 已推送到上游的 `tinytorch-native` 分支。Ninfer 本地可执行文件在 `TinytorchBackend/native/build/ninfer-serve`。链接器绑定该目录下的 `libcuda.dylib`，其内置驱动仍是 `runtime/bin/libtinynv.a`。原 Ninfer 应用归档仅用于复用 GPU 算子，重编了 MoE 接口有改动的编译单元。服务其余部分从本机 Ninfer 源码编译。链接器映射和库校验在 `native/build`。
- 使用 Muse-Glimmer-ba147271eab6.ninfer，4096 上下文、BF16 KV、DFlash2 七草稿，关闭 CUDA Graph 和前缀复用，开启计算队列下载。三次请求完成。169 输入 token 和 128 输出 token 时 decode 为 40.95 t/s，1624 输入 token 和 128 输出 token 时 prefill 为 2096.33 t/s、decode 为 84.10 t/s。这组输入的草稿接收率不同，不能和用户给的 120 t/s decode、2200 t/s prefill 基线作同题 A/B。复测原始结果见 `native/build/ninfer-muse-final`。
- `sk4v4` 配合 DFlash2 的 128 token 请求在第 93 个生成 token 后报非有限 logits。关闭 DFlash2 时，该 KV 格式跑完两组 128 token 请求。保留 BF16 KV 作为当前 smoke 配置。`TINYNV_KEEPALIVE=1` 试跑触发 GPU 错误，保持默认。
- Ninfer 启动校准依赖 CUDA event 计时。Tinytorch 新增 sm_89 硬件时间戳和显存内非零填充，均通过实卡回归。对于 CUDA Graph、VMM、cuBLASLt 等暂未覆盖的可选接口，这份 Ninfer 本地链接返回不支持。全量自动校准仍触发 GPU MMU fault，见 `native/build/ninfer-muse-auto-fill/server.log`。使用 `--device-profile off` 运行已通过的推理配置。可用 `native/tests/ninfer_smoke.py` 重现测试。
