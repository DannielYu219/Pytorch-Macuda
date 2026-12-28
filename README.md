# PyTorch-Macuda

在 Apple Silicon Mac 上，通过 TinyGPU 和 macuda 让 Linux ARM64 版 PyTorch 访问雷电连接的 NVIDIA RTX 4080。项目已在实体 RTX 4080（AD103，`sm_89`）上验证 CUDA 张量分配、CPU ↔ GPU 复制，以及在 PyTorch CUDA 张量上执行自定义 CUDA kernel。

## 环境

- Apple Silicon Mac，macOS 26 或更高版本，安装 Xcode Command Line Tools、Python 3.12+、Zig 和 [Apple container](https://github.com/apple/container)。本次验证使用 macOS 27.4、Zig 0.16.0 和 container 1.6.1。
- 雷电显卡盒和 RTX 4080。将 [tinygrad 签名的 TinyGPU.app](https://github.com/tinygrad/tinygpu_releases/raw/c0d024f9ff0e1dc8fdf217f255da7101d91e8323/TinyGPU.zip) 放到 `/Applications`。首次安装运行 `/Applications/TinyGPU.app/Contents/MacOS/TinyGPU install`，在系统设置中批准 DriverKit 扩展。

## 安装和验证

```sh
git clone https://github.com/DannielYu219/Pytorch-Macuda.git
cd Pytorch-Macuda
container system start
python3 run.py bootstrap
python3 run.py install
python3 run.py offline
```

`bootstrap` 下载固定版本的 macuda 源码、NVIDIA GSP 固件和 CUDA 13.0 编译头，在 `.build/` 内构建 macOS 驱动服务和 Linux ARM64 兼容库。已有 macuda checkout 时，可以在子命令前传 `--macuda /path/to/macuda`，后续验证使用同一路径。

`install` 把 PyTorch 2.12.0+cu130 及其依赖安装到 `torch-macuda-cu130` 容器卷。容器镜像由 digest 固定，29 个 Python wheel 的版本与 SHA-256 在 [依赖锁文件](requirements-linux-arm64.lock) 中。已有 wheel 缓存时可执行 `python3 run.py install --wheelhouse /path/to/wheels`。源码、版本和构建脚本随仓库发布，第三方应用、固件和 wheel 从各自上游取得。

`offline` 导入 CUDA 版 PyTorch，确认空设备的计算设备数为 0，并用 NVRTC 编译和加载 `sm_89` cubin。只检查驱动桥和空设备内存往返，可以运行 `python3 run.py driver`。

确认 TinyGPUControl 中的推理服务已经停止，再运行实卡测试。启动器先检查 PCIe 链路和 DART 状态，并使用与 TinyGPUControl 一致的本机显卡锁。

```sh
python3 run.py gpu-driver
python3 run.py gpu
```

2026 年 12 月 28 日实卡通过的项目

| 命令 | 实测结果 |
| --- | --- |
| `gpu-driver` | 识别 `AD103 (sm_89)`，通过逐字节往返及原生 cubin 复制校验 |
| `gpu` | PyTorch 2.12.0+cu130 创建 CUDA 张量，双向复制一致，1024 个 FP32 元素的自定义加法与 CPU 结果完全一致 |

自己的 Python 脚本可放在仓库目录下，以 `python3 run.py gpu -- python /work/example.py` 运行。工作区在容器内只读挂载到 `/work`。完整的 CUDA Tensor 与 kernel 调用示例见 [probe.py](probe.py)。

## 工作原理和兼容范围

Linux ARM64 容器内的 CUDA Runtime 适配层调用本仓库的 `libcuda.so.1`。请求经 Unix socket 转发给 macOS 上的 `macuda-driverd`，由 macuda 的 `libtinynv` 通过 TinyGPU 驱动显卡。示例使用 NVRTC 生成原生 cubin，通过 CUDA Driver API 启动 kernel。

PyTorch 自带的预编译 CUDA 算子（如 `x + x`）目前返回 `operation not supported`。cuBLAS、cuDNN、NCCL 和 `torch.compile` 尚未适配验证。当前支持范围是实测的单卡数据传输和自定义 kernel，普通 CUDA 模型仍无法直接运行。

本项目采用 [MIT License](LICENSE)，GPU 驱动来自 [macuda](https://github.com/Davinchy/macuda)，硬件访问由 [TinyGPU](https://github.com/tinygrad/tinygpu_releases) 提供。依赖按各自的许可证发布。
