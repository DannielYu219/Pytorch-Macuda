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
python3 run.py gpu -- python /work/model_probe.py
```

2026 年 12 月 28 日实卡通过的项目

| 命令 | 实测结果 |
| --- | --- |
| `gpu-driver` | 识别 `AD103 (sm_89)`，通过逐字节往返及原生 cubin 复制校验 |
| `gpu` | PyTorch 2.12.0+cu130 创建 CUDA 张量，双向复制一致，1024 个 FP32 元素的自定义加法与 CPU 结果完全一致 |

自己的 Python 脚本可放在仓库目录下，以 `python3 run.py gpu -- python /work/example.py` 运行。工作区在容器内只读挂载到 `/work`。完整的 CUDA Tensor 与 kernel 调用示例见 [probe.py](probe.py)。

### 小型 PyTorch 推理模型桥接

```sh
python3 run.py gpu -- python /work/model_probe.py
```

这会运行原样的 `nn.Linear` 残差 MLP，并逐项比较 CPU 参考输出。2026 年 12 月 28 日，RTX 4080 实卡上的 ReLU、GELU、GELU-tanh 和 SiLU MLP 前向与 CPU 逐项对照通过。当前自定义 ATen 路径支持 **inference mode、FP32、sm_89**、二维矩阵乘、`nn.Linear`、矩阵加乘、张量加、ReLU、GELU 和 SiLU。矩阵在 RTX 4080 上分块计算，覆盖不连续矩阵输入、形状边界、bias broadcasting 和空归约的 CPU 对照检查。示例定义见 [model_probe.py](model_probe.py)，PyTorch 分派适配在 [model_bridge.py](model_bridge.py)，原生 CUDA kernel 在 [model_kernels.cu](model_kernels.cu)。

在自己的推理程序中，将模型和输入放到 CUDA 设备，在 `torch.inference_mode()` 与 `inference_bridge()` 中调用现有 `nn.Module` 前向。

```python
import torch
from model_bridge import inference_bridge

model = model.to("cuda").eval()
inputs = inputs.to("cuda")
with torch.inference_mode(), inference_bridge():
    outputs = model(inputs)
```

该适配逐算子执行，没有 cuBLAS、CUDA 融合图或 autotuning 支持。只适用于显式覆盖的推理算子组合。运行中出现未覆盖的 CUDA 运算时，PyTorch 会进入自身 CUDA 路径并报错。卷积、attention、embedding、layer norm、reduction、FP16/BF16、训练和反向传播尚未支持。

## 显卡状态

```sh
python3 run.py smi
python3 run.py smi --watch -n 1
```

本机已安装 `nvidia-smi` 时，可以直接使用 `nvidia-smi` 或 `nvidia-smi --watch -n 1`。`Memory-Usage` 显示 macuda 分配器已用和可管理的显存（MiB），`Memory-IO%` 显示显存访问忙碌率。

`Processes` 显示持有显卡的 macOS 进程名和 PID。通过本项目运行的容器会对应到宿主机上的 `macuda-driverd`，该行的 `GPU Memory` 显示这条 CUDA 会话尚未释放的显存分配量。只有温度等传感器快照的外部进程，其显存用量显示为 `N/A`。这里按进程或会话展示，GPU 内部线程数没有遥测数据。

单次查询在显卡空闲且预检通过时可以直读。`--watch` 只读取驱动发布的快照，可以在推理期间运行，不占用 TinyGPU 的设备连接。

## 工作原理和兼容范围

Linux ARM64 容器内的 CUDA Runtime 适配层调用本仓库的 `libcuda.so.1`。请求经 Unix socket 转发给 macOS 上的 `macuda-driverd`，由 macuda 的 `libtinynv` 通过 TinyGPU 驱动显卡。示例使用 NVRTC 生成原生 cubin，通过 CUDA Driver API 启动 kernel。

默认 PyTorch CUDA dispatch 仍不能直接运行模型。`inference_bridge()` 只覆盖上面列出的 FP32 前向算子，将它们映射到项目自己的 NVRTC CUDA kernels。未知 CUDA 算子不会获得兜底实现，避免静默走到未适配的 cuBLAS 等路径。cuDNN、NCCL、`torch.compile`、卷积、attention、layer norm、embedding 和训练均未实现。已验证的模型形态是包含 Linear、逐元素激活和 residual add 的小型前馈网络。

`remote-driver/` 沿用固定 macuda 提交中相同文件的 MIT 许可证，随附 [LICENSE-MACUDA](LICENSE-MACUDA)。其余本项目自有代码采用 [MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)。许可证模板来自 [The Shop 的 MITNC 项目](https://github.com/the-shop/mitnc/tree/main/versions/MITNC-1.0)，版权持有人已替换为 DannielYu219。上游组件和依赖清单见 [NOTICE](NOTICE.md)。
