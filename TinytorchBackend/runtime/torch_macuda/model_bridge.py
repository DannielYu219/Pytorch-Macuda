"""Run supported PyTorch inference operators on macuda CUDA tensors."""

from contextlib import contextmanager
import ctypes as C
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from cuda_kernels import load_kernels


class _InferenceBridge(TorchDispatchMode):
    def __init__(self, module):
        self.module = module
        self.operators = {
            torch.ops.aten.linear.default: self.linear,
            torch.ops.aten.matmul.default: self.matmul_op,
            torch.ops.aten.addmm.default: self.addmm,
            torch.ops.aten.mm.default: self.mm,
            torch.ops.aten.add.Tensor: self.add,
            torch.ops.aten.relu.default: self.relu,
            torch.ops.aten.gelu.default: self.gelu,
            torch.ops.aten.silu.default: self.silu,
        }

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        implementation = self.operators.get(op)
        if implementation and any(isinstance(arg, torch.Tensor) and arg.is_cuda for arg in args):
            if not torch.is_inference_mode_enabled():
                raise RuntimeError("macuda model operators require torch.inference_mode()")
            return implementation(*args, **kwargs)
        return op(*args, **kwargs)

    def launch(self, name, grid, block, device, *args):
        self.module.launch(name, grid, block, torch.cuda.current_stream(device).cuda_stream, *args)

    @staticmethod
    def validate(*tensors):
        device = tensors[0].device
        for tensor in tensors:
            if (not tensor.is_cuda or tensor.device != device or tensor.dtype != torch.float32
                    or tensor.layout != torch.strided or tensor.is_neg()):
                raise NotImplementedError("macuda requires same-device strided CUDA float32 tensors")

    def matmul(self, a, b, bias, alpha, beta):
        self.validate(a, b) if bias is None else self.validate(a, b, bias)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise RuntimeError("macuda mm requires compatible two-dimensional matrices")
        m, k = a.shape
        n = b.shape[1]
        if bias is not None:
            bias = bias.expand(m, n)
        out = a.new_empty((m, n))
        if out.numel():
            self.launch("matmul", ((n + 15) // 16, (m + 15) // 16, 1), (16, 16, 1), a.device,
                        _pointer(a), _pointer(b), _pointer(bias), _pointer(out),
                        C.c_int64(m), C.c_int64(n), C.c_int64(k),
                        *(C.c_int64(s) for s in (*a.stride(), *b.stride(),
                                               *(bias.stride() if bias is not None else (0, 0)))),
                        C.c_float(alpha), C.c_float(beta))
        return out

    def mm(self, a, b):
        return self.matmul(a, b, None, 1, 0)

    def matmul_op(self, a, b):
        if a.ndim == 2 and b.ndim == 2:
            return self.mm(a, b)
        raise NotImplementedError("macuda currently supports two-dimensional matrix multiplication")

    def linear(self, a, weight, bias=None):
        self.validate(a, weight) if bias is None else self.validate(a, weight, bias)
        if a.ndim < 1 or weight.ndim != 2 or a.shape[-1] != weight.shape[1]:
            raise RuntimeError("macuda linear requires an input with a matching two-dimensional weight")
        a2 = a.reshape(-1, a.shape[-1])
        out = self.matmul(a2, weight.t(), bias, 1, 1 if bias is not None else 0)
        return out.reshape(*a.shape[:-1], weight.shape[0])

    def addmm(self, bias, a, b, *, beta=1, alpha=1):
        return self.matmul(a, b, bias, alpha, beta)

    def elementwise(self, kind, a, b=None, alpha=1):
        self.validate(a) if b is None else self.validate(a, b)
        if not a.is_contiguous() or (b is not None and (not b.is_contiguous() or a.shape != b.shape)):
            raise NotImplementedError("macuda elementwise operators require contiguous tensors of equal shape")
        out = torch.empty_like(a)
        count = a.numel()
        if count:
            self.launch("elementwise", (min((count + 255) // 256, 65535), 1, 1), (256, 1, 1), a.device,
                        _pointer(a), _pointer(b), _pointer(out), C.c_int64(count), C.c_int(kind), C.c_float(alpha))
        return out

    def add(self, a, b, *, alpha=1):
        return self.elementwise(0, a, b, alpha)

    def relu(self, a):
        return self.elementwise(1, a)

    def gelu(self, a, *, approximate="none"):
        if approximate not in ("none", "tanh"):
            raise ValueError(f"unknown GELU approximation: {approximate}")
        return self.elementwise(2 if approximate == "none" else 3, a)

    def silu(self, a):
        return self.elementwise(4, a)


def _pointer(tensor):
    return C.c_uint64(tensor.data_ptr() if tensor is not None else 0)


@contextmanager
def inference_bridge():
    """Use macuda implementations for the covered operators inside this scope."""
    if not torch.is_inference_mode_enabled():
        raise RuntimeError("use inference_bridge inside torch.inference_mode()")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("macuda inference_bridge requires the sm_89 CUDA device")
    source = Path(__file__).with_name("model_kernels.cu").read_bytes()
    with load_kernels(source) as module, _InferenceBridge(module):
        yield
