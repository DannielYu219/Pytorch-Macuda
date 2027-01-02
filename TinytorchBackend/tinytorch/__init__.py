"""Opt-in inference tensors backed by the local macOS CUDA library."""

import math

import torch
import torch.nn.functional as F

from . import runtime as rt
from .runtime import synchronize as synchronize


def _require(condition, detail):
    if not condition:
        raise NotImplementedError(detail)


def _dense(*xs, dtype=torch.bfloat16):
    for x in xs:
        _require(
            isinstance(x, Tensor) and x.dtype == dtype and x.is_contiguous(),
            f"expected a contiguous native {dtype} tensor",
        )


def _infer():
    _require(torch.is_inference_mode_enabled(), "use torch.inference_mode() for native CUDA")


class Tensor(torch.Tensor):
    @staticmethod
    def __new__(cls, shape, dtype, storage=None, strides=None):
        _infer()
        if math.prod(shape) > 2**31 - 1:
            raise ValueError("shape exceeds 32-bit kernel indexing")
        t = torch.Tensor._make_wrapper_subclass(
            cls, tuple(shape), strides=strides, dtype=dtype, device="cuda:0", requires_grad=False
        )
        t._gpu = storage if storage is not None else rt.Storage(t.numel() * t.element_size())
        return t

    def data_ptr(self):
        return self._gpu.ptr.value or 0

    def cpu(self, *, memory_format=torch.preserve_format):
        _infer()
        host = torch.empty_strided(self.shape, self.stride(), dtype=self.dtype, device="cpu")
        if self.numel():
            rt.check(
                rt.lib.cudaMemcpy(
                    host.data_ptr(), self.data_ptr(), self.numel() * self.element_size(), 2
                )
            )
        return (
            host
            if memory_format == torch.preserve_format
            else host.contiguous(memory_format=memory_format)
        )

    def __repr__(self):
        return (
            f"tinytorch.Tensor(shape={tuple(self.shape)}, dtype={self.dtype}, device={self.device})"
        )

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.scaled_dot_product_attention:
            return attention(*args, **kwargs)
        if func is F.rms_norm:
            return rms_norm(*args, **kwargs)
        if func is F.linear:
            return linear(*args, **kwargs)
        return super().__torch_function__(func, types, args, kwargs)

    @classmethod
    def __torch_dispatch__(cls, op, types, args=(), kwargs=None):
        _infer()
        kwargs = kwargs or {}
        aten = torch.ops.aten
        x = args[0]
        if op == aten._has_compatible_shallow_copy_type.default:
            return False
        if op in (aten.detach.default, aten.alias.default):
            return Tensor(x.shape, x.dtype, x._gpu, x.stride())
        if op in (aten.t.default, aten.numpy_T.default, aten.transpose.int):
            _require(x.ndim == 2, "only matrix transpose is supported")
            if op == aten.transpose.int and args[1] % 2 == args[2] % 2:
                return Tensor(x.shape, x.dtype, x._gpu, x.stride())
            return Tensor(x.shape[::-1], x.dtype, x._gpu, x.stride()[::-1])
        if op in (aten.view.default, aten._unsafe_view.default):
            _require(x.is_contiguous(), "view requires contiguous input")
            shape = torch.empty(x.shape, device="meta").view(args[1]).shape
            return Tensor(shape, x.dtype, x._gpu)
        if op in (
            aten._int_mm.default,
            aten._int_mm.out,
            aten.mm.default,
            aten.mm.out,
            aten.matmul.default,
        ):
            integer = op in (aten._int_mm.default, aten._int_mm.out)
            b = args[1]
            _require(
                isinstance(b, Tensor) and x.ndim == b.ndim == 2, "expected two native matrices"
            )
            return _matmul(x, b.t(), integer, kwargs.get("out"))
        if op == aten.silu.default:
            return _pointwise("silu", x, x)
        if op == aten.mul.Tensor:
            return _pointwise("mul", *args)
        if op == aten._scaled_mm.default:
            return _scaled_mm(*args, **kwargs)
        if op == aten.add.Tensor and kwargs.get("alpha", 1) == 1:
            return _pointwise("add", *args[:2])
        if op == aten._to_copy.default and kwargs.get("device") == torch.device("cpu"):
            return x.cpu().to(dtype=kwargs.get("dtype", x.dtype))
        raise NotImplementedError(f"unsupported native operation: {op}")


def upload(x):
    _infer()
    _require(
        x.device.type == "cpu" and x.layout == torch.strided and not x.is_complex(),
        "upload expects a dense CPU tensor",
    )
    src = x.resolve_neg().contiguous()
    out = Tensor(src.shape, src.dtype)
    if src.numel():
        rt.check(
            rt.lib.cudaMemcpy(out.data_ptr(), src.data_ptr(), src.numel() * src.element_size(), 1)
        )
    return out


def _row_major(t):
    if t.is_contiguous():
        return t
    _require(
        t.ndim == 2 and t.t().is_contiguous() and t.dtype in (torch.bfloat16, torch.int8),
        "requires a dense matrix or its transpose",
    )
    out = Tensor(t.shape, t.dtype)
    m, n = t.shape
    key = "transpose_i8" if t.dtype == torch.int8 else "transpose_bf16"
    rt.launch(key, ((n + 31) // 32, (m + 31) // 32, 1), t.data_ptr(), out.data_ptr(), n, m)
    return out


def _matmul(x, w, integer=False, out=None):
    x, w = _row_major(x), _row_major(w)
    dtype = torch.int8 if integer else torch.bfloat16
    result = torch.int32 if integer else torch.bfloat16
    _dense(x, w, dtype=dtype)
    m, k = x.shape
    n, kw = w.shape
    if k != kw:
        raise RuntimeError("incompatible matrix dimensions")
    _require(k > 0 and k % 16 == 0 and (not integer or n % 8 == 0), "unsupported matrix alignment")
    if out is None:
        out = Tensor((m, n), result)
    _dense(out, dtype=result)
    if out.shape != (m, n) or out._gpu in (x._gpu, w._gpu):
        raise RuntimeError("out must have the requested shape and separate storage")
    if m and n:
        args = (x.data_ptr(), w.data_ptr(), out.data_ptr(), m, n, k)
        if integer:
            rt.int_mm(*args)
        else:
            bm, bn = (64, 128) if m <= 128 else (128, 256)
            rt.launch(f"mm_{bm}_{bn}", (((m + bm - 1) // bm) * ((n + bn - 1) // bn), 1, 1), *args)
    return out


def linear(input, weight, bias=None):
    _require(input.ndim > 0 and weight.ndim == 2, "invalid linear layer shape")
    x = input.view(-1, input.shape[-1])
    out = _matmul(x, weight)
    if bias is not None:
        _dense(bias)
        _require(bias.shape == (weight.shape[0],), "invalid linear bias")
        if out.numel():
            rt.launch(
                "bias",
                ((out.numel() + 1023) // 1024, 1, 1),
                out.data_ptr(),
                bias.data_ptr(),
                out.data_ptr(),
                out.numel(),
                weight.shape[0],
            )
    return out.view(*input.shape[:-1], weight.shape[0])


def _pointwise(op, x, y):
    _dense(x, y)
    _require(x.shape == y.shape, "expected matching shapes")
    z = Tensor(x.shape, x.dtype)
    if x.numel():
        rt.launch(
            op,
            ((x.numel() + 1023) // 1024, 1, 1),
            x.data_ptr(),
            y.data_ptr(),
            z.data_ptr(),
            x.numel(),
        )
    return z


def silu_mul(x, y):
    return _pointwise("silu_mul", x, y)


def rms_norm(input, normalized_shape, weight=None, eps=None):
    _dense(input, weight)
    d = input.shape[-1]
    _require(
        tuple(normalized_shape) == (d,) and weight.shape == (d,) and 0 < d <= 8192,
        "requires 1D RMSNorm weight",
    )
    block = next(b for b in (1024, 4096, 8192) if b >= d)
    out = Tensor(input.shape, input.dtype)
    if input.numel():
        rt.launch(
            f"rms_{block}",
            (input.numel() // d, 1, 1),
            input.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            d,
            torch.finfo(input.dtype).eps if eps is None else eps,
        )
    return out


def rope(x, cos, sin):
    _dense(x)
    _dense(cos, sin, dtype=torch.float32)
    length, d = x.shape[-2:]
    _require(d in (64, 128) and cos.shape == sin.shape == (length, d // 2), "invalid RoPE layout")
    out = Tensor(x.shape, x.dtype)
    if x.numel():
        rt.launch(
            f"rope_{d}",
            (x.numel() // d, 1, 1),
            x.data_ptr(),
            cos.data_ptr(),
            sin.data_ptr(),
            out.data_ptr(),
            length,
        )
    return out


def attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    _dense(query, key, value)
    _require(
        attn_mask is None and not dropout_p and not enable_gqa, "unsupported attention options"
    )
    _require(
        query.shape == key.shape == value.shape and query.ndim == 4, "requires equal BHLD inputs"
    )
    b, h, length, d = query.shape
    _require(d in (64, 128) and b * h <= 65535, "unsupported attention dimensions")
    out = Tensor(query.shape, query.dtype)
    if query.numel():
        rt.launch(
            f"fa2_{d}_{int(is_causal)}",
            ((length + 63) // 64, b * h, 1),
            query.data_ptr(),
            key.data_ptr(),
            value.data_ptr(),
            out.data_ptr(),
            length,
            d**-0.5 if scale is None else scale,
        )
    return out


class inference_bridge(torch.overrides.TorchFunctionMode):
    """Route CPU Tensor.to('cuda') and .cuda() in this lexical scope only."""

    def __enter__(self):
        _infer()
        rt.check(rt.lib.cuInit(0))
        return super().__enter__()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in (torch.Tensor.to, torch.Tensor.cuda) and not isinstance(args[0], Tensor):
            x = args[0]
            device = kwargs.get("device", args[1] if len(args) > 1 else None)
            if func is torch.Tensor.cuda and device is None:
                device = "cuda"
            if isinstance(device, (str, torch.device, int)) and torch.device(device).type == "cuda":
                _require(torch.device(device).index in (None, 0), "only CUDA device 0 is available")
                if func is torch.Tensor.to:
                    dtype = kwargs.get("dtype", args[2] if len(args) > 2 else None)
                    if dtype is not None:
                        x = x.to(dtype=dtype)
                return upload(x)
        return func(*args, **kwargs)


def quantize(x, dtype):
    """Row-wise quantization of a dense BF16 matrix on the current GPU."""
    _dense(x)
    _require(x.ndim == 2 and dtype in (torch.int8, torch.float8_e4m3fn), "expected INT8 or E4M3")
    m, k = x.shape
    _require(m > 0 and 0 < k <= 8192, "quantization requires between 1 and 8192 columns")
    q, scale = Tensor(x.shape, dtype), Tensor((m, 1), torch.float32)
    key = "quant_i8" if dtype == torch.int8 else "quant_fp8e4nv"
    rt.launch(key, (m, 1, 1), x.data_ptr(), q.data_ptr(), scale.data_ptr(), k)
    return q, scale


def _scaled_mm(
    x, mat2, scale_a, scale_b, bias=None, scale_result=None, out_dtype=None, use_fast_accum=False
):
    _require(
        x.dtype in (torch.int8, torch.float8_e4m3fn) and x.ndim == mat2.ndim == 2,
        "invalid scaled operands",
    )
    w = mat2.t()
    _dense(x, w, dtype=x.dtype)
    _dense(scale_a, scale_b, dtype=torch.float32)
    fp8 = x.dtype == torch.float8_e4m3fn
    _require(not fp8 or use_fast_accum, "FP8 requires use_fast_accum=True")
    _require(scale_result is None and out_dtype == torch.bfloat16, "expected BF16 output")
    m, k = x.shape
    n, kw = w.shape
    _require(
        kw == k and scale_a.shape == (m, 1) and scale_b.shape == (1, n),
        "invalid row/channel scales",
    )
    if bias is not None:
        _dense(bias)
        _require(bias.shape == (n,), "expected 1D bias")
    c = Tensor((m, n), torch.bfloat16)
    rt.scaled_kernel(fp8).launch(
        x.data_ptr(),
        w.data_ptr(),
        c.data_ptr(),
        scale_a.data_ptr(),
        scale_b.data_ptr(),
        bias.data_ptr() if bias is not None else 0,
        m,
        n,
        k,
    )
    return c


def quantized_linear(x, w, dtype):
    """Convenience entry for a bias-free linear layer with dynamic activation and weight scales."""
    qx, sx = quantize(x.view(-1, x.shape[-1]), dtype)
    qw, sw = quantize(w, dtype)
    out = _scaled_mm(qx, qw.T, sx, sw.T, out_dtype=torch.bfloat16, use_fast_accum=True)
    return out.view(*x.shape[:-1], w.shape[0])
