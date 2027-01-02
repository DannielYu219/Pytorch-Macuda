"""Offline compilation for AD103. No device discovery or GPU needed at build time."""

import json
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def bf16_mm(A, B, C, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.cdiv(M, BM)
    cols = tl.cdiv(N, BN)
    first = (pid // (8 * cols)) * 8
    group = tl.minimum(8, rows - first)
    rm = (first + pid % (8 * cols) % group) * BM + tl.arange(0, BM)
    rn = (pid % (8 * cols) // group) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for i in range(tl.cdiv(K, BK)):
        ik = i * BK + rk
        a = tl.load(A + rm[:, None] * K + ik[None, :], (rm[:, None] < M) & (ik[None, :] < K), 0.0)
        b = tl.load(B + rn[:, None] * K + ik[None, :], (rn[:, None] < N) & (ik[None, :] < K), 0.0)
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc, (rm[:, None] < M) & (rn[None, :] < N))


@triton.jit
def rmsnorm(X, W, Y, D, EPS, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    ix = tl.program_id(0) * D + col
    x = tl.load(X + ix, col < D, 0.0).to(tl.float32)
    w = tl.load(W + col, col < D, 0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    tl.store(Y + ix, y * w, col < D)


@triton.jit
def pointwise(X, Z, Y, N, MODE: tl.constexpr):
    ix = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + ix, ix < N, 0.0).to(tl.float32)
    z = tl.load(Z + ix, ix < N, 0.0).to(tl.float32)
    if MODE == 0:
        v = x + z
    elif MODE == 1:
        v = x * tl.sigmoid(x) * z
    elif MODE == 2:
        v = x * tl.sigmoid(x)
    else:
        v = x * z
    tl.store(Y + ix, v, ix < N)


@triton.jit
def transpose(X, Y, M, N):
    i = tl.program_id(0) * 32 + tl.arange(0, 32)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    mask = (i[:, None] < M) & (j[None, :] < N)
    x = tl.load(X + i[:, None] * N + j[None, :], mask, 0)
    tl.store(Y + j[None, :] * M + i[:, None], x, mask)


@triton.jit
def bias_add(X, B, Y, N, D):
    i = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    x = tl.load(X + i, i < N, 0.0).to(tl.float32)
    b = tl.load(B + i % D, i < N, 0.0).to(tl.float32)
    tl.store(Y + i, x + b, i < N)


@triton.jit
def quantize(X, Y, S, D, FP8: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    ix = row * D + j
    x = tl.load(X + ix, j < D, 0.0).to(tl.float32)
    maxval = tl.max(tl.abs(x), axis=0)
    if FP8:
        scale = tl.where(maxval == 0, 1.0, maxval / 448.0)
        q = tl.maximum(-448.0, tl.minimum(448.0, x / scale))
    else:
        scale = tl.where(maxval == 0, 1.0, maxval / 127.0)
        q = tl.extra.cuda.libdevice.rint(x / scale)
    tl.store(Y + ix, q, j < D)
    tl.store(S + row, scale)


@triton.jit
def rope(X, C, S, Y, L, D: tl.constexpr):
    # [batch, heads, sequence, head_dim], split-half convention.
    row = tl.program_id(0)
    j = tl.arange(0, D // 2)
    ix = row * D + j
    pos = (row % L) * (D // 2) + j
    x = tl.load(X + ix).to(tl.float32)
    y = tl.load(X + ix + D // 2).to(tl.float32)
    c = tl.load(C + pos)
    s = tl.load(S + pos)
    tl.store(Y + ix, x * c - y * s)
    tl.store(Y + ix + D // 2, y * c + x * s)


@triton.jit
def attention(Q, K, V, O, L, SCALE, D: tl.constexpr, CAUSAL: tl.constexpr):
    # One program owns 64 queries. Online softmax keeps only one score tile.
    b = tl.program_id(1) * L * D
    i = tl.program_id(0) * 64 + tl.arange(0, 64)
    d = tl.arange(0, D)
    q = tl.load(Q + b + i[:, None] * D + d[None, :], i[:, None] < L, 0.0)
    m = tl.full((64,), -float("inf"), tl.float32)
    l = tl.full((64,), 0.0, tl.float32)
    acc = tl.full((64, D), 0.0, tl.float32)
    end = L
    if CAUSAL:
        end = tl.minimum(L, (tl.program_id(0) + 1) * 64)
    for start in range(0, end, 32):
        j = start + tl.arange(0, 32)
        k = tl.load(K + b + j[:, None] * D + d[None, :], j[:, None] < L, 0.0)
        v = tl.load(V + b + j[:, None] * D + d[None, :], j[:, None] < L, 0.0)
        scores = tl.dot(q, tl.trans(k)) * SCALE
        scores = tl.where(j[None, :] < L, scores, -float("inf"))
        if CAUSAL:
            scores = tl.where(i[:, None] >= j[None, :], scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, axis=1))
        p = tl.exp(scores - new_m[:, None])
        alpha = tl.exp(m - new_m)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        m = new_m
    tl.store(O + b + i[:, None] * D + d[None, :], acc / l[:, None], i[:, None] < L)


root = Path(__file__).resolve().parent
(root / "cubin").mkdir(exist_ok=True)
manifest = {}


def emit(key, fn, signature, consts, warps=4, stages=2):
    args = signature.split()
    sig = dict(zip(fn.arg_names, args + ["constexpr"] * len(consts), strict=True))
    attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(args) if t.startswith("*")}
    if fn is bf16_mm:
        attrs[(5,)] = [["tt.divisibility", 16]]
    source = ASTSource(fn, signature=sig, constexprs=consts, attrs=attrs)
    out = triton.compile(
        source, target=GPUTarget("cuda", 89, 32), options={"num_warps": warps, "num_stages": stages}
    )
    path = f"cubin/{key}.sm_89.cubin"
    (root / path).write_bytes(out.asm["cubin"])
    manifest[key] = {
        "cubin": path,
        "symbol": out.metadata.name,
        "threads": warps * 32,
        "shared": out.metadata.shared,
        "args": args,
        "consts": consts,
    }
    print(key, out.metadata.shared)


if __name__ == "__main__":
    for bm, bn, bk, w, s in [(128, 128, 32, 4, 3), (64, 128, 32, 4, 3), (128, 256, 32, 8, 3)]:
        emit(
            f"mm_{bm}_{bn}",
            bf16_mm,
            "*bf16 *bf16 *bf16 i32 i32 i32",
            {"BM": bm, "BN": bn, "BK": bk},
            w,
            s,
        )
    for d in (1024, 4096, 8192):
        emit(f"rms_{d}", rmsnorm, "*bf16 *bf16 *bf16 i32 fp32", {"BLOCK": d})
    for i, key in enumerate(("add", "silu_mul", "silu", "mul")):
        emit(key, pointwise, "*bf16 *bf16 *bf16 i32", {"MODE": i})
    for dtype in ("bf16", "i8"):
        emit(f"transpose_{dtype}", transpose, f"*{dtype} *{dtype} i32 i32", {})
    emit("bias", bias_add, "*bf16 *bf16 *bf16 i32 i32", {})
    for fp8 in (False, True):
        dst = "fp8e4nv" if fp8 else "i8"
        emit(f"quant_{dst}", quantize, f"*bf16 *{dst} *fp32 i32", {"FP8": fp8, "BLOCK": 8192})
    for d in (64, 128):
        emit(f"rope_{d}", rope, "*bf16 *fp32 *fp32 *bf16 i32", {"D": d}, 1)
        for causal in (False, True):
            emit(
                f"fa2_{d}_{int(causal)}",
                attention,
                "*bf16 *bf16 *bf16 *bf16 i32 fp32",
                {"D": d, "CAUSAL": causal},
            )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
