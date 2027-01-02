import tinytorch as tt
import torch
import torch.nn.functional as F
from tinytorch import upload

torch.manual_seed(2027)


def verify(name, y, ref, atol=0, rtol=0):
    actual = y.cpu()
    err = (actual.float() - ref.float()).abs().max().item()
    torch.testing.assert_close(actual, ref, atol=atol, rtol=rtol)
    print(f"PASS {name} max_abs={err:.5g}", flush=True)


@torch.inference_mode()
def test():
    a = torch.randint(-127, 128, (137, 192), dtype=torch.int8)
    b = torch.randint(-127, 128, (264, 192), dtype=torch.int8)
    x, w = upload(a), upload(b)
    verify("int_mm", torch._int_mm(x, w.T), a.int() @ b.int().T)
    verify("int_mm dense right", torch._int_mm(x, upload(b.T.contiguous())), a.int() @ b.int().T)
    for m, n, k in ((97, 144, 192), (256, 512, 256), (131, 272, 160)):
        a = torch.randn(m, k, dtype=torch.bfloat16) / k**0.5
        b = torch.randn(n, k, dtype=torch.bfloat16)
        x, w = upload(a), upload(b)
        verify("mm", x @ w.T, a @ b.T, 0.016, 0.008)
        verify("linear", F.linear(x, w), F.linear(a, b), 0.016, 0.008)
        verify("mm dense right", torch.mm(x, upload(b.T.contiguous())), a @ b.T, 0.016, 0.008)
        bias = torch.randn(n, dtype=torch.bfloat16)
        verify("linear bias", F.linear(x, w, upload(bias)), F.linear(a, b, bias), 0.016, 0.008)
        verify("add", x + x, a + a)
        verify("silu_mul", tt.silu_mul(x, x), F.silu(a.float()).mul(a).bfloat16(), 0.001, 0.008)
    for d in (256, 4096, 5120):
        a = torch.randn(13, d).bfloat16()
        w = torch.randn(d).bfloat16()
        verify(
            f"rms_{d}",
            F.rms_norm(upload(a), (d,), upload(w), 1e-5),
            F.rms_norm(a.float(), (d,), w.float(), 1e-5).bfloat16(),
            0.016,
            0.008,
        )
    for d in (64, 128):
        q, k, v = [torch.randn(1, 2, 97, d).bfloat16() for _ in range(3)]
        gpu = [upload(t) for t in (q, k, v)]
        theta = torch.randn(97, d // 2)
        c, s = theta.cos(), theta.sin()
        lo, hi = q.float().chunk(2, -1)
        verify(
            "rope",
            tt.rope(gpu[0], upload(c), upload(s)),
            torch.cat((lo * c - hi * s, lo * s + hi * c), -1).bfloat16(),
            0.016,
            0.008,
        )
        for causal in (False, True):
            verify(
                f"fa2_{d}_{causal}",
                F.scaled_dot_product_attention(*gpu, is_causal=causal),
                F.scaled_dot_product_attention(
                    q.float(), k.float(), v.float(), is_causal=causal
                ).bfloat16(),
                0.016,
                0.01,
            )


if __name__ == "__main__":
    test()
