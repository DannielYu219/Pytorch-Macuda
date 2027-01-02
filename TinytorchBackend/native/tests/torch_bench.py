"""Synchronized 8192^3 throughput through real Torch operators, resident buffers."""

import time

import tinytorch as tt
import torch


@torch.inference_mode()
def run():
    torch.manual_seed(42)
    n = 8192
    for integer, op, peak, count in [(True, torch._int_mm, 389.9, 64), (False, torch.mm, 97.5, 16)]:
        a = torch.randint(-127, 128, (n, n), dtype=torch.int8)
        if not integer:
            a = a.bfloat16() / 128
        x = tt.upload(a)
        b = tt.upload(a).T
        out = op(x, b)
        for _ in range(3):
            op(x, b, out=out)
        tt.synchronize()
        elapsed = 0.0
        for i in range(5):
            start = time.monotonic()
            for _ in range(count):
                op(x, b, out=out)
            tt.synchronize()
            elapsed += time.monotonic() - start
        rate = 2e-12 * n**3 * 5 * count / elapsed
        print(
            f"{op.__name__} {5 * count} calls {rate:.2f} tera-ops/s {100 * rate / peak:.2f}% of {peak}, "
            f"{'PASS' if rate >= 0.9 * peak else 'BELOW'}",
            flush=True,
        )
        actual = out.cpu()[:4, :4]
        ref = (
            a[:4].int() @ a[:4].int().T if integer else (a[:4].float() @ a[:4].float().T).bfloat16()
        )
        torch.testing.assert_close(
            actual, ref, rtol=0 if integer else 0.008, atol=0 if integer else 0.02
        )


if __name__ == "__main__":
    run()
