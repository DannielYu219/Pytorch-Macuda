"""Native single-head pre-norm Transformer forward, including residual and gated MLP."""

import copy

import tinytorch as tt
import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.pre = nn.RMSNorm(d, eps=1e-5)
        self.post = nn.RMSNorm(d, eps=1e-5)
        self.q, self.k, self.v, self.o = [nn.Linear(d, d, bias=False) for _ in range(4)]
        self.gate, self.up = [nn.Linear(d, d * 4, bias=False) for _ in range(2)]
        self.down = nn.Linear(d * 4, d, bias=False)

    def forward(self, x, quant=None):
        z = self.pre(x)
        x = x + self.o(
            F.scaled_dot_product_attention(self.q(z), self.k(z), self.v(z), is_causal=True)
        )
        z = self.post(x)
        gate, up = self.gate(z), self.up(z)
        fused = F.silu(gate) * up
        if quant is not None:
            return x + tt.quantized_linear(fused, self.down.weight, quant)
        return x + self.down(fused)


@torch.inference_mode()
def main():
    torch.manual_seed(2027)
    cpu = Block(128).eval().bfloat16()
    x = torch.randn(1, 1, 97, 128).bfloat16()
    ref = cpu(x)
    with tt.inference_bridge():
        gpu = copy.deepcopy(cpu).to("cuda")
        device_x = x.cuda()
        for quant in (None, torch.int8, torch.float8_e4m3fn):
            y = gpu(device_x, quant)
            assert y.is_cuda
            actual = y.cpu()
            torch.testing.assert_close(actual, ref, atol=0.04, rtol=0.016)
            print(
                "PASS Transformer block",
                quant or "BF16",
                actual.shape,
                "max_abs",
                float((actual - ref).abs().max()),
                flush=True,
            )


if __name__ == "__main__":
    main()
