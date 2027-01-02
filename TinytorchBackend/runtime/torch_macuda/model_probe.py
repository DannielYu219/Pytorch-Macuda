import copy

import torch
from torch import nn

from model_bridge import inference_bridge


class ResidualMLP(nn.Module):
    def __init__(self, activation):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(65, 97), activation, nn.Linear(97, 65, bias=False))

    def forward(self, x):
        return x + self.layers(x)


def main():
    torch.manual_seed(123)
    cases = []
    for activation in (nn.ReLU(), nn.GELU(), nn.GELU(approximate="tanh"), nn.SiLU()):
        cpu = ResidualMLP(activation).eval()
        cases.append((cpu, copy.deepcopy(cpu).to("cuda")))
    with torch.inference_mode(), inference_bridge():
        for cpu, gpu in cases:
            source = torch.randn(19, 65)
            actual = gpu(source.to("cuda"))
            assert actual.is_cuda and actual.shape == source.shape
            torch.testing.assert_close(actual.cpu(), cpu(source), rtol=2e-5, atol=2e-6)
            print(f"{type(cpu.layers[1]).__name__} residual MLP matches CPU", flush=True)

        a = torch.randn(17, 33).T
        b = torch.randn(17, 29)
        bias = torch.randn(1, 29)
        args = (bias.to("cuda"), a.T.contiguous().to("cuda").T, b.to("cuda"))
        actual = torch.addmm(*args, beta=0.25, alpha=-0.5).cpu()
        torch.testing.assert_close(actual, torch.addmm(bias, a, b, beta=0.25, alpha=-0.5), rtol=2e-5, atol=2e-6)
        a, b = torch.empty(3, 0), torch.empty(0, 5)
        torch.testing.assert_close((a.to("cuda") @ b.to("cuda")).cpu(), a @ b)
        print("Strided addmm, bias broadcasting, and empty reduction match CPU", flush=True)


if __name__ == "__main__":
    main()
