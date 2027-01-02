from sm89_cutlass import Kernel, ScaledKernel
from tinytorch import runtime as rt

rt.check(rt.lib.cuInit(0))
for name in rt.manifest:
    print(name, rt.kernel(name)[-1], flush=True)
for name in ("int8_int32", "int8_bf16", "fp8_bf16", "int8_bf16_scaled", "fp8_bf16_scaled"):
    with (ScaledKernel if name.endswith("scaled") else Kernel)(name, rt.lib):
        print(name, "loaded", flush=True)
