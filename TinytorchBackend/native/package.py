"""Stage local testing bundle with no build tools, CUDA SDK or Linux libraries."""

import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path

from build import OUT, ROOT, audit, hashes


def package():
    provenance = json.loads((OUT / "provenance.json").read_text())
    if (
        provenance["sha256"] != hashes()
        or provenance["dylib_sha256"]
        != hashlib.sha256((OUT / "libcuda.dylib").read_bytes()).hexdigest()
    ):
        raise RuntimeError("Runtime inputs changed. Rebuild with build.py before packaging.")
    audit(provenance["sha256"])
    name = "Tinytorch-sm89-macos-arm64"
    archive = ROOT.parent / (name + ".tar.gz")
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        base = Path(tmp) / name
        runtime = base / "native"
        lib = runtime / "build"
        lib.mkdir(parents=True)
        for f in ("libcuda.dylib", "vector", "gemm", "runtime", "driver"):
            shutil.copy2(OUT / f, lib / f)
        for f in ("libcudart.dylib", "libcublas.dylib"):
            (lib / f).symlink_to("libcuda.dylib")
        for f in ("tinycuda", "preflight.sh", "LICENSE-MACUDA"):
            shutil.copy2(ROOT / f, runtime / f)
        (base / "tinycuda").symlink_to("native/tinycuda")
        (base / "lib").symlink_to("native/build")
        shutil.copy2(ROOT / "README.md", base / "README.md")
        shutil.copytree(ROOT / "firmware", runtime / "firmware")
        for folder, patterns in {
            "sm89_cutlass": ("*.py", "manifest.json", "cubin/*.cubin"),
            "sm89_triton": ("manifest.json", "cubin/*.cubin"),
            "tinytorch": ("*.py",),
            "native/tests": ("*.py", "*.cu", "*.c"),
        }.items():
            for pattern in patterns:
                for path in (ROOT.parent / folder).glob(pattern):
                    target = base / path.relative_to(ROOT.parent)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)
        manifest = json.loads((OUT / "provenance.json").read_text())
        manifest["sha256"] = {Path(k).name: v for k, v in manifest["sha256"].items()}
        manifest["linked"] = [str(Path(k).relative_to(ROOT.parent)) for k in manifest["linked"]]
        (base / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")
        files = [p for p in sorted(base.rglob("*")) if p.is_file() and not p.is_symlink()]
        (base / "SHA256SUMS").write_text(
            "".join(
                f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(base)}\n"
                for p in files
            )
        )
        with tarfile.open(archive, "w:gz", compresslevel=3) as tar:
            tar.add(base, arcname=name)
        print(archive)


if __name__ == "__main__":
    package()
