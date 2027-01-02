import hashlib
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / ".build"
MACUDA = BUILD / "macuda"
SMI_MEMORY_STATE = BUILD / "smi-memory"
MACUDA_URL = "https://github.com/Davinchy/macuda.git"
MACUDA_COMMIT = "e797e313654ad1c7dd86d60667751ab3872c3a12"
CUDA_REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
CUDA_ARCHIVES = (
    ("cuda_cudart/linux-sbsa/cuda_cudart-linux-sbsa-13.0.96-archive.tar.xz",
     "e2c78564330a09d890f98a066a2082a32c78256ffcc6bccca1696bd2abbaf445"),
    ("cuda_crt/linux-sbsa/cuda_crt-linux-sbsa-13.0.88-archive.tar.xz",
     "c03b92941ba7bf58a4992231ceb572477784ef450ce678f6545bed02392cae50"),
)


def prepare_macuda():
    MACUDA.mkdir(parents=True, exist_ok=True)
    git = ["git", "-C", MACUDA]
    if not (MACUDA / ".git").exists():
        subprocess.run([*git, "init", "--quiet"], check=True)
    head = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], text=True, capture_output=True)
    if head.returncode != 0:
        subprocess.run([*git, "fetch", "--depth=1", MACUDA_URL, MACUDA_COMMIT], check=True)
        subprocess.run([*git, "checkout", "--detach", MACUDA_COMMIT], check=True)
    elif head.stdout.strip() != MACUDA_COMMIT:
        raise RuntimeError(f"{MACUDA} is at a different revision. Use --macuda to select a local checkout.")


def prepare_headers():
    redist = BUILD / "redist"
    redist.mkdir(exist_ok=True)
    include = BUILD / "cuda" / "include"
    with tempfile.TemporaryDirectory(dir=BUILD) as temporary:
        staging = Path(temporary)
        for path, digest in CUDA_ARCHIVES:
            archive = redist / Path(path).name
            if not archive.is_file():
                download = staging / archive.name
                subprocess.run(["curl", "-fsSL", "--retry", "3", "--max-time", "90",
                                CUDA_REDIST + path, "-o", download], check=True)
            else:
                download = archive
            with download.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"CUDA archive SHA-256 mismatch: {download}")
            if download != archive:
                download.replace(archive)
            with tarfile.open(archive) as source:
                headers = (member for member in source if member.name.split("/")[1:2] == ["include"])
                source.extractall(staging, members=headers, filter="data")
            shutil.copytree(staging / archive.name.removesuffix(".tar.xz") / "include", include,
                            dirs_exist_ok=True)


def compile_bridge(macuda):
    shim = macuda / "cuda-shim"
    if not (shim / "include" / "tinynv.h").is_file():
        raise RuntimeError(f"macuda source missing from {macuda}. Run python3 run.py bootstrap first.")
    include = BUILD / "cuda" / "include"
    if not (include / "crt" / "host_defines.h").is_file():
        raise RuntimeError("CUDA headers are missing. Run python3 run.py bootstrap first.")
    driver = shim / "libtinynv"
    subprocess.run(["make", "-C", driver, "build/libtinynv.a"], check=True)

    guest = BUILD / "aarch64-linux-gnu"
    guest.mkdir(parents=True, exist_ok=True)
    common = ["-std=c11", "-O2", "-Wall", "-Wextra", "-Werror"]
    subprocess.run(["xcrun", "clang", *common, "-I", shim / "include",
                    ROOT / "remote-driver" / "server.c", driver / "build" / "libtinynv.a",
                    "-lc++", "-o", BUILD / "macuda-driverd"], check=True)
    subprocess.run(["xcrun", "clang", *common, "-I", shim / "include",
                    ROOT / "smi_probe.c", driver / "build" / "libtinynv.a",
                    "-lc++", "-o", BUILD / "macuda-smi-probe"], check=True)
    guest_compiler = ["zig", "cc", "-target", "aarch64-linux-gnu", *common,
                      "-fPIC", "-shared", "-I", include]
    subprocess.run([*guest_compiler, "-Wl,-soname,libcuda.so.1", ROOT / "remote-driver" / "libcuda.c",
                    "-pthread", "-o", guest / "libcuda.so.1"], check=True)
    (guest / "libcuda.so").unlink(missing_ok=True)
    (guest / "libcuda.so").symlink_to("libcuda.so.1")
    subprocess.run([*guest_compiler, "-Wl,-z,defs", ROOT / "runtime.c", "-L", guest,
                    "-lcuda", "-o", BUILD / "libmacuda-runtime.so"], check=True)
    shutil.copyfile(shim / "libtinycudart" / "copy1d.sm_86.cubin", BUILD / "copy1d.sm_86.cubin")


def bootstrap(macuda):
    if macuda == MACUDA:
        prepare_macuda()
    if not (macuda / "cuda-shim" / "libtinynv" / "Makefile").is_file():
        raise RuntimeError(f"macuda source missing from {macuda}")
    prepare_headers()
    subprocess.run(["sh", "cuda-shim/libtinynv/tools/fetch_firmware.sh"], cwd=macuda, check=True)
    compile_bridge(macuda)
