import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "_dsv41_r2_C"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--build-dir", default=None)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.build_dir:
        build(Path(a.out), Path(a.build_dir), a.verbose)
    else:
        with tempfile.TemporaryDirectory(prefix="dsv41-r2-", dir="/tmp") as tmp:
            build(Path(a.out), Path(tmp), a.verbose)


def build(out: Path, build_dir: Path, verbose: bool) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
    os.environ.setdefault("MAX_JOBS", "8")
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
    os.environ["PATH"] = os.pathsep.join(
        [str(Path(sys.executable).parent), str(Path(os.environ["CUDA_HOME"]) / "bin"), os.environ.get("PATH", "")]
    )
    from torch.utils import cpp_extension

    out.mkdir(parents=True, exist_ok=True)
    build_dir.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-std=c++20"]
    cuda_flags = [
        *flags,
        "--expt-relaxed-constexpr",
        "-lineinfo",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
    ]
    cpp_extension.load(
        name=NAME,
        sources=[str(HERE / "dsv41_r2.cu")],
        extra_cuda_cflags=cuda_flags,
        extra_cflags=flags,
        build_directory=str(build_dir),
        is_python_module=False,
        verbose=verbose,
    )
    shutil.copy2(build_dir / f"{NAME}.so", out / f"{NAME}.abi3.so")
    print("built", out / f"{NAME}.abi3.so", flush=True)


if __name__ == "__main__":
    main()
