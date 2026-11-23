"""Build the Format50 host adapter without executing an NPU kernel."""

import argparse
import json
import os
from pathlib import Path
import shutil


def main():
    sample = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=sample / "native_build")
    parser.add_argument("--output-dir", type=Path, default=sample / "src" / "_native")
    args = parser.parse_args()

    jobs = int(os.environ.get("MAX_JOBS", "32"))
    if not 1 <= jobs <= 32:
        raise ValueError("MAX_JOBS must be between 1 and 32")
    os.environ.update(
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        MAX_JOBS=str(jobs),
        CMAKE_BUILD_PARALLEL_LEVEL=str(jobs),
    )
    memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    available = int(memory["MemAvailable"].split()[0]) * 1024
    print(json.dumps(dict(cpu_count=os.cpu_count(), load=os.getloadavg(),
                          available_memory_bytes=available, build_jobs=jobs)), flush=True)
    if available < 4 * 1024**3:
        raise RuntimeError("Insufficient available memory to build the Format50 host adapter")

    import torch
    import torch_npu
    from torch.utils.cpp_extension import load

    if torch.npu.is_initialized():
        raise RuntimeError("Build the Format50 host adapter in a fresh CPU-only process")
    build_dir = args.build_dir.resolve()
    build_dir.mkdir(parents=True, exist_ok=True)
    npu = Path(torch_npu.__file__).resolve().parent
    module = load(
        name="megamoe_format50_owner080",
        sources=[str(sample / "src" / "format50_owner080.cpp")],
        extra_include_paths=[str(npu / "include")],
        extra_cflags=["-O2", "-std=c++17"],
        extra_ldflags=[f"-L{npu / 'lib'}", "-ltorch_npu", f"-Wl,-rpath,{npu / 'lib'}"],
        build_directory=str(build_dir),
        with_cuda=False,
        verbose=True,
    )
    if torch.npu.is_initialized():
        raise RuntimeError("The Format50 host adapter build initialized the NPU")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "megamoe_format50_owner080.so"
    shutil.copy2(module.__file__, output)
    print("Installed", output)


if __name__ == "__main__":
    main()
