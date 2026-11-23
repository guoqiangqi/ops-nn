"""Build/install the operator-local host adapter; CPU-only, no NPU execution."""
import os,pathlib,json,shutil
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"]="0"
jobs=int(os.environ.get("MAX_JOBS","32"))
assert 1<=jobs<=32,"Set MAX_JOBS<=32 explicitly for this single-source extension"
os.environ["MAX_JOBS"]=str(jobs)
os.environ["CMAKE_BUILD_PARALLEL_LEVEL"]=str(jobs)
mem=dict(line.split(":",1) for line in pathlib.Path("/proc/meminfo").read_text().splitlines())
available=int(mem["MemAvailable"].split()[0])*1024
print(json.dumps(dict(cpu_count=os.cpu_count(),load=os.getloadavg(),available_memory_bytes=available,build_jobs=jobs)),flush=True)
assert available>=4*1024**3,"Insufficient available memory;wait before building"
import torch,torch_npu
assert not torch.npu.is_initialized(),"Build in a fresh CPU-only Python process"
from torch.utils.cpp_extension import load
root=pathlib.Path(__file__).resolve().parent
build=root/"native_build";build.mkdir(exist_ok=True)
npu=pathlib.Path(torch_npu.__file__).resolve().parent
module=load(name="megamoe_format50_owner080",sources=[str(root/"src/format50_owner080.cpp")],
 extra_include_paths=[str(npu/"include")],extra_cflags=["-O2","-std=c++17"],
 extra_ldflags=["-L"+str(npu/"lib"),"-ltorch_npu","-Wl,-rpath,"+str(npu/"lib")],
 build_directory=str(build),with_cuda=False,verbose=True)
assert not torch.npu.is_initialized()
install=root/"src/_native";install.mkdir(exist_ok=True)
shutil.copy2(module.__file__,install/"megamoe_format50_owner080.so")
print("Installed",install/"megamoe_format50_owner080.so")
