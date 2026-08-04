# apply_ftrl PTA — 直调流程单一实现 + PyTorch Adapter

本目录是 `ApplyFtrl` **kernel 直调流程的唯一实现**。历史上 `examples/kernel_direct_apply_ftrl/`
与 `tests/st/` 各自维护了一份几乎相同的 `op_host` / `op_kernel` 直调代码；现已收敛到这里，
两者直接引用本目录的 `.asc` 源，不再拷贝。

## 目录

```
pta/
├── op_kernel/apply_ftrl_direct_kernel.asc   # 3 dtype __global__ 入口（直接 #include 生产 apply_ftrl_regbase.h）
├── op_host/
│   ├── apply_ftrl_launch.h                   # 共享契约：dtype 枚举 + tiling builder + ApplyFtrlDirectLaunch 声明
│   ├── apply_ftrl_launch.asc                 # ApplyFtrlDirectLaunch：唯一含 bisheng <<<>>> 的 TU（C ABI）
│   ├── apply_ftrl_direct.asc                 # CLI 直调 harness main（example/ST 共用）
│   └── data_utils.h                          # bin 读写
├── pybind/apply_ftrl_pta.cpp                 # PyTorch Adapter：torch_npu device tensor → ApplyFtrlDirectLaunch
├── scripts/smoke_test.py                     # pybind NPU 冒烟（vs numpy golden，fp32）
├── CMakeLists.txt                            # 产出 apply_ftrl_direct(CLI) + apply_ftrl_pta.so
└── build.sh
```

## 设计要点

- **单一 launch 语法 TU**：只有 `op_host/apply_ftrl_launch.asc` 含 `kernel<<<>>>` 发射语法（bisheng 编译）。
  它导出 `extern "C" ApplyFtrlDirectLaunch(...)`（参数全为 `void*` / POD），使 pybind 侧可用普通 g++
  编译、直接以 `torch_npu` 张量的 `data_ptr()` + 当前 NPU stream 驱动生产 kernel。
- **example / ST 只使用**：二者 CMake 直接编译 `../../pta/op_host/{apply_ftrl_direct,apply_ftrl_launch}.asc`
  + `../../pta/op_kernel/apply_ftrl_direct_kernel.asc`，各自保留自己的数据生成 / 校验脚本。
- **架构**：`--npu-arch=dav-3510`（Ascend950PR / arch35），生产 RegBase kernel 头仅在 device pass。

## 构建

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
bash build.sh              # CLI + pybind .so
bash build.sh --smoke      # 额外跑 pybind NPU 冒烟
bash build.sh --no-pybind  # 仅 CLI（不依赖 torch）
```

## PyTorch 用法

```python
import torch, torch_npu, apply_ftrl_pta
var    = torch.rand(1024, device="npu:0")
accum  = torch.rand(1024, device="npu:0") + 0.1
linear = torch.rand(1024, device="npu:0")
grad   = torch.rand(1024, device="npu:0")
def s(x): return torch.tensor([x], dtype=torch.float32, device="npu:0")
# var/accum/linear 原地更新；返回 var_out(==更新后的 var)
var_out = apply_ftrl_pta.apply_ftrl(var, accum, linear, grad,
                                    s(0.01), s(0.05), s(0.02), s(-0.5), ubFormer=0)
```

支持 dtype：`float32 / float16 / bfloat16`（var/accum/linear/grad 同 dtype，1-D 连续，元素数一致）。
