# Standalone registry-invoke 算子工程模板

由 `scripts/op-scaffold.sh` 实例化到 `op_workspace/<op>/`，占位符替换后即为独立算子工程。
仅靠 `$ASCEND_HOME_PATH`（CANN，`find_package(ASC)`）构建，**无 ops-nn 树依赖**。

## 占位符

| 占位符 | 含义 | ada 示例 |
|---|---|---|
| `gemma_rms_norm_v2` | 算子名 / 目录名 / kernel 入口文件名 / vendor 后缀 | `gemma_rms_norm_v2` |
| `GemmaRmsNormV2` | OpDef 的 `OP_TYPE`（驼峰）| `AdaLayerNorm` |
| `gemma_rms_norm_v2` | `snake(GemmaRmsNormV2)`，= opFile.value = `__global__` 入口名 | `ada_layer_norm` |
| `ascend950` | 目标 SoC | `ascend950` |
| `custom_gemma_rms_norm_v2` | `custom_<op>` 私有 vendor 名 | `custom_gemma_rms_norm_v2` |

## ⚠️ 命名硬约束（错则上板 561108 / kernel 查找失败）

三者必须一致：
- `op_host/<op>_def.cpp` 的 `ExtendCfgInfo("opFile.value", "<snake>")`
- `op_kernel/<op>.cpp` 的 `__global__ __aicore__ void <snake>(...)`
- 即 `<snake>` == `snake(OP_TYPE)`

且 `OpDef` 的 `OP_ADD(<OpType>)` == `op_kernel/CMakeLists.txt` 的 `npu_op_kernel_sources OP_TYPE`。


## 目录约定（CMake 靠约定扫源）

- `op_host/*_def.cpp` / `*_infershape.cpp`：glob 自动纳入。
- `op_host/arch35/*_tiling*.cpp`（ascend950）或 `op_host/arch22/*_tiling*.cpp`：按 SoC glob。
- `op_kernel/<op>.cpp`：kernel 单一入口（**文件名固定 = gemma_rms_norm_v2.cpp**，KERNEL_FILE 不可 glob）。
- `op_kernel/arch35/*.h`：kernel/struct/tiling_key/tiling_struct 头，入口 `#include "arch35/..."` 由 SRC_BASE 解析。
- `op_graph/*_proto.h`：REG_OP，autogen op_proto.cc 据此解析。
- `tiling/*.h`：header-only 自由函数，op_host tiling 与 op_kernel 共享（trap-007 单源复用）。
- `op_api/*.cpp`（可选）：手写 aclnn L2+L0 → `cust_opapi` 库（档B）。**留空则走 autogen aclnn**（档A）。
- `examples/test_aclnn_<op>.cpp`：上板驱动。

## 构建 / 安装 / 上板

```bash
bash build.sh --soc=ascend950                 # 出 build/custom_opp_ubuntu_<arch>.run
bash build/custom_opp_*.run --install-path=$PWD/_install --force   # 装到用户态 vendor（系统目录只读时）
export ASCEND_CUSTOM_OPP_PATH=$PWD/_install/vendors/custom_gemma_rms_norm_v2
# 上板必经设备锁：
bash ../../scripts/device-lock.sh run --label "gemma_rms_norm_v2 npu" -- ./build_example/test_aclnn_gemma_rms_norm_v2
```
