# ApplyProximalGradientDescent 算子迁移报告

## 基本信息

| 项 | 值 |
|----|-----|
| 算子名 | apply_proximal_gradient_descent |
| 源路径 | /home/cjl/skills/ops/teams/ops-registry-invoke/ops/apply_proximal_gradient_descent/ |
| 目标路径 | /home/cjl/source_code/ops-nn/experimental/optim/apply_proximal_gradient_descent/ |
| final_op_name | apply_proximal_gradient_descent（无重命名） |
| 算子分类 | optim |
| 目标仓 | ops-nn |
| SOC 版本 | ascend950 (arch35 单架构) |
| 冲突情况 | 无（目标路径下无同名算子） |

## 目录结构（迁移后）

```
apply_proximal_gradient_descent/
├── CMakeLists.txt              # 根 CMakeLists（file GLOB 模板，含 tests 排除）
├── README.md                   # 从源 README 复制
├── examples/
│   └── test_aclnn_apply_proximal_gradient_descent.cpp
├── op_host/
│   ├── CMakeLists.txt          # add_modules_sources 长格式
│   ├── apply_proximal_gradient_descent_def.cpp
│   ├── apply_proximal_gradient_descent_infershape.cpp
│   └── apply_proximal_gradient_descent_tiling.cpp   # 从 op_host/arch35/ 平铺
├── op_kernel/
│   ├── apply_proximal_gradient_descent.cpp          # 从 op_kernel/apply_proximal_gradient_descent_arch35.cpp 重命名
│   ├── apply_proximal_gradient_descent.h            # 从 op_kernel/arch35/ 平铺
│   ├── apply_proximal_gradient_descent_tiling_data.h
│   └── apply_proximal_gradient_descent_tiling_key.h
└── tests/
    └── .gitkeep
```

## 文件变换点

1. **op_host/apply_proximal_gradient_descent_def.cpp**
   - `OpAICoreConfig aicoreConfig950` → `OpAICoreConfig aiCoreConfig`
   - `.ExtendCfgInfo("opFile.value", "apply_proximal_gradient_descent_arch35")` → `"apply_proximal_gradient_descent"`
   - `AddConfig("ascend950", aicoreConfig950)` → `AddConfig("ascend950", aiCoreConfig)`

2. **op_host/apply_proximal_gradient_descent_tiling.cpp**（从 `op_host/arch35/` 平铺）
   - `#include "../../op_kernel/arch35/apply_proximal_gradient_descent_tiling_data.h"` → `#include "../op_kernel/apply_proximal_gradient_descent_tiling_data.h"`
   - `#include "../../op_kernel/arch35/apply_proximal_gradient_descent_tiling_key.h"` → `#include "../op_kernel/apply_proximal_gradient_descent_tiling_key.h"`

3. **op_kernel/apply_proximal_gradient_descent.cpp**（从 `op_kernel/apply_proximal_gradient_descent_arch35.cpp` 重命名）
   - `#include "arch35/apply_proximal_gradient_descent.h"` → `#include "apply_proximal_gradient_descent.h"`
   - 文件头注释 `\file apply_proximal_gradient_descent_arch35.cpp` → `\file apply_proximal_gradient_descent.cpp`，移除 `(arch35)` 后缀

4. **op_host/CMakeLists.txt**（重写）
   - 使用 ops-nn 长格式：
     ```cmake
     add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE apply_proximal_gradient_descent ACLNNTYPE aclnn)
     ```

5. **CMakeLists.txt（根）**（新建）
   - 使用 file GLOB + foreach 标准模板，包含 `if(NOT ENABLE_TEST) list(REMOVE_ITEM CURRENT_DIRS tests)`

6. **op_api 处理**：**省略**。ops-nn experimental/optim 与 loss 等同类参考算子普遍不带 `op_api/` 子目录；aclnn 接口由 op_host 的 `add_modules_sources(... ACLNNTYPE aclnn)` 自动生成。

7. **Copyright + AI 免责声明**：所有迁移目标文件与对应源文件均补全 AI 免责声明块（Copyright 已存在，未变更）。

## 编译 / 安装 / 运行验证

| 步骤 | 命令 | 结果 |
|------|------|------|
| 编译 | `bash build.sh --pkg --experimental --soc=ascend950 --ops=apply_proximal_gradient_descent -j16` | ✅ `Self-extractable archive "cann-ops-nn-custom_linux-x86_64.run" successfully created.` + `[SUCCESS] Build package success!` |
| 安装 | `./build_out/cann-ops-nn-custom_linux-x86_64.run` | ✅ 输出 `SUCCESS`，安装至 `/home/cjl/Ascend/cann-9.0.0/opp/vendors/custom_nn/` |
| 运行样例 | `bash build.sh --experimental --run_example apply_proximal_gradient_descent eager cust --vendor_name=custom` | ✅ `Result: PASS (atol=0.0000100)` + `Run test_aclnn_apply_proximal_gradient_descent success.` |

样例验证（var[2,3], FP32, alpha=0.01, l1=0.001, l2=0.01）：所有 6 个元素 NPU 输出与 golden 误差 < 6e-08，远低于 atol=1e-5。

## 备注

- 源目录未清理。
- 源文件已同步补全 AI 免责声明，Copyright 内容未破坏。
