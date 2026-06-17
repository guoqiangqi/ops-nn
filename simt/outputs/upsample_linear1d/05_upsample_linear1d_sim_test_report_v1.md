# upsample_linear1d 仿真测试报告

## 1. 测试环境

| 项目 | 值 |
|------|-----|
| 芯片 | Ascend950（仿真模式） |
| CANN 版本 | cann-9.0.0 |
| 仿真工具 | cannsim |
| 算子仓库 | ops_math_skeleton（commit: 5e7941e） |
| 测试路径 | 仿真测试（硬件检测：未发现 Ascend950 NPU 卡） |
| 测试日期 | 2026-06-08 |

## 2. 测试路径决策

| 优先级 | 条件 | 决策 |
|--------|------|------|
| 用户声明 | "TTK验证" / 上板测试 | 用户意图走上板测试 |
| 硬件检测 | `npu-smi info` 无 Ascend950 | NPU_NOT_FOUND |
| 最终决策 | 未检测到 Ascend950 | **降级为仿真测试** |

## 3. 环境准备

### 3.1 CMakeLists.txt 修复
- **问题**: 原始 `ACLNNTYPE=aclnn_exclude`，不会生成 `aclnn_upsample_linear1d.h` 头文件
- **修复**: 将 `ACLNNTYPE` 从 `aclnn_exclude` 改为 `aclnn`
- **影响**: 使仿真测试程序可以调用 `aclnnUpsampleLinear1dGetWorkspaceSize` 和 `aclnnUpsampleLinear1d` 接口

### 3.2 编译尝试
- **不带 --pkg 编译**: ✅ 成功，生成了 `aclnn_upsample_linear1d.h`、`libopapi_math.so` 等产物
- **带 --pkg 编译**: ❌ 失败

### 3.3 --pkg 编译失败根因
- **直接原因**: diou 算子的 `diou_binary.json` 未生成，导致 `cp` 命令失败
- **影响范围**: binary compile 阶段中断，upsample_linear1d 的 kernel binary 未编译
- **根本原因**: diou 算子是仓库中的预存问题，其 binary 配置生成机制存在缺陷

### 3.4 手动安装
- 成功手动安装 `aclnn_upsample_linear1d.h` 到 CANN 头文件目录
- 成功手动安装 `libopapi_math.so`（包含 `aclnnUpsampleLinear1d` 符号）
- 但 kernel binary（.o 和 .json 文件）无法手动安装（需要 `asc_opc` 编译生成）

## 4. 仿真测试结果

### 4.1 测试程序
- **文件路径**: `/home/zhongheng/code/gen_simt_code/ops_math_skeleton/custom/upsample_linear1d/examples/test_aclnn_upsample_linear1d_st.cpp`
- **测试用例**: 15个（覆盖 FP32/FP16/BF16, alignCorners=True/False, MODE_COPY/MODE_INTERP, scale/outputSize, 不同 shape 等）
- **Golden 函数**: C++ 实现，完全匹配 kernel 逻辑（rwidth/srcOffset 计算、线性插值、MODE_COPY 分支）
- **编译**: ✅ 成功链接所有必要库

### 4.2 cannsim 仿真执行

| 用例 | aclnn GetWorkspaceSize | aclnn UpsampleLinear1d | 状态 |
|------|----------------------|----------------------|------|
| 所有15个用例 | 返回 0（workspaceSize=0） | 返回 561000 | **FAIL** |

**错误码 561000 分析**: 该错误码指示算子在仿真环境中执行失败。根本原因是 kernel binary 未编译安装，cannsim 无法加载并模拟算子 kernel 的执行。

### 4.3 精度验证结果

由于 `aclnnUpsampleLinear1d` 返回 561000，所有测试用例均无法获取实际输出数据，**无法完成精度对比**。

| 用例名 | Shape | dtype | outputSize | alignCorners | 实际输出 | Golden | maxAbsErr | maxRelErr | 结果 |
|--------|-------|-------|------------|-------------|---------|--------|-----------|-----------|------|
| basic_fp32_acF_2x3x5 | [2,3,5] | FP32 | 10 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| basic_fp32_acT_1x2x4 | [1,2,4] | FP32 | 8 | True | N/A | 已计算 | N/A | N/A | **FAIL** |
| copy_mode_2x3x6 | [2,3,6] | FP32 | 6 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| fp16_acF_1x2x8 | [1,2,8] | FP16 | 16 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| large_4x3x32 | [4,3,32] | FP32 | 64 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| scale_2x1x10_s2 | [2,1,10] | FP32 | - | False(s=2.0) | N/A | 已计算 | N/A | N/A | **FAIL** |
| min_shape_1x1x1 | [1,1,1] | FP32 | 3 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| downsample_2x2x8 | [2,2,8] | FP32 | 4 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| random_3x4x16 | [3,4,16] | FP32 | 32 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| acT_2x2x5_out9 | [2,2,5] | FP32 | 9 | True | N/A | 已计算 | N/A | N/A | **FAIL** |
| upsample4x_1x2x10 | [1,2,10] | FP32 | 40 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| acT_scale_2x1x5 | [2,1,5] | FP32 | - | True(s=3.0) | N/A | 已计算 | N/A | N/A | **FAIL** |
| neg_input_2x2x6 | [2,2,6] | FP32 | 12 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| bf16_acF_1x2x4 | [1,2,4] | BF16 | 8 | False | N/A | 已计算 | N/A | N/A | **FAIL** |
| smallNC_1x1x100 | [1,1,100] | FP32 | 200 | False | N/A | 已计算 | N/A | N/A | **FAIL** |

**汇总**: 0 PASS, 15 FAIL

## 5. 失败归因

### 5.1 根因链条

```
npu-smi 检测无 Ascend950 NPU → 降级为仿真测试路径
→ 需要编译安装算子包（--pkg 模式） → diou 算子 binary.json 生成失败
→ build.sh --pkg 编译中断 → upsample_linear1d kernel binary 未编译
→ 手动安装缺少 kernel binary → cannsim 无法加载 kernel → 561000 错误
```

### 5.2 关键阻塞点

| 阻塞点 | 描述 | 影响 |
|--------|------|------|
| diou binary.json 缺失 | diou 算子的 binary 配置文件无法生成（仓库预存问题） | 阻塞 --pkg 编译 |
| kernel binary 未编译 | upsample_linear1d 的 asc_opc 编译产物（.o/.json）未生成 | 阻塞仿真执行 |
| CMakeLists.txt aclnn_exclude | 原始配置不生成 aclnn 头文件 | 阻塞测试程序编译（已修复） |

### 5.3 diou 问题详情

diou 算子是 ops_math_skeleton 仓库中的另一个算子，其 `gen` 目录在 binary 配置生成阶段始终为空。这与 diou 的 op_proto 定义或 tiling 机制有关，不是 upsample_linear1d 的问题。但 cmake 构建系统的 `file(GLOB)` 机制自动包含所有子目录，导致 diou 的构建失败阻塞了整个仓库的 --pkg 打包流程。

## 6. 建议

1. **修复 diou 算子**: 解决 diou binary.json 生成问题（检查其 op_proto 定义是否正确）
2. **单独编译**: 考虑修改构建系统支持按算子单独编译打包（排除有问题的算子）
3. **恢复 ACLNNTYPE**: 测试完成后将 CMakeLists.txt 恢复为 `aclnn_exclude`（避免影响其他流程）
4. **TTK 验证**: 建议在有 Ascend950 NPU 卡的环境中执行 TTK 上板测试
5. **手动 kernel 编译**: 可尝试手动调用 `asc_opc` 编译 upsample_linear1d 的 kernel binary，然后继续仿真测试

## 7. 产出文件

| 文件 | 路径 | 状态 |
|------|------|------|
| 仿真测试程序 | `ops_math_skeleton/custom/upsample_linear1d/examples/test_aclnn_upsample_linear1d_st.cpp` | ✅ 已创建 |
| cannsim 日志 | `logs/cannsim.log` | ✅ 已记录（15个用例全部 561000） |
| CMakeLists.txt 修改 | `ACLNNTYPE: aclnn_exclude → aclnn` | ⚠️ 需恢复 |
| 测试报告 | `outputs/upsample_linear1d/05_upsample_linear1d_sim_test_report.md` | ✅ 本文件 |

## 8. 结论

- **精度验证**: 未通过（0/15 PASS）
- **失败原因**: kernel binary 未编译安装，cannsim 无法执行算子
- **根本原因**: --pkg 编译被 diou 算子阻塞
- **综合判定**: **未通过**（环境阻塞，非算子逻辑问题）

> 注：本次仿真测试失败并非 upsample_linear1d 算子本身的功能问题，而是构建环境的依赖问题。建议在有 NPU 卡的环境中直接执行 TTK 上板测试验证算子功能。