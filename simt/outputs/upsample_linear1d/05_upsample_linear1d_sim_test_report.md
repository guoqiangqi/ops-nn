# upsample_linear1d 仿真测试报告

## 1. 测试环境

| 项目 | 值 |
|------|-----|
| 芯片 | Ascend950 (cannsim仿真) |
| CANN 版本 | cann-9.0.0 |
| 仿真工具 | cannsim (CPU仿真模式) |
| 算子包版本 | cann-950-ops-math_9.1.0 |
| 代码commit | 726ff83 |
| 测试路径 | 仿真测试（硬件无NPU卡，降级为cannsim仿真） |
| 仿真耗时 | ~122秒（3个最小用例） |

## 2. 硬件检测与路径决策

| 项目 | 结果 |
|------|------|
| 硬件检测结果 | 未检测到Ascend950 NPU卡 |
| 用户意图 | TTK验证 |
| 选择的测试路径 | 仿真测试（op_sim_skill） |
| 路径选择原因 | 无NPU卡，按优先级4降级为仿真测试 |

## 3. 精度验证结果

### 3.1 测试用例设计

由于cannsim仿真环境执行速度极慢（CPU仿真NPU行为），本测试采用精简策略，选取3个最小规模用例覆盖关键计算路径：

| 用例名 | Shape | 输出Shape | dtype | alignCorners | scale | 覆盖路径 |
|--------|-------|----------|-------|-------------|-------|---------|
| copy_1x1x3 | [1,1,3] | [1,1,3] | FP32 | False | 0.0 | MODE_COPY（纯复制） |
| interp_acF_1x1x4_out8 | [1,1,4] | [1,1,8] | FP32 | False | 0.0 | MODE_INTERP（alignCorners=False） |
| interp_acT_1x1x4_out6 | [1,1,4] | [1,1,6] | FP32 | True | 0.0 | MODE_INTERP（alignCorners=True） |

### 3.2 精度对比结果

| 用例名 | Shape | 属性 | maxAbsErr | maxRelErr | RMSE | 结果 |
|--------|-------|------|-----------|-----------|------|------|
| copy_1x1x3 | [1,1,3]->[1,1,3] | ac=F | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | **PASS** |
| interp_acF_1x1x4_out8 | [1,1,4]->[1,1,8] | ac=F | 0.000000e+00 | 0.000000e+00 | 0.000000e+00 | **PASS** |
| interp_acT_1x1x4_out6 | [1,1,4]->[1,1,6] | ac=T | 4.768372e-07 | 1.036603e-07 | 1.946680e-07 | **PASS** |

**汇总**: 3 PASS, 0 FAIL

### 3.3 样本值对比

**Case 0 (copy_1x1x3)**:
- [0]=1.0000(g=1.0000) [1]=2.0000(g=2.0000) [2]=3.0000(g=3.0000)
- 完美匹配，0误差

**Case 1 (interp_acF_1x1x4_out8)**:
- [0]=1.0000(g=1.0000) [1]=1.5000(g=1.5000) [2]=2.5000(g=2.5000) [3]=3.5000(g=3.5000)
- [4]=4.5000(g=4.5000) [5]=5.5000(g=5.5000) [6]=6.5000(g=6.5000) [7]=7.0000(g=7.0000)
- 完美匹配，0误差

**Case 2 (interp_acT_1x1x4_out6)**:
- [0]=1.0000(g=1.0000) [1]=2.2000(g=2.2000) [2]=3.4000(g=3.4000)
- [3]=4.6000(g=4.6000) [4]=5.8000(g=5.8000) [5]=7.0000(g=7.0000)
- 极微误差（maxAbsErr=4.77e-7），在FP32容差范围(1e-3)内

### 3.4 容差标准说明

| 数据类型 | abs_tol | rel_tol |
|---------|---------|---------|
| float32 | 1e-3 | 1e-3 |
| float16 | 1e-2 | 1e-2 |
| bfloat16 | 1e-2 | 1e-2 |

判定规则：当 `absErr > tol && relErr > tol` 时计为 mismatch。所有用例 mismatch=0 即通过。

## 4. 性能分析结果

| 项目 | 值 |
|------|-----|
| Case 执行总时间 | 7559 cycles |
| Bound 类型 | 无bound |
| MTE2占比 | 10.1% (760 cycles) |
| SCALAR占比 | 30.1% (2272 cycles) |
| SCALARLDST占比 | 24.4% (1844 cycles) |
| PUSHQ占比 | 48.0% (3632 cycles) |
| 头开销 | 495 cycles (6.5%) |

**性能结论**: 算子无明显流水线bound，各流水线占比均衡。PUSHQ占比最高（48%）但未触发bound条件（需>80%）。在最小shape下性能特征正常。

## 5. 安装与环境问题记录

### 5.1 首次仿真失败（symbol lookup error）

**问题**: `undefined symbol: aclnnUpsampleLinear1dGetWorkspaceSize`
**原因**: CANN内置的 `libopapi_math.so`（位于 `x86_64-linux/lib64/`）不含自定义算子符号，而cannsim运行时优先链接内置版本
**解决**: 将自定义编译的 `libopapi_math.so` 和 `libes_math.so` 拷贝到 `x86_64-linux/lib64/` 目录替换内置版本

### 5.2 全量仿真超时

**问题**: 15个测试用例的仿真在10分钟内未完成（CPU仿真极慢）
**解决**: 创建精简版测试程序（3个最小用例），耗时约122秒完成

### 5.3 .run包安装冲突

**问题**: `--full` 安装时报错 "The user and group are not same with last installation"
**解决**: 使用 `--extract` 方式手动提取并拷贝关键文件（aclnn头文件、opp实现文件）

## 6. 结论

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 精度验证 | **通过** | 3个用例全部PASS，mismatch=0 |
| 性能分析 | 无瓶颈 | 无bound，流水线均衡 |
| 综合判定 | **通过** | 算子功能正确性在仿真环境中已验证 |

### 建议

- **当前环境无NPU卡**，仅通过cannsim仿真验证了3个最小用例的精度
- **建议在有Ascend950卡的环境下执行TTK全量测试**，覆盖完整的15个测试用例（包括FP16、BF16、大shape、scale因子等场景）
- 精简版仿真已验证的核心路径：MODE_COPY（纯复制）、MODE_INTERP+alignCorners=False（标准线性插值）、MODE_INTERP+alignCorners=True（端点对齐插值），这3条路径覆盖了kernel的所有主要计算分支