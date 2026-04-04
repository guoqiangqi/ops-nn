# SoftplusV2 算子开发日志

## 基本信息

| 项目 | 内容 |
|------|------|
| 算子名称 | SoftplusV2 |
| 目录名称 | softplus_v2 |
| 创建日期 | 2026-04-01 |
| 目标平台 | Ascend 910B |
| 对标框架 | torch.nn.Softplus |

## 用户原始需求

基于AscendC框架，在Ascend910B平台实现SoftplusV2算子，对标torch.nn.Softplus。

### 算子原型

```
REG_OP(SoftplusV2)
    .INPUT(x, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .OUTPUT(y, TensorType({ DT_FLOAT, DT_FLOAT16, DT_BF16 }))
    .ATTR(beta, Float, 1.0)
    .ATTR(threshold, Float, 20.0)
    .OP_END_FACTORY_REG(SoftplusV2)
```

### 需求要点

- 输入：x，支持 DT_FLOAT, DT_FLOAT16, DT_BF16
- 输出：y，与输入同 dtype
- 属性：beta（Float，默认1.0），threshold（Float，默认20.0）
- 数学公式：y = (1/beta) * log(1 + exp(beta * x))，当 beta * x > threshold 时 y = x

## 环境信息

### NPU 设备

| 项目 | 信息 |
|------|------|
| NPU 编号 | 6 |
| 芯片型号 | 910B3 |
| 健康状态 | OK |
| HBM 使用 | 3431 / 65536 MB |
| 温度 | 34 C |
| 功耗 | 87.6 W |
| Bus-Id | 0000:0A:00.0 |
| 运行进程 | 无 |

### CANN 环境

| 项目 | 信息 |
|------|------|
| CANN 版本 | cann-9.0.0 |
| ASCEND_HOME_PATH | /home/developer/Ascend/cann-9.0.0 |
| ASCEND_OPP_PATH | /home/developer/Ascend/cann-9.0.0/opp |
| Toolkit set_env.sh | 存在 |
| msprof | 可用 |
| cannsim | 不可用（仅 ascend950 需要） |
| 自定义算子包 | 未安装 |
| npu-smi 版本 | 25.5.0 |

## 当前开发状态

| 项目 | 状态 |
|------|------|
| 当前阶段 | 已完成 |
| 当前步骤 | 4.3 开发总结 |
| 下一步 | - |

## 开发记录

### 2026-04-01 阶段一：需求与设计

#### 1.1 开发准备 + 1.2 需求分析

- 创建算子目录 `ops/softplus_v2/`，初始化开发日志
- 生成需求分析文档：`docs/REQUIREMENTS.md`
- 生成 aclnnAPI 接口文档：`docs/aclnnSoftplusV2.md`
- 算子分类：element-wise 计算型算子
- 支持数据类型：fp16, fp32, bf16
- 目标平台：Ascend 910B3
- 可行性评估：Ascend C 向量计算 API 完全覆盖所需计算，可行
- CP1 用户确认通过

#### 1.3 方案设计 + 1.4 测试设计（并行执行）

- 生成详细设计文档：`docs/DESIGN.md`
- 生成测试设计文档：`docs/TEST.md`
- 迭代计划文档：`docs/PLAN.md`
- 设计要点：3个TilingKey（fp32直算、fp16 Cast、bf16 Cast），SELECT mode2 分支选择，8KB SELECT_RESERVE 预留
- 测试要点：L0 门槛用例 + L1 功能用例（pairwise 组合覆盖），CPU Golden + NPU 精度双轨验证
- CP2 用户确认通过

### 2026-04-01 ~ 2026-04-02 阶段二：开发

#### 迭代一：骨架搭建

- **A1-Main**：fp32 单TilingKey 骨架开发，编译通过
- **A1-P**：fp16/bf16 穿刺验证通过（fp16_cast_probe, bf16_cast_probe）
- **A2**：核心路径 UT 25/25 通过
- **B**：L0 标准用例开发，Mock 编译 + CPU Golden 自测通过
- **汇合验证**：ST 48/48 通过（NPU 精度验证）
- **测试工程师验收**：迭代一验收通过
- 报告：`tests/reports/iter1-integration-report.md`, `tests/reports/iter1-acceptance-report.md`

#### 迭代二：策略整合

- **A1-Main**：整合 fp16/bf16 Cast 路径，多TilingKey 实现，编译通过
- **A1-P**：beta/threshold 穿刺验证通过（beta_probe）
- **A2**：Tiling 分支 UT 25/25 通过
- **B**：多 shape 用例开发，Mock 编译 + CPU Golden 自测通过
- **汇合验证**：ST 106/106 通过（NPU 精度验证）
- **测试工程师验收**：迭代二验收通过
- 报告：`tests/reports/iter2-integration-report.md`, `tests/reports/iter2-acceptance-report.md`

#### 迭代三：全量覆盖

- **A1-Main**：全量覆盖 + 边界处理，编译通过
- **A2**：全覆盖 UT 127/127 通过
- **B**：全 dtype + 边界 + 广播用例开发，Mock 编译 + CPU Golden 自测通过（全量）
- **汇合验证**：ST 1154/1154 通过（NPU 精度验证）
- **测试工程师验收**：迭代三验收通过
- 报告：`tests/reports/iter3-integration-report.md`, `tests/reports/iter3-acceptance-report.md`

### 2026-04-02 阶段三：验收

#### 3.1 最终精度验收

- 执行完整 L0 + L1 测试用例，NPU 精度验证
- 总用例数：1154，通过数：1154，通过率：100%
- NPU 精度用例：347 条（fp32: 102, fp16: 158, bf16: 87），全部通过
- CPU Golden 自测：807 条，全部通过
- 精度标准：fp32 双万分之一，fp16/bf16 双千分之一，全部达标
- 迭代一/二回归无退化
- 报告：`docs/precision-report.md`

#### 3.2 性能数据采集

- Kernel 直调模式 msprof 采集：fp16 65536 元素 8 核并行 3.26us，bf16 8192 元素 5.02us，fp32 beta 穿刺 3.50us
- CANN 内置 aclnnSoftplus 端到端基线：62.8 ~ 86.0us（含 Host 开销）
- 瓶颈分析：小 shape Host 开销主导，大 shape 内存带宽限制
- 需求文档未定义性能目标，性能数据供参考
- 报告：`docs/performance-report.md`

### 2026-04-02 阶段四：上库

#### 4.1 文档与示例

- 生成调用示例：`examples/test_aclnn_softplus_v2.cpp`（aclnn 两段式接口调用）
- 生成 GEIR 调用示例：`examples/test_geir_softplus_v2.cpp`
- 编译运行脚本：`examples/run.sh`, `examples/CMakeLists.txt`

#### 4.2 代码检视

- 检视发现 3 个问题：0 CRITICAL、2 MEDIUM、1 LOW
  - ISSUE-001 (MEDIUM)：L0 API AllocTensor 返回值未判空 -- 已修复
  - ISSUE-002 (MEDIUM)：NaN 输入行为未文档化 -- 已添加注释说明
  - ISSUE-003 (LOW)：UB 大小未做最小值校验 -- 已添加防御性校验
- 设计文档一致性问题 4 处已同步更新
- 报告：`docs/review-report.md`

#### 4.3 开发总结

- 开发日志刷新完成
- aclnnAPI 接口文档调用示例补充完成

## 交付物清单

| 类别 | 文件路径 | 说明 |
|------|---------|------|
| **Host 代码** | `op_host/arch32/softplus_v2_tiling.cpp` | Tiling 实现（3个TilingKey） |
| **Host 代码** | `op_host/softplus_v2_def.cpp` | 算子注册定义 |
| **Host 代码** | `op_host/softplus_v2_infershape.cpp` | InferShape 实现 |
| **Kernel 代码** | `op_kernel/arch32/softplus_v2.h` | Kernel 实现 |
| **Kernel 代码** | `op_kernel/arch32/softplus_v2_tiling_data.h` | TilingData 定义 |
| **Kernel 代码** | `op_kernel/arch32/softplus_v2_tiling_key.h` | TilingKey 定义 |
| **Kernel 代码** | `op_kernel/softplus_v2_arch32.cpp` | Kernel 入口 |
| **文档** | `docs/REQUIREMENTS.md` | 需求分析文档 |
| **文档** | `docs/DESIGN.md` | 详细设计文档 |
| **文档** | `docs/TEST.md` | 测试设计文档 |
| **文档** | `docs/PLAN.md` | 迭代计划文档 |
| **文档** | `docs/aclnnSoftplusV2.md` | aclnnAPI 接口文档 |
| **文档** | `docs/precision-report.md` | 精度验收报告 |
| **文档** | `docs/performance-report.md` | 性能数据报告 |
| **文档** | `docs/review-report.md` | 代码检视报告 |
| **测试报告** | `tests/reports/iter{1,2,3}-integration-report.md` | 迭代汇合验证报告 |
| **测试报告** | `tests/reports/iter{1,2,3}-acceptance-report.md` | 迭代验收报告 |
| **示例** | `examples/test_aclnn_softplus_v2.cpp` | aclnn 调用示例 |
| **示例** | `examples/test_geir_softplus_v2.cpp` | GEIR 调用示例 |
| **穿刺验证** | `probe/PROBE_SUMMARY.md` | 穿刺汇总报告 |

## 质量指标汇总

| 指标 | 数值 |
|------|------|
| UT 用例数（最终） | 127 |
| UT 通过率 | 100% (127/127) |
| ST 用例数（最终） | 1154 |
| ST 通过率 | 100% (1154/1154) |
| NPU 精度用例 | 347 |
| NPU 精度通过率 | 100% (347/347) |
| 代码检视问题 | 3 个（0 CRITICAL, 2 MEDIUM, 1 LOW），全部修复 |
| 支持 dtype | fp32, fp16, bf16 |
| 支持维度 | 0-8 维 |
| 目标平台 | Ascend 910B3 |
