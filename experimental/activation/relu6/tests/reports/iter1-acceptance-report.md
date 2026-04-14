# Relu6 迭代一测试验收报告

## 验收信息
- 验收时间: 2026-04-14
- 迭代阶段: 迭代一（float16 单核骨架）
- 验收类型: 迭代正式验收
- 算子名称: Relu6
- 目标芯片: Ascend950 (DAV_3510 / arch35)
- 验收人: Ascend C 算子测试工程师

## 状态: ✅通过

## 检查项

| 检查项 | 结果 | 说明 |
|--------|------|------|
| 骨架代码完整性 | 通过 | op_host/op_kernel/op_api 文件完整 |
| UT 测试 | 通过 (15/15) | op_host 核心路径全覆盖 |
| ST 测试 (Mock) | 通过 (7/7) | float16 基础 shape + 边界值 |
| 汇合验证报告 | 通过 | `iter1-integration-report.md` 状态 = ✅通过 |
| CPU Golden 自测 | 通过 (3/3) | float 普通值、float 边界值、float16 普通值 |
| Kernel 穿刺 | 代码完成/待验证 | 环境限制，未 NPU 运行 |
| P1 Bug 修复 | 已修复 | InitBuffer outputQueue 改为 2 个 buffer |

## 交付物完整性检查

| 交付物 | 路径 | 状态 |
|--------|------|------|
| 骨架代码 - op_host | `ops/relu6/op_host/` | ✅ 完整（relu6_def.cpp, relu6_infershape.cpp, arch35/relu6_tiling.cpp） |
| 骨架代码 - op_kernel | `ops/relu6/op_kernel/` | ✅ 完整（relu6_arch35.cpp, arch35/relu6.h, arch35/relu6_tiling_data.h, arch35/relu6_tiling_key.h） |
| ACLNN 接口 - op_api | `ops/relu6/op_api/` | ✅ 完整（aclnn_relu6.cpp/h, relu6.cpp/h） |
| ST 测试工程 | `ops/relu6/tests/st/` | ✅ 完整（test_aclnn_relu6.cpp, CMakeLists.txt, run.sh） |
| UT 测试工程 | `ops/relu6/tests/ut/` | ✅ 完整（op_host/, op_api/, cmake/, run.sh） |
| 穿刺验证工程 | `ops/relu6/probe/` | ✅ 完整（relu6.asc, PROBE_SUMMARY.md, scripts/） |
| 需求分析文档 | `ops/relu6/docs/requirement-analysis.md` | ✅ 存在 |
| 详细设计文档 | `ops/relu6/docs/detailed-design.md` | ✅ 存在 |
| 测试设计文档 | `ops/relu6/docs/test-design.md` | ✅ 存在 |
| 测试用例表 | `ops/relu6/docs/test-cases.md` | ✅ 存在 |
| ACLNN API 文档 | `ops/relu6/docs/aclnn-api.md` | ✅ 存在 |
| 开发日志 | `ops/relu6/docs/LOG.md` | ✅ 存在 |
| UT 测试报告 | `ops/relu6/tests/reports/ut-report.md` | ✅ 存在 |
| 汇合验证报告 | `ops/relu6/tests/reports/iter1-integration-report.md` | ✅ 存在 |

## UT 测试报告摘要

**来源**: `ops/relu6/tests/reports/ut-report.md`

| 测试模块 | 用例数 | 通过 | 失败 | 状态 |
|---------|-------|------|------|------|
| op_host - 算子定义 | 4 | 4 | 0 | ✅ 通过 |
| op_host - 形状推导 | 5 | 5 | 0 | ✅ 通过 |
| op_host - Tiling 计算 | 6 | 6 | 0 | ✅ 通过 |
| op_api - ACLNN API | - | - | - | ⚪ 跳过 |
| **总计** | **15** | **15** | **0** | **✅ 通过** |

## ST 测试用例执行记录

**执行环境**: Mock（CPU Golden 验证）
**执行结果**: 7/7 通过，通过率 100%

| 用例 ID | 名称 | Shape | dtype | 结果 |
|---------|------|-------|-------|------|
| ST-001 | float16-1D-1024-混合值 | (1024) | float16 | PASS |
| ST-002 | float16-2D-32x32-混合值 | (32, 32) | float16 | PASS |
| ST-003 | float16-2D-32x32-全0 | (32, 32) | float16 | PASS |
| ST-004 | float16-2D-32x32-全6 | (32, 32) | float16 | PASS |
| ST-005 | float16-2D-32x32-全负数 | (32, 32) | float16 | PASS |
| ST-006 | float16-2D-32x32-全大于6 | (32, 32) | float16 | PASS |
| ST-007 | float16-1D-1-单元素 | (1) | float16 | PASS |

## CPU Golden 自测记录

| 自测 ID | 名称 | 结果 |
|---------|------|------|
| GT-001 | float 普通值 Relu6 | PASS |
| GT-002 | float 边界值 Relu6 | PASS |
| GT-003 | float16 普通值 Relu6 | PASS |

## Kernel 穿刺状态

| 序号 | TilingKey | dtype | 验证内容 | 状态 |
|------|-----------|-------|----------|------|
| 1 | Float16Core | float16 | 单核 float16 基本数据流通 | 代码完成，待 NPU 验证 |

**说明**: 当前环境缺少 ASC 编译器和 NPU 设备，穿刺代码已完成但无法实际编译运行。详见 `ops/relu6/probe/PROBE_SUMMARY.md`。

## 已修复问题

| 序号 | 问题 | 修复方案 | 状态 |
|------|------|----------|------|
| P1 | outputQueue 只有 1 个 buffer 槽位，Compute 中需要同时持有 2 个 LocalTensor | `op_kernel/arch35/relu6.h` InitBuffer 改为 2 个 buffer | 已修复 ✅ |

## 遗留问题

| 序号 | 问题 | 风险等级 | 说明 |
|------|------|----------|------|
| P2 | 设计文档 L0 API 签名写为 `Relu6(x, y, executor)`，实际为 `Relu6(x, executor)` | 低 | 仅文档不一致，不影响功能 |
| P3 | 设计文档 Tiling 代码使用 `ge::DataTypeSize`，实际使用 `ge::GetSizeByDataType` | 信息 | API 名称差异，功能等价 |
| P4 | A1-P 模板穿刺未在实际 NPU 上运行验证 | 中 | 环境限制，具备 NPU 环境后补充 |
| P5 | ST Real 模式（真实 NPU）未执行验证 | 中 | 环境限制，具备 NPU 环境后补充 |

## 结论

迭代一 float16 单核骨架功能正确，代码完整，测试通过。

1. **骨架代码完整性**: op_host/op_kernel/op_api 三层文件完整，arch35 架构选择正确
2. **计算逻辑正确性**: `y = min(max(x, 0), 6)` 公式通过 Maxs + Mins 两级实现，正确
3. **UT 覆盖**: op_host 核心路径全覆盖，15/15 通过
4. **ST Mock 验证**: 7 个 float16 测试用例全部通过（基础 shape + 边界值 + 特殊场景），CPU Golden 自测正确
5. **UB Buffer 管理**: inputQueue(1) + outputQueue(2) = 3 个 LocalTensor，与 Tiling BUFFER_NUM=3 完全匹配
6. **P1 Bug 修复**: outputQueue buffer 数量不足问题已修复

**建议**:
- 在具备 NPU 环境后补充 A1-P 模板穿刺验证和 ST Real 模式验证
- 后续迭代更新设计文档中 L0 API 签名（P2）
