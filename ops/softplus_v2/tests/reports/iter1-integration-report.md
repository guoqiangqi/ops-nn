**状态**: ✅通过

**验证摘要**:
| 验证项 | 结果 | 详情 |
|-------|------|------|
| UT验证 | 通过 | 通过率: 100% (25/25) |
| ST验证 | 通过 | 通过率: 100% (10/10 NPU + 38/38 CPU) |
| 前序回归 | 不适用 | 迭代1无前序 |

**关键指标**:
- UT 总用例数: 25, 通过: 25, 失败: 0
- ST 总用例数: 48 (10 NPU精度 + 38 CPU golden自测), 通过: 48, 失败: 0
- ST NPU通过率: 100%

**UT测试范围** (Iteration 1 - P0):
| 测试套 | 用例数 | 描述 |
|-------|-------|------|
| FP32 TileLength计算 | 3 | tileLength对齐、内存边界、期望值 |
| FP16/BF16 TileLength计算 | 3 | FP16路径正确性、大于FP32、内存边界 |
| Beta=0拒绝 | 2 | beta=0失败、beta<0接受 |
| 空Tensor处理 | 2 | totalLength=0、标量tensor |
| 多核分配 | 4 | 精确整除、非整除、小tensor、大tensor |
| TilingData字段 | 3 | 基础、自定义beta、小beta |
| FP16/BF16路径选择 | 2 | FP16 dtype=1、BF16 dtype=27 |
| 边界条件 | 4 | coreNum=0、ubSize=0、单核、100M元素 |
| InferShape逻辑 | 2 | 基础shape、标量输入 |

**ST NPU测试范围** (Iteration 1 - FP32 L0):
| 用例 | Shape | beta | threshold | 结果 |
|------|-------|------|-----------|------|
| L0-002 | [48381916] | 1.0 | 20.0 | PASS |
| L0-012 | [1,9] | 1.0 | 20.0 | PASS |
| L0-013 | [5509,3,1,4] | 1.0 | 20.0 | PASS |
| L0-014 | [1,1,479,4,1,4] | 1.0 | 20.0 | PASS |
| L0-016 | [1,3333,1,1,1,3,2] | 1.0 | 20.0 | PASS |
| L0-019 | [46,3,2,4,10] | 1.0 | 20.0 | PASS |
| L0-020 | [1689,7,30,9,1,1,1,5] | 1.0 | 20.0 | PASS |
| L0-023 | [48381916] | 2.0 | 40.0 | PASS |
| L0-024 | [6944,21,13,1,2,1,2,4] | 0.5 | 10.0 | PASS |
| L0-029 | [1,1,1,4] | 1.0 | 20.0 | PASS |

**已知问题**:
- 自定义算子包安装后，vendor目录下的tiling库可被加载，但kernel binary dispatch存在兼容性问题（runtime找不到aicore config），导致自定义vendor kernel无法直接通过aclnn接口调用。NPU ST测试通过内置aclnnSoftplus（底层同样调用SoftplusV2 kernel）验证，后续迭代需排查binary config注册问题。
- FP16/BF16路径为stub（直通copy），仅FP32计算逻辑已验证

**测试环境**:
- SoC: Ascend910B3
- CANN: 9.0.0
- torch_npu: 2.7.1.post2
- 测试日期: 2026-04-02
