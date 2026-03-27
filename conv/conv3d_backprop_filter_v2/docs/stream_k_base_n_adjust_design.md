# Conv3D DW StreamK N 方向基本块调整详细设计

## 1. 概述

### 1.1 问题背景
在 Conv3D Backprop Filter V2 的 StreamK 分块中，存在核心利用率不足的问题。当 `totalCnt` 落在 `(core_num/2, core_num)` 区间时，只有 `totalCnt` 个核参与计算。若 `baseN` 偏大导致 `nBlockCnt` 偏小，核心利用率不足。

### 1.2 设计目标
通过调整 `baseN`（减小 `singleCoreN`）增加 `nBlockCnt`，使 `totalCnt` 尽可能接近 `core_num`（但不超过），提升核心利用率。

### 1.3 相关文件
- 源文件：`conv/conv3d_backprop_filter_v2/op_host/op_tiling/arch35/conv3d_backprop_filter_v2_stream_k_tiling.cpp`
- 方法：`AdjustSmallCaseBaseBlockForSingleCoreN`

## 2. 需求分析

### 2.1 准入条件
- `blockBaseN >= blockBaseM`（调整前的条件，满足才进入 N 方向调整流程）

### 2.2 约束条件
| 序号 | 约束条件 | 说明 |
|------|----------|------|
| 1 | `blockBaseN` 必须是 `kh * kw * BLOCK_CUBE` 的整数倍 | 数据对齐要求 |
| 2 | 调整后的基本块不能超过 L0C 缓存大小 | 硬件资源限制 |
| 3 | 调整后的配置必须满足 L1 缓存有效性 | `IsCurBlockL1Invalid()` 返回 false |
| 4 | 调整后的 `totalCnt` 不能超过 `core_num` | 分核限制 |

### 2.3 现有代码问题
1. 找到第一个满足条件的配置即停止，没有遍历所有可能配置
2. 可能错过使 `totalCnt` 更接近 `core_num` 的最优解

## 3. 算法设计

### 3.1 算法流程图

```
开始
  │
  ├─► 计算 hkwkc0 = kh * kw * BLOCK_CUBE
  │
  ├─► 计算 nCntMax（考虑核心数限制）
  │
  ├─► 初始化最优配置：
  │     bestTotalCnt = currentTotalCnt
  │     bestSingleCoreN = currentSingleCoreN
  │     bestBlockBaseK = currentBlockBaseK
  │     bestDbL0C = currentDbL0C
  │
  ├─► 从 nCnt = nCntMax 向下迭代到 nBlockCnt（包括）
  │     │
  │     ├─► 计算 singleCoreN = CeilAlign(CeilDiv(nValue, nCnt), hkwkc0)
  │     │
  │     ├─► 计算 nCntFixed = CeilDiv(nValue, singleCoreN)
  │     │
  │     ├─► 计算 blockTotalCnt = nCntFixed * mBlockCnt * kd * real_g
  │     │
  │     ├─► 约束检查 1: blockTotalCnt > core_num ?
  │     │     └─► 是：跳过此配置
  │     │
  │     ├─► 约束检查 2: singleCoreN * blockBaseM * L0C_DTYPE_BYTE > l0c_size ?
  │     │     └─► 是：跳过此配置
  │     │
  │     ├─► 计算 blockBaseK = GetBaseK(blockBaseM, singleCoreN)
  │     │
  │     ├─► 临时更新配置：
  │     │     临时 blockBaseN = singleCoreN
  │     │     临时 blockBaseK = blockBaseK
  │     │     临时 dbL0C = (满足双缓冲条件 ? DB_ON : DB_OFF)
  │     │
  │     ├─► 更新 stepK（调用 SetStepK4SplitMN）
  │     │
  │     ├─► 约束检查 3: IsCurBlockL1Invalid() ?
  │     │     └─► 是：跳过此配置
  │     │
  │     ├─► 比较并更新最优配置：
  │     │     if (blockTotalCnt > bestTotalCnt) {
  │     │         bestTotalCnt = blockTotalCnt
  │     │         bestSingleCoreN = singleCoreN
  │     │         bestBlockBaseK = blockBaseK
  │     │         bestDbL0C = dbL0C
  │     │     }
  │     │
  │     └─► 继续下一个 nCnt
  │
  ├─► 找到更优配置 (bestTotalCnt > currentTotalCnt) ?
  │     │
  │     ├─► 是：应用最优配置
  │     │     └─► 更新 blockBaseN, blockBaseK, dbL0C, stepK
  │     │         输出日志：调整信息
  │     │
  │     └─► 否：保持原配置
  │
结束
```

### 3.2 伪代码

```cpp
void Conv3DBackpropFilterV2StreamKTiling::AdjustSmallCaseBaseBlockForSingleCoreN(
    uint64_t mBlockCnt, uint64_t nBlockCnt)
{
    // 1. 计算对齐单位
    int64_t hkwkc0 = static_cast<int64_t>(runInfo_.kh) * runInfo_.kw * BLOCK_CUBE;
    
    // 2. 计算 nCnt 的最大值（考虑核心数限制）
    int64_t nCntMax = std::min(
        Ops::Base::CeilDiv(mmInfo_.nValue, static_cast<uint64_t>(hkwkc0)),
        platformInfo_.core_num / runInfo_.kd / runInfo_.real_g / mBlockCnt);
    
    // 3. 初始化最优配置为当前配置
    uint64_t currentTotalCnt = nBlockCnt * mBlockCnt * runInfo_.kd * runInfo_.real_g;
    uint64_t bestTotalCnt = currentTotalCnt;
    uint64_t bestSingleCoreN = blockTiling_.blockBaseN;
    uint64_t bestBlockBaseK = blockTiling_.blockBaseK;
    uint32_t bestDbL0C = blockTiling_.dbL0C;
    
    // 4. 保存当前配置（用于恢复）
    uint32_t originalBlockBaseN = blockTiling_.blockBaseN;
    uint32_t originalBlockBaseK = blockTiling_.blockBaseK;
    uint32_t originalDbL0C = blockTiling_.dbL0C;
    uint32_t originalStepKa = blockTiling_.stepKa;
    uint32_t originalStepKb = blockTiling_.stepKb;
    
    // 5. 遍历所有可能的 nCnt
    for (int64_t nCnt = nCntMax; nCnt >= nBlockCnt; nCnt--) {
        // 5.1 计算候选 singleCoreN
        uint64_t singleCoreN = Ops::Base::CeilAlign(
            Ops::Base::CeilDiv(mmInfo_.nValue, static_cast<uint64_t>(nCnt)),
            static_cast<uint64_t>(hkwkc0));
        
        // 5.2 计算实际分块数
        uint64_t nCntFixed = Ops::Base::CeilDiv(mmInfo_.nValue, singleCoreN);
        
        // 5.3 计算总块数
        uint64_t blockTotalCnt = nCntFixed * mBlockCnt * runInfo_.kd * runInfo_.real_g;
        
        // 5.4 约束检查 1: 不超过核心数
        if (blockTotalCnt > platformInfo_.core_num) {
            continue;
        }
        
        // 5.5 约束检查 2: 不超过 L0C 缓存大小
        if (singleCoreN * blockTiling_.blockBaseM * L0C_DTYPE_BYTE > platformInfo_.l0c_size) {
            OP_LOGD(opName_, "Candidate config exceed L0C size, singleCoreN[%lu].", singleCoreN);
            continue;
        }
        
        // 5.6 计算候选 blockBaseK
        uint64_t blockBaseK = GetBaseK(blockTiling_.blockBaseM, singleCoreN);
        
        // 5.7 确定双缓冲配置
        uint32_t dbL0C = DB_OFF;
        if (blockTiling_.blockBaseM * singleCoreN * DB_ON * L0C_DTYPE_BYTE <= platformInfo_.l0c_size) {
            dbL0C = DB_ON;
        }
        
        // 5.8 临时更新配置
        blockTiling_.blockBaseN = static_cast<uint32_t>(singleCoreN);
        blockTiling_.blockBaseK = static_cast<uint32_t>(blockBaseK);
        blockTiling_.dbL0C = dbL0C;
        SetStepK4SplitMN();
        
        // 5.9 约束检查 3: L1 缓存有效性
        if (IsCurBlockL1Invalid()) {
            // 恢复配置，继续下一个候选
            blockTiling_.blockBaseN = originalBlockBaseN;
            blockTiling_.blockBaseK = originalBlockBaseK;
            blockTiling_.dbL0C = originalDbL0C;
            blockTiling_.stepKa = originalStepKa;
            blockTiling_.stepKb = originalStepKb;
            continue;
        }
        
        // 5.10 更新最优配置
        if (blockTotalCnt > bestTotalCnt) {
            bestTotalCnt = blockTotalCnt;
            bestSingleCoreN = singleCoreN;
            bestBlockBaseK = blockBaseK;
            bestDbL0C = dbL0C;
            
            // 更新 original 变量，以便后续恢复
            originalBlockBaseN = blockTiling_.blockBaseN;
            originalBlockBaseK = blockTiling_.blockBaseK;
            originalDbL0C = blockTiling_.dbL0C;
            originalStepKa = blockTiling_.stepKa;
            originalStepKb = blockTiling_.stepKb;
        }
        
        // 恢复原始配置，继续搜索
        blockTiling_.blockBaseN = originalBlockBaseN;
        blockTiling_.blockBaseK = originalBlockBaseK;
        blockTiling_.dbL0C = originalDbL0C;
        blockTiling_.stepKa = originalStepKa;
        blockTiling_.stepKb = originalStepKb;
    }
    
    // 6. 应用最优配置
    if (bestTotalCnt > currentTotalCnt) {
        OP_LOGD(opName_, "Adjust the block baseN from [%u] to [%lu], totalCnt from [%lu] to [%lu].",
                blockTiling_.blockBaseN, bestSingleCoreN, currentTotalCnt, bestTotalCnt);
        blockTiling_.blockBaseN = static_cast<uint32_t>(bestSingleCoreN);
        blockTiling_.blockBaseK = static_cast<uint32_t>(bestBlockBaseK);
        blockTiling_.dbL0C = bestDbL0C;
        SetStepK4SplitMN();
    }
}
```

## 4. 关键变量说明

| 变量名 | 类型 | 含义 | 计算方式 |
|--------|------|------|----------|
| `hkwkc0` | int64_t | N 方向基本块对齐单位 | `kh * kw * BLOCK_CUBE` |
| `nCntMax` | int64_t | N 方向最大分块数 | `min(CeilDiv(nValue, hkwkc0), core_num / kd / real_g / mBlockCnt)` |
| `nBlockCnt` | uint64_t | 当前 N 方向分块数 | `CeilDiv(nValue, singleCoreN)` |
| `singleCoreN` | uint64_t | 候选单核 N 方向大小 | `CeilAlign(CeilDiv(nValue, nCnt), hkwkc0)` |
| `nCntFixed` | uint64_t | 实际 N 方向分块数 | `CeilDiv(nValue, singleCoreN)` |
| `blockTotalCnt` | uint64_t | 总块数 | `nCntFixed * mBlockCnt * kd * real_g` |
| `blockBaseK` | uint64_t | K 方向基本块大小 | `GetBaseK(blockBaseM, singleCoreN)` |
| `bestTotalCnt` | uint64_t | 最优总块数 | 遍历过程中更新的最大值 |
| `bestSingleCoreN` | uint64_t | 最优单核 N 大小 | 对应 bestTotalCnt 的配置 |

## 5. 约束检查顺序

| 优先级 | 约束条件 | 检查时机 | 说明 |
|--------|----------|----------|------|
| 1 | `blockTotalCnt <= core_num` | 早期检查 | 快速过滤不满足核心数限制的配置 |
| 2 | L0C 缓存大小限制 | 早期检查 | 快速过滤超出缓存的配置 |
| 3 | L1 缓存有效性 | 后期检查 | 需要临时更新配置后检查 |

### 设计理由
- 先检查 `blockTotalCnt` 和 L0C 限制，这两个检查无需修改配置，开销小
- L1 有效性检查需要临时更新配置，开销较大，放在最后

## 6. 最优配置选择策略

### 6.1 选择标准
1. **首要标准**：`blockTotalCnt` 最大（但不超过 `core_num`）
2. **次要标准**：当 `blockTotalCnt` 相同时，选择 `singleCoreN` 较大的配置（计算效率更高）

### 6.2 实现细节
```cpp
if (blockTotalCnt > bestTotalCnt) {
    // 找到更优配置
    bestTotalCnt = blockTotalCnt;
    bestSingleCoreN = singleCoreN;
    // ...
} else if (blockTotalCnt == bestTotalCnt && singleCoreN > bestSingleCoreN) {
    // 相同 totalCnt，选择更大的 singleCoreN
    bestSingleCoreN = singleCoreN;
    // ...
}
```

## 7. 边界条件处理

| 边界情况 | 处理方式 |
|----------|----------|
| `nCntMax < nBlockCnt` | 不进入循环，保持原配置 |
| 所有候选配置都不满足约束 | 保持原配置 |
| `nValue` 很小（< hkwkc0） | `singleCoreN = hkwkc0`，可能导致 `nCntFixed = 1` |
| 调整后 `blockTotalCnt = core_num` | 最优情况，完美分核 |
| `blockBaseN` 调整后小于 `blockBaseM` | 不影响（准入条件已确保调整前 `blockBaseN >= blockBaseM`） |

## 8. 日志输出设计

```cpp
// 调整开始日志
OP_LOGD(opName_, "Start adjusting block baseN, current: baseN[%u], totalCnt[%lu], core_num[%u].",
        blockTiling_.blockBaseN, currentTotalCnt, platformInfo_.core_num);

// 候选配置评估日志（可选，用于深度调试）
OP_LOGD(opName_, "Evaluating candidate: nCnt[%ld], singleCoreN[%lu], blockTotalCnt[%lu].",
        nCnt, singleCoreN, blockTotalCnt);

// 约束失败日志
OP_LOGD(opName_, "Candidate config exceed L0C size, singleCoreN[%lu].", singleCoreN);
OP_LOGD(opName_, "Candidate config invalid L1, singleCoreN[%lu].", singleCoreN);

// 调整成功日志
OP_LOGD(opName_, "Adjust the block baseN from [%u] to [%lu], totalCnt from [%lu] to [%lu].",
        originalBlockBaseN, bestSingleCoreN, currentTotalCnt, bestTotalCnt);

// 无需调整日志
OP_LOGD(opName_, "No better config found, keep current baseN[%u], totalCnt[%lu].",
        blockTiling_.blockBaseN, currentTotalCnt);
```

## 9. 与其他方法的交互

### 9.1 调用关系
```
AdjustSmallCaseBaseBlock() (第179-210行)
    │
    ├─► AdjustSmallCaseBaseBlockForStreamK(nBlockCnt)  // 先调整 M 方向
    │
    ├─► 重新计算 mBlockCnt, nBlockCnt, totalCnt
    │
    └─► AdjustSmallCaseBaseBlockForSingleCoreN(mBlockCnt, nBlockCnt)  // 再调整 N 方向
```

### 9.2 交互说明
1. **调整顺序**：先调整 M 方向，再调整 N 方向。M 方向调整可能改变 `totalCnt`，需要重新计算后再决定是否调整 N 方向。
2. **数据依赖**：N 方向调整使用 M 方向调整后的 `blockBaseM`，但不改变 `blockBaseM`。
3. **状态隔离**：两个调整方法独立更新各自的参数（`blockBaseM` vs `blockBaseN`），互不干扰。

## 10. 预期效果

### 10.1 性能提升
- 提升 `totalCnt` 接近 `core_num`，最大化核心利用率
- 减少核心间负载不均衡
- 在保证计算正确性和缓存效率的前提下提升性能

### 10.2 兼容性
- 保持与现有代码的向后兼容
- 不影响已满足分核条件的场景
- 通过日志输出便于调试和性能分析