# MatMulV3 单核切K + AL1全载模板 详细设计文档

## 1. 需求背景与优化目标

### 1.1 场景描述
在 `M <= 256, K >= 4096, N >= 4096` 的场景下，matmul算子遇到明显的带宽瓶颈。该场景特征为：
- M小（左矩阵行数小）
- K大、N大（计算密集型）

### 1.2 数据搬运分析

**原实现（matmulv2基本块平铺算法）数据载入量：**
$$D_0 = dtype\_size \times (\lceil \frac{M}{mTile} \rceil \times K \times N + \lceil \frac{N}{nTile} \rceil \times M \times K)$$

**新增模板（单核切K+AL1全载）数据载入量：**
$$D_0 = dtype\_size \times (\lceil \frac{M}{mTile} \rceil \times K \times N + \min(\lceil \frac{N}{nTile} \rceil, numCore) \times M \times K)$$

**优化效果：**
- 主要降低左矩阵（A矩阵）的重复搬运量
- 当N方向基本块数大于核数时，A矩阵仅需搬运一次

### 1.3 性能目标
- 降低带宽瓶颈影响
- 算子性能提升预期 > 20%

---

## 2. 算法设计

### 2.1 分核逻辑
由于 `M <= 256`，采用以下分核策略：
- C矩阵分割成若干个大小为 `M × nTile` 的基本块
- 每个AICORE并行处理 `ceil(N / (numCore × nTile))` 个基本块
- 核间按N方向分块，核内按K方向切分

### 2.2 核内计算流程

**核心思想：A矩阵全载入L1，仅搬运一次**

伪代码：
```cpp
// AICORE核内逻辑
for (kIdx = 0; kIdx < kTileDim; ++kIdx) {
    CopyInA(0, kIdx);       // A矩阵部分数据载入L1（全载策略），mIdx恒等于0
    for (nIdx = coreIdx; nIdx < nTileDim; nIdx += numCore) {
        CopyInB(kIdx, nIdx);    // B矩阵分块载入
        Mmad(C, A, B);          // 矩阵乘累加
        CopyOutC(0, nIdx);      // 输出C矩阵部分结果（原子操作）
    }
}
```

### 2.3 数据流设计

| 数据 | 源位置 | 目标位置 | 搬运策略 |
|------|--------|----------|----------|
| A矩阵 | GM | L1 | 全载（一次搬运） |
| B矩阵 | GM | L1 | 分块载入（按K、N方向） |
| C矩阵 | L0C | GM | 原子操作累加输出 |

### 2.4 原子操作说明
- K方向切分后，每个核需要通过原子操作（Atomic Add）在GM上完成累加
- 首次K块输出时不使用原子操作，后续K块输出使用原子操作累加

---

## 3. 详细实现方案

### 3.1 新增文件清单

| 文件路径 | 文件说明 | 主要内容 |
|----------|----------|----------|
| `matmul/mat_mul_v3/op_kernel/mat_mul_sc_splitk_al1_fullload_kernel.h` | 新Kernel实现 | 单核切K+AL1全载核心逻辑 |
| `matmul/mat_mul_v3/op_kernel/mat_mul_sc_splitk_al1_fullload_block.h` | 新Block实现 | 参数管理与偏移计算 |

### 3.2 需修改文件清单

| 文件路径 | 修改说明 |
|----------|----------|
| `matmul/mat_mul_v3/op_kernel/mat_mul_v3.cpp` | 添加新模板的分支调用 |
| `matmul/mat_mul_v3/op_kernel/mat_mul_v3_tiling_key.h` | 添加新的Tiling Key宏定义 |
| `matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.cpp` | Tiling策略判断逻辑 |
| `matmul/mat_mul_v3/op_host/op_tiling/matmul_v3_base_tiling.h` | Tiling相关声明（如需要） |

### 3.3 Kernel实现设计

**类命名：** `MatMulSingleCoreSplitKAL1FullLoadKernel`

**继承关系：**
```
MatMulSingleCoreSplitKAL1FullLoadKernel
├── 参考 MatMulBaseKernelAL1FullLoad (AL1全载逻辑)
├── 参考 MatMulSingleCoreSplitKKernel (单核切K逻辑)
└── 新增 MatmulSingleCoreSplitKAL1FullLoadBlock (Block参数)
```

**核心类结构：**
```cpp
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE = MatmulSingleCoreSplitKAL1FullLoadBlock,
    const MatmulConfig &MM_CFG = MM_CFG_PRELOAD_MK>
class MatMulSingleCoreSplitKAL1FullLoadKernel {
public:
    __aicore__ inline void Init(...);
    __aicore__ inline void Process(uint8_t enAtomic = 0);
    __aicore__ inline void End();

protected:
    BLOCK_TYPE block_;                                  // Block参数管理
    MatmulImpl<A_TYPE_NEW, B_TYPE, C_TYPE, BIAS_TYPE, MM_CFG> mm_;  // Matmul API
    TQue<QuePosition::A1, 1> InQueueAL1_;              // A矩阵L1队列
    GlobalTensor<A_T> aGlobal_;
    GlobalTensor<B_T> bGlobal_;
    GlobalTensor<C_T> cGlobal_;
    // ...

private:
    __aicore__ inline void CopyInAL1FullLoad();        // A矩阵全载入L1
    __aicore__ inline void ProcessKSplit();            // K方向切分处理
};
```

### 3.4 Block实现设计

**新增Block类：** `MatmulSingleCoreSplitKAL1FullLoadBlock`

**参数结构：**
```cpp
struct SingleCoreSplitKAL1FullLoadBlockArgs {
    bool isTransposeA;
    bool isTransposeB;
    uint32_t isHf32;
    
    uint64_t nCnt;              // N方向基本块数
    uint64_t kCnt;              // K方向切分块数
    uint64_t nCoreTail;         // N方向尾块大小
    uint64_t kCoreTail;         // K方向尾块大小
    uint64_t loopK;             // K方向循环次数
    
    uint64_t innerBlockN;       // N方向内层块大小
    uint64_t innerLoopN;        // N方向内层循环次数
    
    uint64_t index;             // 当前块索引
    uint64_t totalCnt;          // 总块数
    uint64_t round;             // 每核处理轮数
    uint64_t realRound;         // 实际轮数
    
    uint64_t nCoreUse;          // 当前N块大小
    uint64_t kCoreUse;          // 当前K块大小
    uint64_t nIndex;            // N方向索引
    
    bool atomicAddFlag;         // 原子操作标志
    // ... 对齐参数
};
```

---

## 4. Tiling Key设计

### 4.1 新增Tiling Key宏

在 `mat_mul_v3_tiling_key.h` 中添加：

```cpp
#define MAT_MUL_V3_SINGLE_CORE_SPLIT_K_AL1_FULLLOAD 7  // 新增模板标识
```

### 4.2 Tiling Key组合

| LOADMODE | SPLITCOREMODE | 组合含义 |
|----------|---------------|----------|
| MAT_MUL_V3_AL1_FULLLOAD (1) | MAT_MUL_V3_SINGLE_CORE_SPLIT_K (2) | AL1全载+单核切K（已存在，可能复用） |
| MAT_MUL_V3_AL1_FULLLOAD (1) | MAT_MUL_V3_SINGLE_CORE_SPLIT_K_AL1_FULLLOAD (7) | 新增模板（待确认） |

**建议方案：**
- 复用现有 `MAT_MUL_V3_AL1_FULLLOAD` + `MAT_MUL_V3_SINGLE_CORE_SPLIT_K` 组合
- 在Kernel中根据tiling参数判断是否启用AL1全载优化

---

## 5. Tiling策略设计

### 5.1 触发条件判断

在 `matmul_v3_base_tiling.cpp` 中添加判断逻辑：

```cpp
bool IsSingleCoreSplitKAL1FullLoadEnable() {
    // 条件判断
    return (args_.mValue <= 256) && 
           (args_.kValue >= 4096) && 
           (args_.nValue >= 4096) &&
           (!args_.isATrans) &&    // 非转置场景
           compileInfo_.supportL0c2out;  // 支持910B/910_93
}
```

### 5.2 Tiling参数计算

| 参数 | 计算方式 | 说明 |
|------|----------|------|
| singleCoreM | M (全载) | A矩阵全载入L1 |
| singleCoreN | 根据N和核数计算 | 每核处理的N方向大小 |
| singleCoreK | 根据L1容量计算 | K方向切分大小 |
| baseN | 128/256 | N方向基本块大小 |
| usedCoreNum | min(ceil(N/nTile), maxCore) | 实际使用核数 |

---

## 6. 数据对齐与约束

### 6.1 输入约束
- 仅支持 910B/910_93 芯片（不支持950/arch35）
- 支持数据类型：FP16, BF16, FP32 (HF32)
- A矩阵非转置场景优先

### 6.2 L1容量约束
- A矩阵全载入L1需满足：`M × K × dtypeSize <= L1Size`
- 当 `M <= 256, K <= 4096, dtypeSize = 2` 时：`256 × 4096 × 2 = 2MB`，需验证L1容量

### 6.3 对齐要求
- N方向需满足128字节对齐（或使用RemovePadding处理）
- K方向按c0Size（16/8）对齐

---

## 7. 实现步骤与交付计划

### 7.1 开发阶段

| 阶段 | 内容 | 预估时间 |
|------|------|----------|
| Phase 1 | Block类实现 | - |
| Phase 2 | Kernel类实现 | - |
| Phase 3 | Tiling逻辑实现 | - |
| Phase 4 | Tiling Key与入口修改 | - |
| Phase 5 | 单元测试与验证 | - |

### 7.2 交付件清单

**必须交付：**
1. `mat_mul_sc_splitk_al1_fullload_kernel.h` - Kernel实现
2. `mat_mul_sc_splitk_al1_fullload_block.h` - Block实现

**需修改：**
1. `mat_mul_v3.cpp` - 添加模板分支
2. `mat_mul_v3_tiling_key.h` - 添加Tiling Key（如需要）
3. `matmul_v3_base_tiling.cpp` - 添加Tiling策略

---

## 8. 待确认问题

### 8.1 技术问题

| 问题编号 | 问题描述 | 建议方案 |
|----------|----------|----------|
| Q1 | 是否需要新增独立的Tiling Key组合？ | 建议复用现有组合，在Kernel内判断 |
| Q2 | AL1全载是否仅适用于A矩阵非转置场景？ | 需确认，建议先支持非转置 |
| Q3 | L1容量是否足够承载最大M×K场景？ | 需计算验证，可能需要K方向分块载入 |
| Q4 | 是否需要支持Bias？ | 参考现有模板，应支持 |
| Q5 | 输出C矩阵的原子操作具体使用哪个API？ | `mm_.IterateAll(cGlobal, atomicAddFlag)` |

### 8.2 实现细节待确认

1. **K方向切分粒度：** 
   - singleCoreK的具体值如何确定？
   - 是否需要考虑L0A/L0B的容量？

2. **N方向分核策略：**
   - 每核处理的N方向大小（nTile）如何确定？
   - 是否采用错峰策略避免原子操作冲突？

3. **A矩阵全载入L1的具体方式：**
   - 直接使用 `DataCopy` 从GM到L1？
   - 是否需要Nd2Nz转换？

---

## 9. 参考代码索引

### 9.1 关键参考文件

| 文件 | 关键代码位置 | 参考内容 |
|------|--------------|----------|
| `mat_mul_sc_splitk_kernel.h` | Line 25-72 | 单核切K类定义与初始化 |
| `mat_mul_sc_splitk_kernel.h` | Line 183-225 | ProcessBlockMKN核内循环 |
| `mat_mul_sc_splitk_kernel.h` | Line 342-363 | SetParamAndExec原子操作逻辑 |
| `mat_mul_l1_full_load.h` | Line 134-161 | AL1全载类定义 |
| `mat_mul_l1_full_load.h` | Line 183-225 | AL1全载Process逻辑 |
| `mat_mul_l1_full_load.h` | Line 227-246 | CopyInA1数据搬运 |
| `mat_mul_sc_splitk_block.h` | Line 25-71 | Block参数结构 |
| `mat_mul_sc_splitk_block.h` | Line 92-153 | Block初始化逻辑 |
| `mat_mul_sc_splitk_block.h` | Line 228-303 | CalcGMOffset偏移计算 |
| `mat_mul_v3.cpp` | Line 229-239 | 单核切K模板调用 |
| `mat_mul_v3_tiling_key.h` | Line 25-31 | SPLITCOREMODE宏定义 |
| `mat_mul_v3_tiling_key.h` | Line 204-244 | 单核切K TPL_SEL |

### 9.2 关键API调用

```cpp
// Matmul API使用
mm_.Init(&tilingData->matmulTiling, pipe);
mm_.SetSingleShape(singleCoreM, singleCoreN, singleCoreK);
mm_.SetTensorA(aL1Local, isTransposeA);    // A矩阵来自L1
mm_.SetTensorB(bGlobal[offsetB], isTransposeB);
mm_.SetBias(biasGlobal[offsetBias]);
mm_.IterateAll(cGlobal[offsetC], atomicAddFlag);  // 原子操作输出
mm_.End();

// L1全载数据搬运
DataCopy(al1Local, aGlobal, nd2nzParams);
InQueueAL1_.EnQue(al1Local);
al1Local = InQueueAL1_.DeQue<A_T>();
```

---

## 10. 附录

### 10.1 伪代码完整版

```cpp
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, ...>
void MatMulSingleCoreSplitKAL1FullLoadKernel::Process(uint8_t enAtomic) {
    if ASCEND_IS_AIV { return; }
    
    // Step 1: A矩阵全载入L1
    LocalTensor<A_T> al1Local = InQueueAL1_.AllocTensor<A_T>();
    CopyInAL1FullLoad(al1Local);  // Nd2Nz搬运
    al1Local = InQueueAL1_.DeQue<A_T>();
    
    // Step 2: 初始化Matmul API
    mm_.Init(&tilingData_->matmulTiling, pipe_);
    mm_.SetTensorA(al1Local, isTransposeA);
    
    // Step 3: 核内循环处理
    block_.InitBlockIndex();
    for (uint64_t round = 0; round < block_.params_.realRound; ++round) {
        block_.UpdateBlockCnt();
        
        // K方向切分
        for (uint64_t kIdx = 0; kIdx < block_.params_.loopK; ++kIdx) {
            block_.UpdateBlockParamsK(kIdx);
            
            // N方向循环（按核分块）
            for (uint64_t nIdx = 0; nIdx < block_.params_.innerLoopN; ++nIdx) {
                block_.CalcGMOffset(kIdx, nIdx);
                
                // 设置参数并执行
                mm_.SetSingleShape(M, nCoreUse, kCoreUse);
                mm_.SetTensorB(bGlobal[offsetB], isTransposeB);
                
                // 原子操作判断
                bool useAtomic = (kIdx > 0) || enAtomic;
                if (kIdx == 0 && !enAtomic) {
                    mm_.SetBias(biasGlobal[offsetBias]);
                }
                
                mm_.IterateAll(cGlobal[offsetC], useAtomic);
                mm_.ClearBias();
            }
        }
        block_.UpdateBlockIndex();
    }
    
    // Step 4: 清理
    InQueueAL1_.FreeTensor(al1Local);
    mm_.End();
    PipeBarrier<PIPE_ALL>();
}
```

---

**文档版本：** v1.0  
**创建时间：** 2026-04-22  
**作者：** 昇腾算子开发Agent