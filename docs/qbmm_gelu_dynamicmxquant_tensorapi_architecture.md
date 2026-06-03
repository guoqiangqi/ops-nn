# QBMM + GELU + DynamicMXQuant 融合算子架构设计（TensorAPI版）

## 1. 概述

### 1.1 设计目标

基于华为Ascend C TensorAPI（Blaze框架），设计并实现三算子融合的高性能kernel：
- **QBMM**：MXFP8量化批矩阵乘法
- **GELU**：Gaussian Error Linear Unit激活函数
- **DynamicMXQuant**：动态MX格式量化（BF16 → FP8_E4M3FN + E8M0 scale）

### 1.2 关键特性

| 特性 | 描述 |
|------|------|
| **架构风格** | TensorAPI声明式模板编程（基于Blaze框架） |
| **平台** | Ascend950 (arch35) |
| **数据类型** | FP8_E4M3FN (输入/输出), E8M0 (Scale), BF16 (中间计算) |
| **优化策略** | SWAT流水线 + L0C/UB融合 + 无中间GM回写 |
| **开发周期** | 预估10-15天 |

---

## 2. 参考样例分析

### 2.1 TensorAPI QBMM样例（已存在）

**文件位置**: `matmul/quant_batch_matmul_v3/op_kernel/arch35/qbmm_mx_tensor_api_blaze.h`

**核心架构**:
```cpp
// 1. ProblemShape定义
using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>; // M, N, K, Batch

// 2. BlockScheduler - 多核切分调度
using BlockScheduler = Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, FULL_LOAD_MODE, aLayout, bLayout, AType>;

// 3. BlockMmad - 矩阵乘加模块（含MX Scale）
using DispatchPolicy = MatmulWithScaleMx<FULL_LOAD_MODE, false>;
using BlockMmad = Block::BlockMmad<DispatchPolicy, AType, aLayout, BType, bLayout, OutType, cLayout, BiasType, cLayout>;

// 4. BlockEpilogue - 后处理模块（当前为Empty）
using BlockEpilogue = Block::BlockEpilogueEmpty;

// 5. MatmulKernel - 完整kernel组装
using MatmulKernel = Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

**数据流**: GM(A/B/Scale) → L1 → L0A/L0B → L0C → GM(C)

### 2.2 GELU+量化融合样例（已存在）

**文件位置**: `activation/gelu_quant/op_kernel/arch35/gelu_dynamic_quant_regbase.h`

**核心特性**:
- GELU激活 + 动态量化融合
- 支持FP8_E4M3FN、INT8等输出类型
- 使用传统Ascend C编程（Regbase优化）
- 数据流: GM(Input) → UB → Compute → UB(Output)

### 2.3 关键差异对比

| 维度 | TensorAPI QBMM | 传统GELU+Quant | 本方案目标 |
|------|---------------|---------------|-----------|
| **编程范式** | 声明式模板组合 | 手动流水线管理 | 声明式模板组合 |
| **数据流** | GM→L1→L0C→GM | GM→UB→GM | GM→L1→L0C→UB→GM |
| **中间结果** | 无（直接输出） | 无（融合计算） | 无（L0C→UB融合） |
| **复用性** | 高（模块化） | 低（定制化） | 高（模块化） |

---

## 3. 融合算子整体架构

### 3.1 模块化设计架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                   QBMM + GELU + DynamicMXQuant Kernel            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              │ TensorAPI组装
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│  Blaze::Gemm::Kernel::GemmUniversal<ProblemShape,                │
│      BlockMmadQBMM,                                              │
│      BlockEpilogueFusion<GELU, DynamicMXQuant>,                  │
│      BlockSchedulerFusion>                                       │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────┐     ┌──────────────────┐    ┌───────────────┐
│ BlockMmadQBMM │     │ BlockEpilogue    │    │ BlockScheduler│
│               │     │   Fusion         │    │   Fusion      │
│ ┌───────────┐ │     │ ┌──────────────┐ │    │               │
│ │MatmulCore│ │     │ │BlockGelu     │ │    │ - 多核切分    │
│ │  + Scale │ │ ───▶│ │  Epilogue    │ │    │ - SWAT流水线 │
│ └───────────┘ │     │ └──────────────┘ │    │ - L1缓冲管理 │
│               │     │ ┌──────────────┐ │    │               │
│ FP8 Matmul    │     │ │BlockDynamicMx│ │    └───────────────┘
│ BF16 Output   │     │ │QuantEpilogue │ │
│ in L0C        │     │ └──────────────┘ │
└───────────────┘     │                  │    ┌───────────────┐
                      │ L0C → UB → FP8   │    │ TilingData    │
                      │ + Scale Output   │    │               │
                      └──────────────────┘    │ - QBMM Tiling │
                                              │ - GELU Params │
                                              │ - Quant Params│
                                              └───────────────┘
```

### 3.2 核心组件职责

#### 3.2.1 BlockMmadQBMM（矩阵乘加模块）

**职责**: 执行MXFP8量化矩阵乘法

**输入**:
- `x1`: FP8_E4M3FN [M, K]
- `x2`: FP8_E4M3FN [K, N]
- `x1_scale`: E8M0 [M, K/32]
- `x2_scale`: E8M0 [K, N/32]

**输出**:
- `matmul_out`: BF16 [M, N] (在L0C缓冲区)

**关键特性**:
- 复用现有`Block::BlockMmad`模块
- 使用`MatmulWithScaleMx` DispatchPolicy
- 输出停留在L0C，不写回GM

#### 3.2.2 BlockEpilogueFusion（融合后处理模块）

**职责**: 执行GELU激活和动态MX量化

**组成**:
```cpp
template<typename InputType, typename OutputType, typename ScaleType>
class BlockEpilogueFusion {
    // 子模块1: GELU激活
    BlockGeluEpilogue<InputType> geluEpilogue_;
    
    // 子模块2: DynamicMX量化
    BlockDynamicMxQuantEpilogue<InputType, OutputType, ScaleType> quantEpilogue_;
    
    // 流水线编排
    void Process(L0C_Buffer, UB_Buffer) {
        // Step1: L0C → UB搬运（BF16数据）
        DataCopyL0C2UB(matmul_out, ub_buffer);
        
        // Step2: UB内执行GELU
        geluEpilogue_.Compute(ub_buffer);
        
        // Step3: UB内执行DynamicMXQuant
        quantEpilogue_.Compute(ub_buffer, fp8_out, scale_out);
        
        // Step4: UB → GM搬运
        DataCopyUB2GM(fp8_out, scale_out);
    }
};
```

**数据流**: L0C(BF16) → UB → GELU(BF16) → Quant(FP8+Scale) → GM

#### 3.2.3 BlockSchedulerFusion（融合调度模块）

**职责**: 管理多核切分和SWAT流水线

**关键策略**:
- 继承`BlockSchedulerQuantBatchMatmulV3`
- 扩展SWAT流水线，增加Epilogue阶段
- L1缓冲管理：A/B矩阵采用2-buffer或4-buffer

**流水线阶段**:
```
┌───────────────────────────────────────────────────────────┐
│ SWAT Pipeline for Fusion Kernel                           │
└───────────────────────────────────────────────────────────┘
  Stage1: Load A/B to L1 (Cube流水线)
    │
    ├─ Load A block → L1A buffer[0]
    ├─ Load B block → L1B buffer[0]
    │
  Stage2: Matmul Compute (Cube流水线)
    │
    ├─ L1A → L0A → MMAD → L0C
    ├─ L1B → L0B → MMAD → L0C
    │
  Stage3: Epilogue Compute (Vector流水线) ⭐新增
    │
    ├─ L0C → UB搬运（异步）
    ├─ UB内GELU计算
    ├─ UB内DynamicMXQuant计算
    ├─ UB → GM搬运
    │
  Stage4: Next Block (并行重叠)
    │
    ├─ Stage1和Stage3并行执行（双缓冲）
```

---

## 4. TensorAPI模块设计

### 4.1 ProblemShape定义

```cpp
// 融合算子的ProblemShape扩展
struct FusionProblemShape {
    int64_t M;          // Batch dimension
    int64_t N;          // Output dimension
    int64_t K;          // Reduction dimension
    int64_t Batch;      // Batch count
    
    // 新增Epilogue参数
    int64_t ScaleGroupSize = 32;  // MX量化分组大小
    bool enableGelu = true;        // 是否启用GELU
    bool enableDynamicQuant = true; // 是否启用动态量化
};

using ProblemShape = AscendC::Te::Shape<FusionProblemShape>;
```

### 4.2 BlockMmad模块（复用现有）

```cpp
// 直接复用qbmm_mx_tensor_api_blaze.h中的定义
using AType = AscendC::fp8_e4m3fn_t;    // FP8 E4M3FN
using BType = AscendC::fp8_e4m3fn_t;    // FP8 E4M3FN
using BiasType = float;                  // Bias类型
using OutType = AscendC::bfloat16_t;     // 中间输出BF16

// 布局定义（支持ND和NZ）
using LayoutA = NDExtLayoutPtn;         // A矩阵布局
using LayoutB = DNExtLayoutPtn;         // B矩阵布局（支持转置）
using LayoutC = NDExtLayoutPtn;         // C矩阵布局

using DispatchPolicy = MatmulWithScaleMx<NO_FULL_LOAD_MODE, false>;
using BlockMmad = Block::BlockMmad<
    DispatchPolicy, 
    AType, LayoutA, 
    BType, LayoutB, 
    OutType, LayoutC, 
    BiasType, LayoutC>;
```

### 4.3 BlockGeluEpilogue模块（新增设计）

```cpp
namespace Blaze::Epilogue::Block {

template<typename InputType>
class BlockGeluEpilogue {
public:
    using InputT = InputType;
    
    // GELU计算核心（tanh近似）
    __aicore__ inline void Compute(LocalTensor<InputT>& input, LocalTensor<InputT>& output) {
        // GELU公式: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        
        // Step1: 计算 x^3
        LocalTensor<InputT> x3 = tempBuf_.Get<InputT>();
        Mul(x3, input, input, input); // x^3 = x * x * x
        
        // Step2: 计算 0.044715 * x^3
        LocalTensor<InputT> term1 = tempBuf_.Get<InputT>();
        Muls(term1, x3, static_cast<InputT>(0.044715));
        
        // Step3: 计算 x + 0.044715 * x^3
        LocalTensor<InputT> term2 = tempBuf_.Get<InputT>();
        Add(term2, input, term1);
        
        // Step4: 计算 sqrt(2/pi) * term2
        LocalTensor<InputT> term3 = tempBuf_.Get<InputT>();
        Muls(term3, term2, static_cast<InputT>(0.7978845608)); // sqrt(2/pi)
        
        // Step5: 计算 tanh(term3)
        LocalTensor<InputT> tanhRes = tempBuf_.Get<InputT>();
        Tanh(tanhRes, term3);
        
        // Step6: 计算 1 + tanhRes
        LocalTensor<InputT> term4 = tempBuf_.Get<InputT>();
        Adds(term4, tanhRes, static_cast<InputT>(1.0));
        
        // Step7: 计算 0.5 * x * term4
        LocalTensor<InputT> term5 = tempBuf_.Get<InputT>();
        Muls(term5, input, static_cast<InputT>(0.5));
        Mul(output, term5, term4);
    }
    
private:
    TBuf<TPosition::VECCALC> tempBuf_; // 临时计算缓冲区
};

} // namespace Blaze::Epilogue::Block
```

### 4.4 BlockDynamicMxQuantEpilogue模块（新增设计）

```cpp
namespace Blaze::Epilogue::Block {

template<typename InputType, typename OutputType, typename ScaleType>
class BlockDynamicMxQuantEpilogue {
public:
    using InputT = InputType;    // BF16
    using OutputT = OutputType;  // FP8_E4M3FN
    using ScaleT = ScaleType;    // FP8_E8M0
    
    // 动态MX量化核心计算
    __aicore__ inline void Compute(
        LocalTensor<InputT>& input,          // GELU输出 [M, N]
        LocalTensor<OutputT>& quantOut,      // 量化输出 [M, N]
        LocalTensor<ScaleT>& scaleOut,       // Scale输出 [M, N/32]
        int64_t M, int64_t N, int64_t scaleGroupSize) {
        
        // MX量化公式:
        // 1. 按组计算绝对值最大值
        // 2. 计算scale = max / FP8_MAX
        // 3. 量化: quant = round(input / scale)
        
        int64_t numGroups = N / scaleGroupSize;
        
        for (int64_t g = 0; g < numGroups; g++) {
            int64_t startIdx = g * scaleGroupSize;
            int64_t endIdx = (g + 1) * scaleGroupSize;
            
            // Step1: 提取当前组数据
            LocalTensor<InputT> groupData = input[startIdx * M];
            
            // Step2: 计算绝对值
            LocalTensor<InputT> absData = tempBuf_.Get<InputT>();
            Abs(absData, groupData);
            
            // Step3: 计算组内最大值（ReduceMax）
            LocalTensor<InputT> maxVal = reduceBuf_.Get<InputT>();
            ReduceMax(maxVal, absData, scaleGroupSize * M);
            
            // Step4: 计算scale (FP8_E4M3FN最大值为448)
            LocalTensor<float> scaleFp32 = scaleBuf_.Get<float>();
            Div(scaleFp32, maxVal, static_cast<float>(448.0));
            
            // Step5: 转换为E8M0格式
            LocalTensor<ScaleT> scaleE8M0 = scaleOut[g];
            Cast(scaleE8M0, scaleFp32, RoundMode::CAST_RINT);
            
            // Step6: 量化计算
            LocalTensor<InputT> scaledInput = tempBuf_.Get<InputT>();
            Div(scaledInput, groupData, scaleFp32);
            
            // Step7: Cast到FP8_E4M3FN
            Cast(quantOut[startIdx * M], scaledInput, RoundMode::CAST_RINT);
        }
    }
    
private:
    TBuf<TPosition::VECCALC> tempBuf_;    // 临时计算缓冲区
    TBuf<TPosition::VECCALC> reduceBuf_;  // Reduce结果缓冲区
    TBuf<TPosition::VECCALC> scaleBuf_;   // Scale缓冲区
};

} // namespace Blaze::Epilogue::Block
```

### 4.5 BlockEpilogueFusion组合模块

```cpp
namespace Blaze::Epilogue::Block {

// 组合GELU和DynamicMXQuant的融合Epilogue
template<typename InputType, typename OutputType, typename ScaleType>
class BlockEpilogueFusion {
public:
    using GeluEpilogue = BlockGeluEpilogue<InputType>;
    using QuantEpilogue = BlockDynamicMxQuantEpilogue<InputType, OutputType, ScaleType>;
    
    // 融合处理流程
    __aicore__ inline void Process(
        GM_ADDR gmOutput,      // FP8输出地址
        GM_ADDR gmScale,       // Scale输出地址
        LocalTensor<InputType>& l0cBuffer,  // Matmul输出（L0C）
        const FusionTilingData& tiling) {
        
        int64_t M = tiling.baseM;
        int64_t N = tiling.baseN;
        
        // Step1: L0C → UB搬运（BF16数据）
        LocalTensor<InputType> ubBuffer = ubQueue_.Get<InputType>();
        DataCopy(ubBuffer, l0cBuffer, M * N);
        
        // Step2: GELU激活
        LocalTensor<InputType> geluOut = geluQueue_.Get<InputType>();
        geluEpilogue_.Compute(ubBuffer, geluOut);
        
        // Step3: DynamicMX量化
        LocalTensor<OutputType> quantOut = quantQueue_.Get<OutputType>();
        LocalTensor<ScaleType> scaleOut = scaleQueue_.Get<ScaleType>();
        quantEpilogue_.Compute(geluOut, quantOut, scaleOut, M, N, 32);
        
        // Step4: UB → GM搬运
        DataCopy(gmOutput, quantOut, M * N);
        DataCopy(gmScale, scaleOut, M * (N / 32));
    }
    
private:
    GeluEpilogue geluEpilogue_;
    QuantEpilogue quantEpilogue_;
    
    TQue<QuePosition::VECIN, 2> ubQueue_;        // 输入队列
    TQue<QuePosition::VECOUT, 2> geluQueue_;     // GELU输出队列
    TQue<QuePosition::VECOUT, 2> quantQueue_;    // 量化输出队列
    TQue<QuePosition::VECOUT, 2> scaleQueue_;    // Scale输出队列
};

} // namespace Blaze::Epilogue::Block
```

---

## 5. 数据流与内存层次优化

### 5.1 内存层次架构

```
┌──────────────────────────────────────────────────────────┐
│                 Ascend950 Memory Hierarchy               │
└──────────────────────────────────────────────────────────┘

Level1: GM (Global Memory)
    ├─ x1 (FP8_E4M3FN) [M, K]
    ├─ x2 (FP8_E4M3FN) [K, N]
    ├─ x1_scale (E8M0) [M, K/32]
    ├─ x2_scale (E8M0) [K, N/32]
    ├─ y (FP8_E4M3FN) [M, N] ⭐输出
    └─ y_scale (E8M0) [M, N/32] ⭐输出

Level2: L1 (L1 Buffer - Cube专用)
    ├─ L1A buffer[0/1] (2-buffer模式)
    ├─ L1B buffer[0/1] (2-buffer模式)
    └─ SWAT流水线管理

Level3: L0A/L0B (L0 Buffer - Cube输入)
    ├─ L0A: A矩阵块
    └─ L0B: B矩阵块

Level4: L0C (L0 Buffer - Cube输出) ⭐关键融合点
    ├─ matmul_out (BF16) [baseM, baseN]
    └─ 停留在此，不写回GM

Level5: UB (Unified Buffer - Vector专用) ⭐融合计算点
    ├─ ubInput: L0C搬运过来的BF16数据
    ├─ ubGelu: GELU计算结果
    ├─ ubQuant: 量化后的FP8数据
    └─ ubScale: E8M0 scale数据

Level6: GM (最终输出)
    ├─ y (FP8_E4M3FN)
    └─ y_scale (E8M0)
```

### 5.2 融合数据流设计

```
┌──────────────────────────────────────────────────────────┐
│              Fusion Data Flow (No GM Intermediates)      │
└──────────────────────────────────────────────────────────┘

┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│ GM (x1)     │  │ GM (x2)     │  │ GM (scale)  │
│ FP8 [M,K]   │  │ FP8 [K,N]   │  │ E8M0        │
└──────┬──────┘  └──────┬──────┘  └──────┬──────┘
       │                │                │
       ▼                ▼                ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│ L1A Buffer  │  │ L1B Buffer  │  │ Scale Buffer│
│ 2-buffer    │  │ 2-buffer    │  │ SWAT管理    │
└──────┬──────┘  └──────┬──────┘  └──────┬──────┘
       │                │                │
       ▼                ▼                ▼
┌─────────────┐  ┌─────────────┐
│ L0A Buffer  │  │ L0B Buffer  │
│ FP8 block   │  │ FP8 block   │
└──────┬──────┘  └──────┬──────┘
       │                │
       ▼                ▼
    ┌─────────────────────┐
    │   Cube MMAD Unit    │
    │  (矩阵乘加计算)      │
    │  - FP8输入           │
    │  - Scale反量化       │
    │  - BF16累加          │
    └──────────┬──────────┘
               │
               ▼
    ┌─────────────────────┐
    │   L0C Buffer ⭐      │
    │  matmul_out (BF16)  │
    │  [baseM, baseN]     │
    │                     │
    │  ⚠️ 关键：不写回GM   │
    └──────────┬──────────┘
               │
               │ L0C → UB搬运（异步）
               ▼
    ┌─────────────────────┐
    │   UB Buffer ⭐       │
    │  (Vector计算单元)    │
    │                     │
    │  Step1: Copy L0C→UB  │
    │  Step2: GELU计算     │
    │  Step3: DynamicQuant │
    │  Step4: Copy UB→GM   │
    └──────────┬──────────┘
               │
               ▼
    ┌─────────────────────┐     ┌─────────────────────┐
    │   GM (y)            │     │   GM (y_scale)      │
    │   FP8_E4M3FN        │     │   E8M0              │
    │   [M, N]            │     │   [M, N/32]         │
    └─────────────────────┘     └─────────────────────┘
```

### 5.3 无中间GM回写优化

**关键优化点**:
- 传统方式: Matmul → GM → GELU → GM → Quant → GM（3次GM读写）
- 融合方式: Matmul → L0C → UB → GELU → Quant → GM（仅1次GM写入）

**性能提升估算**:
- 减少GM读写次数: 2次（节省 ~40% 带宽）
- L0C→UB搬运: 利用Cube和Vector并行（流水线重叠）
- 整体性能提升: 预估 30-50%

---

## 6. SWAT流水线扩展设计

### 6.1 原始SWAT流水线（QBMM）

```
┌──────────────────────────────────────────────────────────┐
│        SWAT Pipeline for QBMM (2-buffer mode)           │
└──────────────────────────────────────────────────────────┘

BlockIdx = 0:
  ├─ Stage1: Load A[0], B[0] to L1
  ├─ Stage2: MMAD(A[0], B[0]) → L0C
  ├─ Stage3: L0C → GM
  ├─ Stage4: Load A[1], B[1] to L1 (与Stage2并行)
  ├─ Stage5: MMAD(A[1], B[1]) → L0C
  └─ 循环直到所有block计算完成
```

### 6.2 扩展SWAT流水线（融合算子）

```
┌──────────────────────────────────────────────────────────┐
│    SWAT Pipeline for Fusion (Cube + Vector协同)         │
└──────────────────────────────────────────────────────────┘

BlockIdx = 0:
  ├─ Stage1: Load A[0], B[0] to L1 (Cube流水线)
  │     ├─ Load A block → L1A buffer[0]
  │     ├─ Load B block → L1B buffer[0]
  │
  ├─ Stage2: MMAD(A[0], B[0]) → L0C (Cube流水线)
  │     ├─ L1A[0] → L0A → MMAD
  │     ├─ L1B[0] → L0B → MMAD
  │     ├─ L0C输出BF16数据
  │
  ├─ Stage3: Epilogue Compute ⭐新增 (Vector流水线)
  │     ├─ L0C → UB搬运（异步，与Stage4并行）
  │     ├─ UB内GELU计算
  │     ├─ UB内DynamicMXQuant计算
  │     ├─ UB → GM搬运
  │
  ├─ Stage4: Load A[1], B[1] to L1 (与Stage3并行) ⭐关键优化
  │     ├─ Load A block → L1A buffer[1]
  │     ├─ Load B block → L1B buffer[1]
  │
  ├─ Stage5: MMAD(A[1], B[1]) → L0C
  │     ├─ L1A[1] → L0A → MMAD
  │     ├─ L1B[1] → L0B → MMAD
  │
  ├─ Stage6: Epilogue Compute (与Stage7并行)
  │     ├─ L0C → UB → GELU → Quant → GM
  │
  └─ 循环直到所有block计算完成
```

### 6.3 Cube和Vector并行协同

**关键策略**:
```
Time Slot 0: Cube执行Stage2, Vector空闲
Time Slot 1: Cube执行Stage4(Load), Vector执行Stage3(Epilogue) ⭐并行重叠
Time Slot 2: Cube执行Stage5(MMAD), Vector执行Stage6(Epilogue) ⭐并行重叠
Time Slot 3: Cube执行Stage7(Load), Vector执行Stage8(Epilogue) ⭐并行重叠
```

**并行重叠优势**:
- Cube计算和Vector计算并行执行
- 提升整体流水线效率约30%
- 充分利用AIC(AI Core)和AIV(AI Vector)双引擎

---

## 7. TilingData结构设计

### 7.1 融合TilingData结构

```cpp
// 融合算子TilingData（继承QBMM TilingData）
struct FusionTilingData : public DequantBmm::QuantBatchMatmulV3BasicAPITilingData {
    // === 继承QBMM Tiling参数 ===
    DequantBmm::BasicAPICubeTiling matmulTiling;
    DequantBmm::SlidingWindowParams adaptiveSlidingWin;
    
    // === 新增GELU参数 ===
    struct GeluParams {
        bool approximate = true;  // tanh近似模式
        int64_t tempBufSize;      // GELU临时缓冲区大小
    } geluParams;
    
    // === 新增DynamicMXQuant参数 ===
    struct DynamicMxQuantParams {
        int64_t scaleGroupSize = 32;  // MX量化分组大小（固定32）
        int64_t ubBufferSize;         // UB缓冲区大小
        int64_t quantBufSize;         // Quant临时缓冲区大小
        int64_t scaleBufSize;         // Scale缓冲区大小
    } quantParams;
    
    // === 新增流水线参数 ===
    struct FusionPipelineParams {
        int64_t l0c2UbOverlap = 1;    // L0C→UB搬运与下一block计算重叠
        int64_t vectorCubeParallel = 1; // Vector和Cube并行执行
    } pipelineParams;
};
```

### 7.2 Tiling计算策略

**Host端Tiling计算**（op_host/op_tiling）:

```cpp
// 融合算子Tiling计算流程
void CalculateFusionTiling(
    const aclTensor* x1, const aclTensor* x2, 
    const aclTensor* x1_scale, const aclTensor* x2_scale,
    FusionTilingData& tiling) {
    
    // Step1: 计算QBMM基础Tiling（复用现有逻辑）
    CalculateQBMMTiling(x1, x2, x1_scale, x2_scale, tiling.matmulTiling);
    
    // Step2: 计算GELU Tiling参数
    int64_t baseM = tiling.matmulTiling.baseM;
    int64_t baseN = tiling.matmulTiling.baseN;
    tiling.geluParams.tempBufSize = baseM * baseN * 5; // 需要5倍临时缓冲区
    
    // Step3: 计算DynamicMXQuant Tiling参数
    tiling.quantParams.ubBufferSize = baseM * baseN * sizeof(bfloat16_t);
    tiling.quantParams.quantBufSize = baseM * baseN * sizeof(fp8_e4m3fn_t);
    tiling.quantParams.scaleBufSize = baseM * (baseN / 32) * sizeof(fp8_e8m0_t);
    
    // Step4: 计算流水线参数
    // 如果L1缓冲足够，启用Vector和Cube并行
    if (CheckL1BufferCapacity(tiling)) {
        tiling.pipelineParams.vectorCubeParallel = 1;
        tiling.pipelineParams.l0c2UbOverlap = 1;
    }
}
```

---

## 8. 与ops-nn仓库的集成方式

### 8.1 目录结构建议

```
ops-nn/
├─ matmul/
│  └─ qbmm_gelu_dynamicmxquant/  ⭐新增融合算子目录
│     ├─ op_kernel/
│     │  ├─ arch35/
│     │  │  ├─ qbmm_gelu_quant_fusion_blaze.h  ⭐TensorAPI融合kernel
│     │  │  ├─ block_gelu_epilogue.h           ⭐GELU Epilogue模块
│     │  │  ├─ block_dynamic_mx_quant_epilogue.h ⭐Quant Epilogue模块
│     │  │  └─ qbmm_gelu_quant_fusion.cpp      ⭐Kernel入口
│     │  └─ qbmm_gelu_quant_fusion_tiling_data.h ⭐TilingData定义
│     ├─ op_host/
│     │  ├─ op_tiling/
│     │  │  ├─ arch35/
│     │  │  │  ├─ qbmm_gelu_quant_fusion_tiling.cpp ⭐Tiling计算
│     │  │  │  └ qbmm_gelu_quant_fusion_tiling.h
│     │  ├─ op_api/
│     │  │  ├─ aclnn_qbmm_gelu_quant_fusion.cpp ⭐ACLNN接口实现
│     │  │  └ aclnn_qbmm_gelu_quant_fusion.h
│     ├─ docs/
│     │  ├─ aclnnQbmmGeluQuantFusion.md  ⭐API文档
│     ├─ tests/
│     │  ├─ ut/
│     │  │  ├─ test_qbmm_gelu_quant_fusion.cpp ⭐UT测试
│     ├─ examples/
│     │  ├─ test_aclnn_qbmm_gelu_quant_fusion.cpp ⭐测试样例
│     └ README.md
```

### 8.2 Blaze框架复用策略

**复用路径**: `matmul/quant_batch_matmul_v3/op_kernel/arch35/`

**复用组件**:
1. `BlockSchedulerQuantBatchMatmulV3` - 调度器
2. `BlockMmad` - 矩阵乘加模块
3. `GemmUniversal` - Kernel框架
4. TilingData计算框架

**新增组件**:
1. `BlockGeluEpilogue` - GELU模块
2. `BlockDynamicMxQuantEpilogue` - 量化模块
3. `BlockEpilogueFusion` - 融合Epilogue
4. Fusion Tiling计算逻辑

### 8.3 CMake集成

```cmake
# ops-nn/matmul/qbmm_gelu_dynamicmxquant/CMakeLists.txt

set(OP_NAME qbmm_gelu_dynamicmxquant)

# Kernel源文件
set(KERNEL_SRC
    op_kernel/arch35/qbmm_gelu_quant_fusion.cpp
)

# Host源文件
set(HOST_SRC
    op_host/op_tiling/arch35/qbmm_gelu_quant_fusion_tiling.cpp
    op_host/op_api/aclnn_qbmm_gelu_quant_fusion.cpp
)

# 编译选项
ascendc_add_custom_op(${OP_NAME}
    KERNEL_SRC ${KERNEL_SRC}
    HOST_SRC ${HOST_SRC}
    ARCH arch35
)
```

---

## 9. 风险评估与应对策略

### 9.1 技术风险

| 风险项 | 风险等级 | 应对策略 |
|--------|---------|---------|
| **TensorAPI Epilogue扩展** | 高 | 1. 参考现有BlockEpilogueEmpty实现<br>2. 分阶段验证（先GELU，后Quant） |
| **L0C→UB数据搬运** | 中 | 1. 验证L0C到UB的DataCopy API<br>2. 设计异步搬运机制 |
| **SWAT流水线冲突** | 中 | 1. 参考QBMM SWAT实现<br>2. 设计Cube和Vector并行调度 |
| **MX量化精度** | 中 | 1. 参考gelu_quant实现<br>2. 分组ReduceMax优化 |

### 9.2 开发风险

| 风险项 | 风险等级 | 应对策略 |
|--------|---------|---------|
| **Blaze框架理解不足** | 高 | 1. 深入研读qbmm_mx_tensor_api_blaze.h<br>2. 查阅Blaze框架文档 |
| **调试复杂度高** | 中 | 1. 分阶段调试（QBMM→GELU→Quant）<br>2. 使用AscendC::printf调试 |
| **性能优化难度** | 中 | 1. 先实现基础功能<br>2. 后期性能调优 |

---

## 10. 下一步工作

1. **实现方案详细设计**（见下一文档）
   - 详细代码实现
   - 参数传递机制
   - 关键代码示例

2. **开发路线图制定**（见下一文档）
   - 分阶段开发策略
   - 每阶段交付物
   - 预估开发周期

3. **原型验证**
   - 先实现QBMM（复用现有）
   - 后扩展GELU Epilogue
   - 最后集成Quant Epilogue

---

## 附录A: 关键概念解释

### A.1 TensorAPI vs 传统AscendC

| 维度 | TensorAPI | 传统AscendC |
|------|-----------|------------|
| **编程范式** | 声明式模板组合 | 手动流水线管理 |
| **模块化** | 高（Block组件可复用） | 低（定制化实现） |
| **代码量** | 少（几十行组装） | 多（几百行管理） |
| **可维护性** | 高（组件化） | 中（紧密耦合） |
| **性能** | 高（框架优化） | 高（手动优化） |

### A.2 Blaze框架组件

- **BlockScheduler**: 多核切分调度策略
- **BlockMmad**: 矩阵乘加计算模块
- **BlockEpilogue**: 后处理模块（激活、量化等）
- **GemmUniversal**: 通用矩阵乘法Kernel框架

### A.3 MXFP8量化

- **FP8_E4M3FN**: 1符号位 + 4指数位 + 3尾数位，范围[-448, 448]
- **FP8_E8M0**: 1符号位 + 8指数位 + 0尾数位，纯scale格式
- **ScaleGroup**: 每32个元素共享一个scale（MX标准）

---

**文档版本**: v1.0
**创建日期**: 2026-06-01
**作者**: CANNBot
**状态**: 设计阶段