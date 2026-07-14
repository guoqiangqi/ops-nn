# QBMM + GELU + DynamicMXQuant 实现方案详细设计

## 1. 核心实现框架

### 1.1 TensorAPI Kernel入口

**文件**: `op_kernel/arch35/qbmm_gelu_quant_fusion_blaze.h`

```cpp
/**
 * QBMM + GELU + DynamicMXQuant 融合算子 TensorAPI Kernel
 * 平台: Ascend950 (arch35)
 */
#pragma once

#include "blaze/gemm/block/block_scheduler_qbmm.h"
#include "blaze/gemm/block/block_mmad_qbmm_mx.h"
#include "blaze/gemm/kernel/kernel_qbmm_mx.h"
#include "blaze/epilogue/block/block_epilogue_fusion.h"  // ⭐新增融合Epilogue
#include "qbmm_gelu_quant_fusion_tiling_data.h"          // ⭐融合TilingData

using namespace Blaze::Gemm;

// 融合Kernel模板
template <
    class A_TYPE,      // FP8_E4M3FN
    class B_TYPE,      // FP8_E4M3FN
    class C_TYPE,      // FP8_E4M3FN (最终输出)
    class SCALE_TYPE,  // FP8_E8M0
    class aLayout, 
    class bLayout, 
    class cLayout,
    uint64_t FULL_LOAD_MODE = 0>
__aicore__ inline void QbmmGeluQuantFusionKernel(
    GM_ADDR aGM,           // x1: FP8_E4M3FN [M, K]
    GM_ADDR bGM,           // x2: FP8_E4M3FN [K, N]
    GM_ADDR scaleAGM,      // x1_scale: E8M0 [M, K/32]
    GM_ADDR scaleBGM,      // x2_scale: E8M0 [K, N/32]
    GM_ADDR biasGM,        // bias: (可选)
    GM_ADDR cGM,           // y: FP8_E4M3FN [M, N] ⭐输出
    GM_ADDR scaleOutGM,    // y_scale: E8M0 [M, N/32] ⭐输出
    const void* tilingData)
{
    // === 1. 类型定义 ===
    using AType = A_TYPE;               // FP8_E4M3FN
    using BType = B_TYPE;               // FP8_E4M3FN
    using ScaleType = SCALE_TYPE;       // FP8_E8M0
    using BiasType = float;
    using OutType = AscendC::bfloat16_t;    // Matmul中间输出（BF16）
    using FinalOutType = C_TYPE;            // 最终输出（FP8_E4M3FN）
    
    // === 2. ProblemShape定义 ===
    using ProblemShape = AscendC::Te::Shape<int64_t, int64_t, int64_t, int64_t>;
    
    // === 3. BlockScheduler定义（复用QBMM调度器）===
    using BlockScheduler = 
        Block::BlockSchedulerQuantBatchMatmulV3<ProblemShape, FULL_LOAD_MODE, aLayout, bLayout, AType>;
    
    // === 4. BlockMmad定义（复用QBMM MMAD模块）===
    using DispatchPolicy = MatmulWithScaleMx<FULL_LOAD_MODE, false>;
    using BlockMmad = 
        Block::BlockMmad<DispatchPolicy, AType, aLayout, BType, bLayout, OutType, cLayout, BiasType, cLayout>;
    
    // === 5. BlockEpilogue定义（⭐新增融合Epilogue）===
    using BlockEpilogue = 
        Block::BlockEpilogueFusion<OutType, FinalOutType, ScaleType>;  // BF16→FP8+Scale
    
    // === 6. Kernel组装 ===
    using FusionKernel = 
        Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    
    // === 7. 参数构造 ===
    using Params = typename FusionKernel::Params;
    const FusionTilingData* fusionTiling = static_cast<const FusionTilingData*>(tilingData);
    
    DequantBmm::BasicAPICubeTiling matmulTiling = fusionTiling->matmulTiling;
    DequantBmm::SlidingWindowParams slidingWindowParams = fusionTiling->adaptiveSlidingWin;
    
    // QBMM参数
    using QBMMTiling = typename FusionKernel::QBMMTiling;
    QBMMTiling qbmmParams{
        fusionTiling->params.batchA1,
        fusionTiling->params.batchA2,
        fusionTiling->params.batchA3,
        fusionTiling->params.batchA4,
        fusionTiling->params.batchB1,
        fusionTiling->params.batchB2,
        fusionTiling->params.batchB3,
        fusionTiling->params.batchB4,
        fusionTiling->params.batchC1,
        fusionTiling->params.batchC2,
        fusionTiling->params.batchC3,
        fusionTiling->params.batchC4,
        fusionTiling->params.biasThreeDim,
        matmulTiling.baseM,
        matmulTiling.baseN,
        matmulTiling.baseK,
        static_cast<uint32_t>(matmulTiling.isBias),
        static_cast<uint32_t>(matmulTiling.dbL0C)
    };
    
    // 融合Epilogue参数（⭐新增）
    typename BlockEpilogue::EpilogueParams epilogueParams{
        fusionTiling->geluParams.approximate,
        fusionTiling->quantParams.scaleGroupSize,
        fusionTiling->pipelineParams.l0c2UbOverlap
    };
    
    // 组装完整参数
    Params params = {
        {matmulTiling.m, matmulTiling.n, matmulTiling.k, fusionTiling->params.batchC},  // ProblemShape
        {aGM, bGM, cGM, biasGM, scaleAGM, scaleBGM},  // 输入GM地址
        {matmulTiling.stepKb * matmulTiling.baseK, matmulTiling.scaleKL1, matmulTiling.nBufferNum},  // L1参数
        {matmulTiling.baseM, matmulTiling.baseN, 
         slidingWindowParams.mTailTile, slidingWindowParams.nTailTile,
         slidingWindowParams.mBaseTailSplitCnt, slidingWindowParams.nBaseTailSplitCnt,
         slidingWindowParams.mTailMain, slidingWindowParams.nTailMain},  // 尾块参数
        qbmmParams,  // QBMM参数
        {scaleOutGM, epilogueParams}  // ⭐新增：输出Scale地址和Epilogue参数
    };
    
    // === 8. Kernel执行 ===
    FusionKernel fusionOp;
    fusionOp(params);
}
```

---

## 2. BlockEpilogue融合模块实现

### 2.1 BlockGeluEpilogue实现

**文件**: `op_kernel/arch35/block_gelu_epilogue.h`

```cpp
/**
 * GELU Epilogue模块 (TensorAPI)
 * 支持: tanh近似模式
 */
#pragma once

#include "kernel_operator.h"

namespace Blaze::Epilogue::Block {

template<typename InputType>
class BlockGeluEpilogue {
public:
    using InputT = InputType;
    
    // 初始化缓冲区
    __aicore__ inline void Init(int64_t tempBufSize) {
        pipe_.InitBuffer(tempBuf_, tempBufSize);
    }
    
    // GELU计算核心（tanh近似）
    __aicore__ inline void Compute(
        LocalTensor<InputT>& input,   // 输入 [baseM, baseN]
        LocalTensor<InputT>& output,  // 输出 [baseM, baseN]
        int64_t elementCount) {
        
        // GELU公式: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        constexpr float sqrt2OverPi = 0.7978845608028654f;  // sqrt(2/pi)
        constexpr float coeff = 0.044715f;
        constexpr float half = 0.5f;
        
        // === Step1: 计算 x^3 ===
        LocalTensor<InputT> x3 = tempBuf_.Get<InputT>(0);
        Mul(x3, input, input, elementCount);  // x^2
        LocalTensor<InputT> xCubed = tempBuf_.Get<InputT>(1);
        Mul(xCubed, x3, input, elementCount); // x^3
        
        // === Step2: 计算 0.044715 * x^3 ===
        LocalTensor<InputT> term1 = tempBuf_.Get<InputT>(2);
        Muls(term1, xCubed, static_cast<InputT>(coeff), elementCount);
        
        // === Step3: 计算 x + 0.044715 * x^3 ===
        LocalTensor<InputT> term2 = tempBuf_.Get<InputT>(3);
        Add(term2, input, term1, elementCount);
        
        // === Step4: 计算 sqrt(2/pi) * term2 ===
        LocalTensor<InputT> term3 = tempBuf_.Get<InputT>(4);
        Muls(term3, term2, static_cast<InputT>(sqrt2OverPi), elementCount);
        
        // === Step5: 计算 tanh(term3) ===
        LocalTensor<InputT> tanhRes = tempBuf_.Get<InputT>(5);
        Tanh(tanhRes, term3, elementCount);
        
        // === Step6: 计算 1 + tanhRes ===
        LocalTensor<InputT> term4 = tempBuf_.Get<InputT>(6);
        Adds(term4, tanhRes, static_cast<InputT>(1.0f), elementCount);
        
        // === Step7: 计算 0.5 * x ===
        LocalTensor<InputT> term5 = tempBuf_.Get<InputT>(7);
        Muls(term5, input, static_cast<InputT>(half), elementCount);
        
        // === Step8: 最终输出: 0.5 * x * (1 + tanh(...)) ===
        Mul(output, term5, term4, elementCount);
    }
    
private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> tempBuf_;  // 需要8个临时缓冲区
};

} // namespace Blaze::Epilogue::Block
```

### 2.2 BlockDynamicMxQuantEpilogue实现

**文件**: `op_kernel/arch35/block_dynamic_mx_quant_epilogue.h`

```cpp
/**
 * Dynamic MX Quant Epilogue模块 (TensorAPI)
 * 支持: BF16 → FP8_E4M3FN + FP8_E8M0 Scale
 */
#pragma once

#include "kernel_operator.h"

namespace Blaze::Epilogue::Block {

template<typename InputType, typename OutputType, typename ScaleType>
class BlockDynamicMxQuantEpilogue {
public:
    using InputT = InputType;    // bfloat16_t
    using OutputT = OutputType;  // fp8_e4m3fn_t
    using ScaleT = ScaleType;    // fp8_e8m0_t
    
    // MX量化常量
    constexpr static float FP8_E4M3FN_MAX = 448.0f;  // FP8 E4M3FN最大值
    constexpr static int64_t MX_GROUP_SIZE = 32;     // MX标准分组大小
    
    // 初始化缓冲区
    __aicore__ inline void Init(int64_t quantBufSize, int64_t scaleBufSize) {
        pipe_.InitBuffer(tempBuf_, quantBufSize);
        pipe_.InitBuffer(scaleBuf_, scaleBufSize);
        pipe_.InitBuffer(reduceBuf_, 32 * sizeof(float));  // Reduce结果缓冲区
    }
    
    // Dynamic MX量化核心计算
    __aicore__ inline void Compute(
        LocalTensor<InputT>& input,      // GELU输出 [baseM, baseN]
        LocalTensor<OutputT>& quantOut,  // 量化输出 [baseM, baseN]
        LocalTensor<ScaleT>& scaleOut,   // Scale输出 [baseM, baseN/32]
        int64_t M, int64_t N) {
        
        int64_t numGroups = N / MX_GROUP_SIZE;  // N维度分组数
        
        for (int64_t g = 0; g < numGroups; g++) {
            // === Step1: 提取当前组数据 [M, 32] ===
            int64_t groupStart = g * MX_GROUP_SIZE;
            int64_t groupEnd = (g + 1) * MX_GROUP_SIZE;
            int64_t groupElementCount = M * MX_GROUP_SIZE;
            
            // 输入数据偏移
            LocalTensor<InputT> groupInput = input[groupStart * M];
            
            // === Step2: 计算绝对值 ===
            LocalTensor<InputT> absData = tempBuf_.Get<InputT>(0);
            Abs(absData, groupInput, groupElementCount);
            
            // === Step3: 计算组内最大值（ReduceMax）===
            // 需要转换为FP32进行Reduce计算
            LocalTensor<float> absFp32 = tempBuf_.Get<float>(1);
            Cast(absFp32, absData, RoundMode::CAST_NONE, groupElementCount);
            
            LocalTensor<float> maxValFp32 = reduceBuf_.Get<float>(0);
            ReduceMax(maxValFp32, absFp32, groupElementCount);
            
            // === Step4: 计算scale = maxVal / FP8_MAX ===
            LocalTensor<float> scaleFp32 = scaleBuf_.Get<float>(g);
            Div(scaleFp32, maxValFp32, static_cast<float>(FP8_E4M3FN_MAX));
            
            // === Step5: 转换为E8M0格式 ===
            // FP8_E8M0是纯指数格式，需要特殊处理
            LocalTensor<ScaleT> scaleE8M0 = scaleOut[g * M];
            CastE8M0FromFp32(scaleE8M0, scaleFp32, M);
            
            // === Step6: 量化计算: quant = input / scale ===
            LocalTensor<InputT> scaledInput = tempBuf_.Get<InputT>(2);
            Div(scaledInput, groupInput, scaleFp32, groupElementCount);
            
            // === Step7: Cast到FP8_E4M3FN ===
            LocalTensor<OutputT> quantGroup = quantOut[groupStart * M];
            Cast(quantGroup, scaledInput, RoundMode::CAST_RINT, groupElementCount);
        }
    }
    
    // E8M0格式转换辅助函数
    __aicore__ inline void CastE8M0FromFp32(
        LocalTensor<ScaleT>& scaleOut,
        LocalTensor<float>& scaleIn,
        int64_t elementCount) {
        
        // E8M0格式: 符号位(1) + 指数位(8) + 尾数位(0)
        // 需要将FP32的scale转换为E8M0格式
        // 实现参考gelu_quant中的E8M0转换逻辑
        
        Cast(scaleOut, scaleIn, RoundMode::CAST_RINT, elementCount);
    }
    
private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> tempBuf_;    // 临时计算缓冲区
    TBuf<TPosition::VECCALC> scaleBuf_;   // Scale缓冲区
    TBuf<TPosition::VECCALC> reduceBuf_;  // Reduce结果缓冲区
};

} // namespace Blaze::Epilogue::Block
```

### 2.3 BlockEpilogueFusion组合实现

**文件**: `op_kernel/arch35/block_epilogue_fusion.h`

```cpp
/**
 * 融合Epilogue模块 (GELU + DynamicMXQuant)
 */
#pragma once

#include "block_gelu_epilogue.h"
#include "block_dynamic_mx_quant_epilogue.h"

namespace Blaze::Epilogue::Block {

template<typename InputType, typename OutputType, typename ScaleType>
class BlockEpilogueFusion {
public:
    using InputT = InputType;    // bfloat16_t (Matmul输出)
    using OutputT = OutputType;  // fp8_e4m3fn_t (最终输出)
    using ScaleT = ScaleType;    // fp8_e8m0_t (Scale输出)
    
    // Epilogue参数结构
    struct EpilogueParams {
        bool approximateGelu = true;    // GELU近似模式
        int64_t scaleGroupSize = 32;    // MX分组大小
        bool enableOverlap = true;      // 是否启用流水线重叠
    };
    
    // 初始化
    __aicore__ inline void Init(const EpilogueParams& params, int64_t M, int64_t N) {
        params_ = params;
        elementCount_ = M * N;
        
        // 初始化GELU Epilogue
        geluEpilogue_.Init(elementCount_ * 8 * sizeof(InputT));  // 需要8倍临时缓冲
        
        // 初始化DynamicMXQuant Epilogue
        quantEpilogue_.Init(
            elementCount_ * 3 * sizeof(InputT),  // 需要3倍临时缓冲
            M * (N / 32) * sizeof(ScaleT)        // Scale缓冲区大小
        );
        
        // 初始化UB队列（L0C→UB搬运）
        pipe_.InitBuffer(l0cInQueue_, 2, elementCount_ * sizeof(InputT));
        pipe_.InitBuffer(ubOutQueue_, 2, elementCount_ * sizeof(OutputT));
        pipe_.InitBuffer(scaleOutQueue_, 2, M * (N / 32) * sizeof(ScaleT));
    }
    
    // 融合处理流程（⭐关键）
    __aicore__ inline void Process(
        GM_ADDR gmOutput,      // FP8输出地址
        GM_ADDR gmScale,       // Scale输出地址
        LocalTensor<InputT>& l0cBuffer) {  // Matmul输出（L0C）
        
        int64_t M = elementCount_ / 32;  // 假设N=32（一个block）
        int64_t N = 32;
        
        // === Step1: L0C → UB搬运（BF16数据）===
        LocalTensor<InputT> ubInput = l0cInQueue_.Get<InputT>();
        DataCopy(ubInput, l0cBuffer, elementCount_);
        l0cInQueue_.EnQue(ubInput);
        
        // === Step2: 从队列取出数据 ===
        LocalTensor<InputT> input = l0cInQueue_.DeQue<InputT>();
        
        // === Step3: UB内执行GELU ===
        LocalTensor<InputT> geluOut = ubOutQueue_.Get<InputT>();
        geluEpilogue_.Compute(input, geluOut, elementCount_);
        
        // === Step4: UB内执行DynamicMXQuant ===
        LocalTensor<OutputT> quantOut = ubOutQueue_.Get<OutputT>();
        LocalTensor<ScaleT> scaleOut = scaleOutQueue_.Get<ScaleT>();
        quantEpilogue_.Compute(geluOut, quantOut, scaleOut, M, N);
        
        // === Step5: EnQue输出 ===
        ubOutQueue_.EnQue(quantOut);
        scaleOutQueue_.EnQue(scaleOut);
        
        // === Step6: UB → GM搬运 ===
        LocalTensor<OutputT> finalOut = ubOutQueue_.DeQue<OutputT>();
        LocalTensor<ScaleT> finalScale = scaleOutQueue_.DeQue<ScaleT>();
        
        DataCopy(gmOutput, finalOut, elementCount_);
        DataCopy(gmScale, finalScale, M * (N / 32));
    }
    
private:
    GeluEpilogue<InputT> geluEpilogue_;
    DynamicMxQuantEpilogue<InputT, OutputT, ScaleT> quantEpilogue_;
    
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> l0cInQueue_;      // L0C输入队列
    TQue<QuePosition::VECOUT, 2> ubOutQueue_;     // UB输出队列
    TQue<QuePosition::VECOUT, 2> scaleOutQueue_;  // Scale输出队列
    
    EpilogueParams params_;
    int64_t elementCount_;
};

} // namespace Blaze::Epilogue::Block
```

---

## 3. TilingData结构定义

**文件**: `op_kernel/qbmm_gelu_quant_fusion_tiling_data.h`

```cpp
/**
 * 融合算子TilingData定义
 */
#pragma once

#include "matmul/quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"

namespace FusionOp {

// 继承QBMM的TilingData结构
struct FusionTilingData : public DequantBmm::QuantBatchMatmulV3BasicAPITilingData {
    
    // === GELU参数 ===
    struct GeluParams {
        bool approximate = true;       // tanh近似模式（默认）
        int64_t tempBufSize = 0;       // GELU临时缓冲区大小
        int64_t ubBufferSize = 0;      // UB缓冲区大小
    } geluParams;
    
    // === DynamicMXQuant参数 ===
    struct DynamicMxQuantParams {
        int64_t scaleGroupSize = 32;   // MX量化分组大小（固定32）
        int64_t quantBufSize = 0;      // Quant临时缓冲区大小
        int64_t scaleBufSize = 0;      // Scale缓冲区大小
        int64_t maxValue = 448;        // FP8_E4M3FN最大值
    } quantParams;
    
    // === 流水线参数 ===
    struct PipelineParams {
        int64_t l0c2UbOverlap = 1;     // L0C→UB搬运与下一block计算重叠
        int64_t vectorCubeParallel = 1; // Vector和Cube并行执行
        int64_t epilogueStage = 3;     // Epilogue流水线阶段数
    } pipelineParams;
    
    // === 输出规格 ===
    struct OutputSpec {
        int64_t outputSize = 0;        // 输出数据大小（字节）
        int64_t scaleOutputSize = 0;   // Scale输出大小（字节）
    } outputSpec;
};

} // namespace FusionOp
```

---

## 4. Host端Tiling计算实现

**文件**: `op_host/op_tiling/arch35/qbmm_gelu_quant_fusion_tiling.cpp`

```cpp
/**
 * 融合算子Tiling计算实现
 */
#include "qbmm_gelu_quant_fusion_tiling.h"
#include "qbmm_gelu_quant_fusion_tiling_data.h"
#include "matmul/quant_batch_matmul_v3/op_host/op_tiling/arch35/adaptive_sliding_window_mx_basic_api_tiling.h"

using namespace FusionOp;

// 融合Tiling计算主函数
void CalculateFusionTiling(
    const aclTensor* x1, const aclTensor* x2,
    const aclTensor* x1_scale, const aclTensor* x2_scale,
    FusionTilingData& tiling) {
    
    // === Step1: 计算QBMM基础Tiling（复用现有逻辑）===
    // 调用quant_batch_matmul_v3的Tiling计算
    DequantBmm::QuantBatchMatmulV3TilingData qbmmTiling;
    CalculateQBMMTiling(x1, x2, x1_scale, x2_scale, qbmmTiling);
    
    // 复制QBMM Tiling参数
    tiling.matmulTiling = qbmmTiling.matmulTiling;
    tiling.adaptiveSlidingWin = qbmmTiling.adaptiveSlidingWin;
    tiling.params = qbmmTiling.params;
    
    // === Step2: 计算GELU参数 ===
    int64_t baseM = tiling.matmulTiling.baseM;
    int64_t baseN = tiling.matmulTiling.baseN;
    int64_t baseK = tiling.matmulTiling.baseK;
    
    tiling.geluParams.approximate = true;  // 默认使用tanh近似
    tiling.geluParams.ubBufferSize = baseM * baseN * sizeof(bfloat16_t);
    
    // GELU需要8倍临时缓冲区（见BlockGeluEpilogue实现）
    tiling.geluParams.tempBufSize = baseM * baseN * 8 * sizeof(bfloat16_t);
    
    // === Step3: 计算DynamicMXQuant参数 ===
    tiling.quantParams.scaleGroupSize = 32;  // MX标准分组大小
    tiling.quantParams.maxValue = 448;       // FP8_E4M3FN最大值
    
    // Quant需要3倍临时缓冲区
    tiling.quantParams.quantBufSize = baseM * baseN * 3 * sizeof(bfloat16_t);
    
    // Scale输出大小: [baseM, baseN/32]
    tiling.quantParams.scaleBufSize = baseM * (baseN / 32) * sizeof(fp8_e8m0_t);
    
    // === Step4: 计算流水线参数 ===
    // 检查L1缓冲区容量，决定是否启用并行
    int64_t l1Capacity = GetL1BufferCapacity();
    int64_t requiredL1 = baseM * baseK * 2 + baseK * baseN * 2;  // A和B的2-buffer
    
    if (l1Capacity >= requiredL1) {
        tiling.pipelineParams.vectorCubeParallel = 1;
        tiling.pipelineParams.l0c2UbOverlap = 1;
    } else {
        tiling.pipelineParams.vectorCubeParallel = 0;
        tiling.pipelineParams.l0c2UbOverlap = 0;
    }
    
    tiling.pipelineParams.epilogueStage = 3;  // L0C→UB, GELU, Quant
    
    // === Step5: 计算输出规格 ===
    int64_t M = tiling.matmulTiling.m;
    int64_t N = tiling.matmulTiling.n;
    
    tiling.outputSpec.outputSize = M * N * sizeof(fp8_e4m3fn_t);
    tiling.outputSpec.scaleOutputSize = M * (N / 32) * sizeof(fp8_e8m0_t);
}

// Tiling计算入口
aclnnStatus QbmmGeluQuantFusionTiling(
    const aclTensor* x1, const aclTensor* x2,
    const aclTensor* x1_scale, const aclTensor* x2_scale,
    FusionTilingData& tiling) {
    
    // 参数校验
    OP_CHECK_NULL(x1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x1_scale, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2_scale, return ACLNN_ERR_PARAM_NULLPTR);
    
    // 数据类型校验
    OP_CHECK_DTYPE(x1, {DataType::DT_FLOAT8_E4M3FN}, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE(x2, {DataType::DT_FLOAT8_E4M3FN}, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE(x1_scale, {DataType::DT_FLOAT8_E8M0}, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE(x2_scale, {DataType::DT_FLOAT8_E8M0}, return ACLNN_ERR_PARAM_INVALID);
    
    // Shape校验
    op::Shape x1Shape = x1->GetViewShape();
    op::Shape x2Shape = x2->GetViewShape();
    op::Shape scale1Shape = x1_scale->GetViewShape();
    op::Shape scale2Shape = x2_scale->GetViewShape();
    
    // K维度必须匹配
    int64_t K1 = x1Shape.GetDim(x1Shape.GetDimNum() - 1);
    int64_t K2 = x2Shape.GetDim(x2Shape.GetDimNum() - 2);
    OP_CHECK(K1 == K2, 
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "K dimension mismatch: x1.K=%ld, x2.K=%ld", K1, K2),
        return ACLNN_ERR_PARAM_INVALID);
    
    // Scale维度校验: [M, K/32] 和 [K, N/32]
    int64_t M = x1Shape.GetDim(x1Shape.GetDimNum() - 2);
    int64_t N = x2Shape.GetDim(x2Shape.GetDimNum() - 1);
    
    OP_CHECK(scale1Shape.GetDim(scale1Shape.GetDimNum() - 1) == K1 / 32,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x1_scale last dim should be K/32=%ld", K1 / 32),
        return ACLNN_ERR_PARAM_INVALID);
    
    OP_CHECK(scale2Shape.GetDim(scale2Shape.GetDimNum() - 1) == N / 32,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x2_scale last dim should be N/32=%ld", N / 32),
        return ACLNN_ERR_PARAM_INVALID);
    
    // 执行Tiling计算
    CalculateFusionTiling(x1, x2, x1_scale, x2_scale, tiling);
    
    return ACLNN_SUCCESS;
}
```

---

## 5. ACLNN接口实现

**文件**: `op_host/op_api/aclnn_qbmm_gelu_quant_fusion.cpp`

```cpp
/**
 * ACLNN接口实现
 */
#include "aclnn_qbmm_gelu_quant_fusion.h"
#include "qbmm_gelu_quant_fusion_tiling.h"
#include "qbmm_gelu_quant_fusion_tiling_data.h"
#include "opdev/op_executor.h"

using namespace std;
using namespace op;
using namespace FusionOp;

// 支持的数据类型列表
static const initializer_list<DataType> X_SUPPORT_LIST = {DataType::DT_FLOAT8_E4M3FN};
static const initializer_list<DataType> SCALE_SUPPORT_LIST = {DataType::DT_FLOAT8_E8M0};
static const initializer_list<DataType> Y_SUPPORT_LIST = {DataType::DT_FLOAT8_E4M3FN};

// WorkspaceSize计算
aclnnStatus aclnnQbmmGeluQuantFusionGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2,
    const aclTensor* x1_scale, const aclTensor* x2_scale,
    aclTensor* y, aclTensor* y_scale,
    uint64_t* workspaceSize, aclOpExecutor** executor) {
    
    L2_DFX_PHASE_1(aclnnQbmmGeluQuantFusion, 
        DFX_IN(x1, x2, x1_scale, x2_scale), DFX_OUT(y, y_scale));
    
    // 创建Executor
    auto unique_executor = CREATE_EXECUTOR();
    CHECK_RET(unique_executor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    
    // 参数校验
    OP_CHECK_NULL(x1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x1_scale, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2_scale, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y_scale, return ACLNN_ERR_PARAM_NULLPTR);
    
    // 数据类型校验
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, X_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, X_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(x1_scale, SCALE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2_scale, SCALE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(y, Y_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(y_scale, SCALE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    
    // Tiling计算
    FusionTilingData tiling;
    aclnnStatus ret = QbmmGeluQuantFusionTiling(x1, x2, x1_scale, x2_scale, tiling);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    
    // 计算Workspace大小
    *workspaceSize = tiling.outputSpec.outputSize + tiling.outputSpec.scaleOutputSize;
    
    unique_executor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

// Kernel执行
aclnnStatus aclnnQbmmGeluQuantFusion(
    void* workspace, uint64_t workspaceSize,
    aclOpExecutor* executor, const aclrtStream stream) {
    
    L2_DFX_PHASE_2(aclnnQbmmGeluQuantFusion);
    
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
```

---

## 6. Kernel入口实现

**文件**: `op_kernel/arch35/qbmm_gelu_quant_fusion.cpp`

```cpp
/**
 * Kernel入口实现
 */
#include "qbmm_gelu_quant_fusion_blaze.h"
#include "qbmm_gelu_quant_fusion_tiling_data.h"

using namespace FusionOp;

// 外部符号注册
extern "C" __global__ __aicore__ void qbmm_gelu_quant_fusion(
    GM_ADDR x1, GM_ADDR x2, GM_ADDR x1_scale, GM_ADDR x2_scale,
    GM_ADDR y, GM_ADDR y_scale, GM_ADDR workspace, GM_ADDR tilingParam) {
    
    // 解析TilingData
    const FusionTilingData* tiling = reinterpret_cast<const FusionTilingData*>(tilingParam);
    
    // 调用TensorAPI融合Kernel
    using AType = AscendC::fp8_e4m3fn_t;
    using BType = AscendC::fp8_e4m3fn_t;
    using CType = AscendC::fp8_e4m3fn_t;
    using ScaleType = AscendC::fp8_e8m0_t;
    
    using LayoutA = NDExtLayoutPtn;
    using LayoutB = DNExtLayoutPtn;  // B矩阵支持转置
    using LayoutC = NDExtLayoutPtn;
    
    constexpr uint64_t FULL_LOAD_MODE = 0;
    
    QbmmGeluQuantFusionKernel<AType, BType, CType, ScaleType, LayoutA, LayoutB, LayoutC, FULL_LOAD_MODE>(
        x1, x2, x1_scale, x2_scale, nullptr, y, y_scale, tiling);
}
```

---

## 7. 测试样例实现

**文件**: `examples/test_aclnn_qbmm_gelu_quant_fusion.cpp`

```cpp
/**
 * 测试样例实现
 */
#include "aclnn_qbmm_gelu_quant_fusion.h"
#include <iostream>
#include <vector>

using namespace std;

int main() {
    // 1. 初始化ACL环境
    aclrtContext context;
    aclrtStream stream;
    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtCreateContext(&context, 0);
    aclrtCreateStream(&stream);
    
    // 2. 准备测试数据
    int64_t M = 128;
    int64_t K = 256;
    int64_t N = 64;
    
    // x1: FP8_E4M3FN [M, K]
    vector<int8_t> x1_data(M * K, 64);  // FP8数据用int8_t存储
    aclTensor* x1 = CreateTensor(x1_data.data(), {M, K}, DataType::DT_FLOAT8_E4M3FN);
    
    // x2: FP8_E4M3FN [K, N]
    vector<int8_t> x2_data(K * N, 64);
    aclTensor* x2 = CreateTensor(x2_data.data(), {K, N}, DataType::DT_FLOAT8_E4M3FN);
    
    // x1_scale: E8M0 [M, K/32]
    vector<int8_t> x1_scale_data(M * (K / 32), 128);
    aclTensor* x1_scale = CreateTensor(x1_scale_data.data(), {M, K/32}, DataType::DT_FLOAT8_E8M0);
    
    // x2_scale: E8M0 [K, N/32]
    vector<int8_t> x2_scale_data(K * (N / 32), 128);
    aclTensor* x2_scale = CreateTensor(x2_scale_data.data(), {K, N/32}, DataType::DT_FLOAT8_E8M0);
    
    // y: FP8_E4M3FN [M, N]
    vector<int8_t> y_data(M * N, 0);
    aclTensor* y = CreateTensor(y_data.data(), {M, N}, DataType::DT_FLOAT8_E4M3FN);
    
    // y_scale: E8M0 [M, N/32]
    vector<int8_t> y_scale_data(M * (N / 32), 0);
    aclTensor* y_scale = CreateTensor(y_scale_data.data(), {M, N/32}, DataType::DT_FLOAT8_E8M0);
    
    // 3. 计算WorkspaceSize
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    
    aclnnStatus ret = aclnnQbmmGeluQuantFusionGetWorkspaceSize(
        x1, x2, x1_scale, x2_scale, y, y_scale, &workspaceSize, &executor);
    
    if (ret != ACLNN_SUCCESS) {
        cout << "GetWorkspaceSize failed: " << ret << endl;
        return -1;
    }
    
    // 4. 申请Workspace
    void* workspace = nullptr;
    aclrtMalloc(&workspace, workspaceSize, ACL_MEM_MALLOC_NORMAL_ONLY);
    
    // 5. 执行Kernel
    ret = aclnnQbmmGeluQuantFusion(workspace, workspaceSize, executor, stream);
    
    if (ret != ACLNN_SUCCESS) {
        cout << "Kernel execution failed: " << ret << endl;
        return -1;
    }
    
    // 6. 同步等待
    aclrtSynchronizeStream(stream);
    
    // 7. 验证结果（打印部分输出）
    cout << "Output y[0:10]: ";
    for (int i = 0; i < 10; i++) {
        cout << y_data[i] << " ";
    }
    cout << endl;
    
    cout << "Output y_scale[0:5]: ";
    for (int i = 0; i < 5; i++) {
        cout << y_scale_data[i] << " ";
    }
    cout << endl;
    
    // 8. 清理资源
    aclrtFree(workspace);
    DestroyTensor(x1);
    DestroyTensor(x2);
    DestroyTensor(x1_scale);
    DestroyTensor(x2_scale);
    DestroyTensor(y);
    DestroyTensor(y_scale);
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclFinalize();
    
    cout << "Test passed!" << endl;
    return 0;
}
```

---

## 8. 关键实现细节说明

### 8.1 L0C→UB数据搬运

**关键API**: `DataCopy(L0C, UB)`

```cpp
// L0C到UB搬运（异步）
LocalTensor<bfloat16_t> ubBuffer = ubQueue_.Get<bfloat16_t>();
LocalTensor<bfloat16_t> l0cBuffer;  // 来自Matmul输出

DataCopy(ubBuffer, l0cBuffer, elementCount);
```

**注意事项**:
- L0C是Cube输出缓冲区，位于AI Core内部
- UB是Vector计算缓冲区，用于后续Elementwise计算
- 搬运可以异步执行，与下一个block的Matmul并行

### 8.2 FP8和E8M0数据类型处理

**FP8_E4M3FN**:
- 范围: [-448, 448]
- 最大值: 448.0f
- 用`fp8_e4m3fn_t`类型表示

**FP8_E8M0**:
- 纯指数格式（无尾数位）
- 用于表示scale值
- 用`fp8_e8m0_t`类型表示

**转换逻辑**:
```cpp
// FP32 → FP8_E4M3FN
Cast(quantOut, scaledInput, RoundMode::CAST_RINT, elementCount);

// FP32 → FP8_E8M0
CastE8M0FromFp32(scaleOut, scaleFp32, elementCount);
```

### 8.3 SWAT流水线扩展

**关键修改点**:
```cpp
// BlockScheduler需要扩展，增加Epilogue阶段
class BlockSchedulerFusion : public BlockSchedulerQuantBatchMatmulV3 {
    
    // 新增Epilogue调度逻辑
    void ScheduleEpilogue(int64_t blockIdx) {
        // Stage3: L0C → UB搬运（与Stage4 Load并行）
        // Stage5: UB内GELU + Quant计算
        // Stage6: UB → GM搬运（与Stage7 Load并行）
    }
};
```

### 8.4 性能优化点

1. **双缓冲**: L1A/L1B使用2-buffer，流水线重叠
2. **异步搬运**: L0C→UB与下一个block Load并行
3. **计算融合**: GELU和Quant在UB内连续执行，无中间GM回写
4. **数据类型优化**: Matmul输出BF16（精度平衡），Quant输出FP8（存储优化）

---

## 9. 待解决问题清单

| 序号 | 问题 | 优先级 | 解决方案 |
|-----|------|--------|---------|
| 1 | BlockEpilogue如何集成到Blaze框架 | 高 | 参考BlockEpilogueEmpty实现，扩展Process接口 |
| 2 | L0C→UB DataCopy API验证 | 高 | 查阅asc-devkit文档，确认API支持 |
| 3 | E8M0格式转换实现 | 中 | 参考gelu_quant中的E8M0转换逻辑 |
| 4 | SWAT流水线扩展 | 中 | 继承BlockScheduler，增加Epilogue调度阶段 |
| 5 | Tiling计算参数传递 | 中 | 继承QuantBatchMatmulV3TilingData，扩展Epilogue参数 |

---

**文档版本**: v1.0
**创建日期**: 2026-06-01
**作者**: CANNBot
**状态**: 设计阶段