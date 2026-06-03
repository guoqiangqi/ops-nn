# QBMM + GELU + DynamicMXQuant 开发路线图

## 1. 开发阶段划分

### 总览

```
┌────────────────────────────────────────────────────────────┐
│           QBMM + GELU + DynamicMXQuant 开发路线图          │
└────────────────────────────────────────────────────────────┘

阶段0: 环境准备与技术调研（1天）
  │
  ▼
阶段1: QBMM TensorAPI验证（复用现有）（2天）
  │
  ▼
阶段2: BlockGeluEpilogue设计与实现（3天）
  │
  ▼
阶段3: BlockDynamicMxQuantEpilogue设计与实现（4天）
  │
  ▼
阶段4: BlockEpilogueFusion集成（3天）
  │
  ▼
阶段5: 性能优化与测试（2天）
  │
  ▼
总计: 15天（预估）
```

---

## 2. 阶段0: 环境准备与技术调研（1天）

### 2.1 目标

- 确认开发环境配置
- 深入理解TensorAPI和Blaze框架
- 分析参考样例代码

### 2.2 任务清单

| 序号 | 任务 | 优先级 | 预估时间 | 参考资源 |
|-----|------|--------|---------|---------|
| 0.1 | 检查NPU设备状态 | 高 | 0.5小时 | ascendc-env-check skill |
| 0.2 | 验证CANN环境版本 | 高 | 0.5小时 | ascendc-env-check skill |
| 0.3 | 研读qbmm_mx_tensor_api_blaze.h | 高 | 2小时 | matmul/quant_batch_matmul_v3 |
| 0.4 | 研读Blaze框架文档 | 高 | 3小时 | cann-samples/Blaze文档 |
| 0.5 | 分析gelu_quant实现 | 中 | 2小时 | activation/gelu_quant |
| 0.6 | 查阅L0C→UB DataCopy API | 高 | 1小时 | asc-devkit/docs |
| 0.7 | 查阅FP8/E8M0数据类型文档 | 高 | 1小时 | ascendc-npu-arch skill |

### 2.3 关键文档清单

**必读文档**:
1. `matmul/quant_batch_matmul_v3/op_kernel/arch35/qbmm_mx_tensor_api_blaze.h` - TensorAPI QBMM样例
2. `matmul/quant_batch_matmul_v3/README.md` - QBMM算子说明
3. `activation/gelu_quant/README.md` - GELU量化算子说明
4. `ascendc-npu-arch/SKILL.md` - NPU架构知识（arch35特性）

**可选文档**:
1. Blaze框架官方文档（如有）
2. cann-samples中的其他TensorAPI样例

### 2.4 环境检查脚本

```bash
# 检查NPU设备
npu-smi info

# 检查CANN版本
cat /usr/local/Ascend/ascend-toolkit/latest/version.info

# 检查环境变量
echo $ASCEND_HOME
echo $ASCEND_OPP_BUILT_IN
```

### 2.5 交付物

- 环境检查报告（Markdown文档）
- TensorAPI架构理解总结（Markdown文档）
- 关键API使用说明（Markdown文档）

---

## 3. 阶段1: QBMM TensorAPI验证（复用现有）（2天）

### 3.1 目标

- 直接复用现有QBMM TensorAPI实现
- 验证QBMM功能正确性
- 建立性能基线

### 3.2 任务清单

| 序号 | 任务 | 优先级 | 预估时间 | 参考样例 |
|-----|------|--------|---------|---------|
| 1.1 | 编译QBMM算子 | 高 | 1小时 | quant_batch_matmul_v3 |
| 1.2 | 运行QBMM测试用例 | 高 | 2小时 | tests/ut/op_host |
| 1.3 | 验证QBMM精度 | 高 | 3小时 | 对标PyTorch实现 |
| 1.4 | 测量QBMM性能 | 中 | 2小时 | npu-prof工具 |
| 1.5 | 分析QBMM数据流 | 中 | 2小时 | 分析L0C输出位置 |
| 1.6 | 确认Epilogue接口 | 高 | 1小时 | BlockEpilogueEmpty |

### 3.3 参考样例复用策略

**直接复用**:
```cpp
// 文件: matmul/quant_batch_matmul_v3/op_kernel/arch35/
// 复用组件:
//   - qbmm_mx_tensor_api_blaze.h (完整Kernel)
//   - quant_batch_matmul_v3_tiling_data.h (TilingData)
//   - adaptive_sliding_window_mx_basic_api_tiling.cpp (Tiling计算)
```

**修改点**:
- 仅修改BlockEpilogueEmpty → BlockEpilogueFusion（后续阶段）
- 其他组件完全复用

### 3.4 测试数据准备

**测试用例设计**:
| 用例ID | M | K | N | Batch | 描述 |
|--------|---|---|---|-------|------|
| TC1 | 128 | 256 | 64 | 1 | 基础测试 |
| TC2 | 1024 | 4096 | 512 | 1 | 大矩阵测试 |
| TC3 | 128 | 256 | 64 | 8 | Batch测试 |
| TC4 | 1 | 256 | 64 | 1 | 边界测试（M=1） |

### 3.5 交付物

- QBMM功能验证报告（含精度对比）
- QBMM性能基线数据
- Epilogue接口分析文档

---

## 4. 阶段2: BlockGeluEpilogue设计与实现（3天）

### 4.1 目标

- 设计并实现GELU的TensorAPI Epilogue模块
- 验证GELU计算正确性
- 测试L0C→UB数据流

### 4.2 任务清单

| 序号 | 任务 | 优先级 | 领估时间 | 关键点 |
|-----|------|--------|---------|--------|
| 2.1 | 设计BlockGeluEpilogue接口 | 高 | 2小时 | 继承BlockEpilogue基类 |
| 2.2 | 实现GELU计算逻辑 | 高 | 4小时 | tanh近似公式分解 |
| 2.3 | 设计UB缓冲区管理 | 高 | 2小时 | 8倍临时缓冲区 |
| 2.4 | 实现L0C→UB搬运 | 高 | 3小时 | DataCopy API验证 |
| 2.5 | 编写UT测试用例 | 高 | 3小时 | 分级测试（小→大） |
| 2.6 | 精度验证 | 高 | 2小时 | 对标PyTorch GELU |
| 2.7 | 性能测试 | 中 | 2小时 | UB计算效率 |

### 4.3 实现步骤

#### Step1: 接口设计（Day 1上午）

```cpp
// 文件: op_kernel/arch35/block_gelu_epilogue.h
template<typename InputType>
class BlockGeluEpilogue {
public:
    // 初始化缓冲区
    void Init(int64_t tempBufSize);
    
    // GELU计算核心
    void Compute(LocalTensor<InputT>& input, LocalTensor<InputT>& output, int64_t elementCount);
    
private:
    TBuf<TPosition::VECCALC> tempBuf_;  // 8倍临时缓冲区
};
```

#### Step2: GELU公式实现（Day 1下午）

```cpp
// GELU公式分解实现
void Compute(LocalTensor<InputT>& input, LocalTensor<InputT>& output, int64_t count) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    
    // Step1: x^3
    Mul(x3, input, input, count);
    Mul(xCubed, x3, input, count);
    
    // Step2: 0.044715 * x^3
    Muls(term1, xCubed, 0.044715, count);
    
    // Step3: x + 0.044715 * x^3
    Add(term2, input, term1, count);
    
    // Step4: sqrt(2/pi) * term2
    Muls(term3, term2, 0.79788, count);
    
    // Step5: tanh(term3)
    Tanh(tanhRes, term3, count);
    
    // Step6: 1 + tanhRes
    Adds(term4, tanhRes, 1.0, count);
    
    // Step7: 0.5 * x * term4
    Muls(term5, input, 0.5, count);
    Mul(output, term5, term4, count);
}
```

#### Step3: L0C→UB搬运（Day 2上午）

```cpp
// L0C到UB搬运逻辑
void CopyL0C2UB(LocalTensor<bfloat16_t>& l0cBuffer, LocalTensor<bfloat16_t>& ubBuffer) {
    DataCopy(ubBuffer, l0cBuffer, elementCount_);
    
    // ⚠️ 需要验证API:
    // 1. L0C到UB是否支持DataCopy
    // 2. 是否需要特殊的DataCopyParams
    // 3. 是否支持异步搬运
}
```

#### Step4: UT测试（Day 2下午-Day 3）

```cpp
// UT测试用例设计
// tests/ut/op_kernel/test_block_gelu_epilogue.cpp

// Level 0: 8元素测试
void TestGeluLevel0() {
    int64_t elementCount = 8;
    // 输入: [0.0, 0.5, 1.0, 2.0, -0.5, -1.0, -2.0, 3.0]
    // 验证输出精度
}

// Level 1: 1K元素测试
void TestGeluLevel1() {
    int64_t elementCount = 1024;
    // 随机输入数据
    // 对标PyTorch gelu输出
}

// Level 2: 极值测试
void TestGeluLevel2() {
    // 测试FP8范围边界: [-448, 448]
}

// Level 3: 大数据测试
void TestGeluLevel3() {
    int64_t elementCount = 128 * 64;  // 一个block大小
}
```

### 4.4 参考资源

| 资源 | 路径 | 用途 |
|------|------|------|
| GELU量化实现 | activation/gelu_quant/op_kernel/arch35/ | GELU计算逻辑参考 |
| Blaze EpilogueEmpty | blaze/epilogue/block/ | Epilogue接口设计参考 |
| Tanh API文档 | asc-devkit/docs/api/context/ | Tanh API使用说明 |
| DataCopy文档 | asc-devkit/docs/api/context/ | L0C→UB搬运API |

### 4.5 关键风险与应对

| 风险 | 应对策略 |
|------|---------|
| L0C→UB DataCopy不支持 | 1. 查阅asc-devkit文档确认<br>2. 如不支持，需手动通过GM中转（性能损失） |
| GELU精度不达标 | 1. 分段调试公式<br>2. 使用AscendC::printf打印中间值<br>3. 调整临时缓冲区大小 |
| UB缓冲区溢出 | 1. 精确计算缓冲区需求（8倍）<br>2. 分block处理避免溢出 |

### 4.6 交付物

- BlockGeluEpilogue完整实现（含头文件和实现文件）
- UT测试报告（含精度验证）
- L0C→UB数据流验证报告

---

## 5. 阶段3: BlockDynamicMxQuantEpilogue设计与实现（4天）

### 5.1 目标

- 设计并实现DynamicMX量化Epilogue模块
- 验证MX量化正确性（BF16→FP8+E8M0）
- 测试分组ReduceMax计算

### 5.2 任务清单

| 序号 | 任务 | 优先级 | 预估时间 | 关键点 |
|-----|------|--------|---------|--------|
| 3.1 | 设计BlockDynamicMxQuantEpilogue接口 | 高 | 2小时 | 输入BF16，输出FP8+E8M0 |
| 3.2 | 实现分组ReduceMax | 高 | 4小时 | MX_GROUP_SIZE=32 |
| 3.3 | 实现scale计算逻辑 | 高 | 3小时 | maxVal / FP8_MAX |
| 3.4 | 实现E8M0格式转换 | 高 | 4小时 | FP32→E8M0 |
| 3.5 | 实现量化Cast逻辑 | 高 | 2小时 | BF16→FP8_E4M3FN |
| 3.6 | 设计UB→GM搬运 | 中 | 2小时 | 输出FP8和Scale |
| 3.7 | 编写UT测试用例 | 高 | 4小时 | 分级测试 |
| 3.8 | 精度验证 | 高 | 3小时 | 对标MX量化标准 |
| 3.9 | 性能测试 | 中 | 2小时 | ReduceMax效率 |

### 5.3 实现步骤

#### Step1: 接口设计（Day 1上午）

```cpp
// 文件: op_kernel/arch35/block_dynamic_mx_quant_epilogue.h
template<typename InputType, typename OutputType, typename ScaleType>
class BlockDynamicMxQuantEpilogue {
public:
    // 初始化缓冲区
    void Init(int64_t quantBufSize, int64_t scaleBufSize);
    
    // DynamicMX量化核心
    void Compute(
        LocalTensor<InputT>& input,      // BF16 [baseM, baseN]
        LocalTensor<OutputT>& quantOut,  // FP8_E4M3FN [baseM, baseN]
        LocalTensor<ScaleT>& scaleOut,   // E8M0 [baseM, baseN/32]
        int64_t M, int64_t N);
    
private:
    TBuf<TPosition::VECCALC> tempBuf_;    // 3倍临时缓冲区
    TBuf<TPosition::VECCALC> scaleBuf_;   // Scale缓冲区
    TBuf<TPosition::VECCALC> reduceBuf_;  // Reduce结果缓冲区
};
```

#### Step2: 分组ReduceMax实现（Day 1下午）

```cpp
// MX量化分组逻辑
void Compute(LocalTensor<InputT>& input, LocalTensor<OutputT>& quantOut, 
             LocalTensor<ScaleT>& scaleOut, int64_t M, int64_t N) {
    
    int64_t numGroups = N / 32;  // MX_GROUP_SIZE固定为32
    
    for (int64_t g = 0; g < numGroups; g++) {
        // 提取当前组 [M, 32]
        int64_t groupStart = g * 32;
        LocalTensor<InputT> groupInput = input[groupStart * M];
        
        // Step1: 计算绝对值
        LocalTensor<InputT> absData = tempBuf_.Get<InputT>(0);
        Abs(absData, groupInput, M * 32);
        
        // Step2: 转换为FP32进行Reduce
        LocalTensor<float> absFp32 = tempBuf_.Get<float>(1);
        Cast(absFp32, absData, RoundMode::CAST_NONE, M * 32);
        
        // Step3: ReduceMax计算组内最大值
        LocalTensor<float> maxValFp32 = reduceBuf_.Get<float>(0);
        ReduceMax(maxValFp32, absFp32, M * 32);
    }
}
```

#### Step3: Scale计算与E8M0转换（Day 2上午）

```cpp
// Scale计算: scale = maxVal / FP8_MAX
LocalTensor<float> scaleFp32 = scaleBuf_.Get<float>(g);
Div(scaleFp32, maxValFp32, static_cast<float>(448.0));  // FP8_E4M3FN最大值

// E8M0格式转换（关键）
LocalTensor<ScaleT> scaleE8M0 = scaleOut[g * M];
CastE8M0FromFp32(scaleE8M0, scaleFp32, M);

// ⚠️ E8M0转换逻辑需要特殊处理:
// E8M0是纯指数格式: 符号位(1) + 指数位(8) + 尾数位(0)
// 参考: activation/gelu_quant中的E8M0转换实现
```

#### Step4: 量化Cast实现（Day 2下午）

```cpp
// 量化计算: quant = input / scale
LocalTensor<InputT> scaledInput = tempBuf_.Get<InputT>(2);
Div(scaledInput, groupInput, scaleFp32, M * 32);

// Cast到FP8_E4M3FN
LocalTensor<OutputT> quantGroup = quantOut[groupStart * M];
Cast(quantGroup, scaledInput, RoundMode::CAST_RINT, M * 32);
```

#### Step5: UT测试（Day 3-Day 4）

```cpp
// UT测试用例设计
// tests/ut/op_kernel/test_block_dynamic_mx_quant_epilogue.cpp

// Level 0: 单组测试（32元素）
void TestQuantLevel0() {
    int64_t M = 1;
    int64_t N = 32;
    // 输入: BF16数据
    // 输出: FP8 + E8M0 Scale
    // 验证: scale = max(abs(input)) / 448
}

// Level 1: 多组测试（N=64）
void TestQuantLevel1() {
    int64_t M = 128;
    int64_t N = 64;
    // 验证分组逻辑正确性
}

// Level 2: 边界测试（maxVal接近448）
void TestQuantLevel2() {
    // 测试极值情况
}

// Level 3: 大数据测试
void TestQuantLevel3() {
    int64_t M = 128;
    int64_t N = 512;
    // 完整block测试
}
```

### 5.4 参考资源

| 资源 | 路径 | 用途 |
|------|------|------|
| GELU量化E8M0转换 | activation/gelu_quant/op_kernel/arch35/ | E8M0格式转换参考 |
| MX量化标准 | MX Format Specification | 理解MX_GROUP_SIZE=32 |
| ReduceMax API | asc-devkit/docs/api/context/ | ReduceMax API使用 |
| Cast API | asc-devkit/docs/api/context/ | FP16/FP32/FP8 Cast |

### 5.5 关键技术难点

| 难点 | 解决方案 |
|------|---------|
| E8M0格式转换 | 1. 参考gelu_quant实现<br>2. 理解E8M0纯指数格式<br>3. 手动实现指数提取逻辑 |
| ReduceMax效率 | 1. 使用API ReduceMax<br>2. 如果API不支持，手动实现Reduce循环 |
| 分组边界处理 | 1. 确保N是32的倍数<br>2. 尾块特殊处理 |

### 5.6 交付物

- BlockDynamicMxQuantEpilogue完整实现
- UT测试报告（含MX量化精度验证）
- E8M0格式转换说明文档

---

## 6. 阶段4: BlockEpilogueFusion集成（3天）

### 6.1 目标

- 组合GELU和DynamicMXQuant Epilogue模块
- 实现完整融合Epilogue
- 验证QBMM + GELU + Quant完整流程

### 6.2 任务清单

| 序号 | 任务 | 优先级 | 预估时间 | 关键点 |
|-----|------|--------|---------|--------|
| 4.1 | 设计BlockEpilogueFusion接口 | 高 | 2小时 | 组合GELU+Quant |
| 4.2 | 实现融合流水线编排 | 高 | 4小时 | L0C→UB→GELU→Quant→GM |
| 4.3 | 集成到QBMM Kernel | 高 | 3小时 | 修改qbmm_gelu_quant_fusion_blaze.h |
| 4.4 | 设计Fusion TilingData | 高 | 2小时 | 继承QBMM TilingData |
| 4.5 | 实现Tiling计算逻辑 | 高 | 3小时 | Host端Tiling计算 |
| 4.6 | 编写融合UT测试 | 高 | 4小时 | 全流程测试 |
| 4.7 | 端到端精度验证 | 高 | 3小时 | 对标PyTorch三算子串联 |
| 4.8 | 性能测试与分析 | 中 | 2小时 | 对比非融合版本性能 |

### 6.3 实现步骤

#### Step1: 融合Epilogue接口设计（Day 1上午）

```cpp
// 文件: op_kernel/arch35/block_epilogue_fusion.h
template<typename InputType, typename OutputType, typename ScaleType>
class BlockEpilogueFusion {
public:
    struct EpilogueParams {
        bool approximateGelu = true;
        int64_t scaleGroupSize = 32;
        bool enableOverlap = true;
    };
    
    // 初始化（组合子模块）
    void Init(const EpilogueParams& params, int64_t M, int64_t N) {
        geluEpilogue_.Init(...);
        quantEpilogue_.Init(...);
    }
    
    // 融合处理流程
    void Process(
        GM_ADDR gmOutput, GM_ADDR gmScale,
        LocalTensor<InputT>& l0cBuffer) {
        
        // Step1: L0C → UB
        // Step2: GELU
        // Step3: DynamicMXQuant
        // Step4: UB → GM
    }
    
private:
    GeluEpilogue<InputT> geluEpilogue_;
    DynamicMxQuantEpilogue<InputT, OutputT, ScaleT> quantEpilogue_;
};
```

#### Step2: 流水线编排实现（Day 1下午）

```cpp
// 融合流水线逻辑
void Process(GM_ADDR gmOutput, GM_ADDR gmScale, LocalTensor<InputT>& l0cBuffer) {
    int64_t M = baseM_;
    int64_t N = baseN_;
    
    // === Step1: L0C → UB搬运（BF16数据）===
    LocalTensor<InputT> ubInput = l0cInQueue_.Get<InputT>();
    DataCopy(ubInput, l0cBuffer, M * N);
    l0cInQueue_.EnQue(ubInput);
    
    // === Step2: 从队列取出数据 ===
    LocalTensor<InputT> input = l0cInQueue_.DeQue<InputT>();
    
    // === Step3: UB内执行GELU ===
    LocalTensor<InputT> geluOut = ubOutQueue_.Get<InputT>();
    geluEpilogue_.Compute(input, geluOut, M * N);
    
    // === Step4: UB内执行DynamicMXQuant ===
    LocalTensor<OutputT> quantOut = ubOutQueue_.Get<OutputT>();
    LocalTensor<ScaleT> scaleOut = scaleOutQueue_.Get<ScaleT>();
    quantEpilogue_.Compute(geluOut, quantOut, scaleOut, M, N);
    
    // === Step5: UB → GM搬运 ===
    DataCopy(gmOutput, quantOut, M * N);
    DataCopy(gmScale, scaleOut, M * (N / 32));
}
```

#### Step3: 集成到QBMM Kernel（Day 2上午）

```cpp
// 文件: op_kernel/arch35/qbmm_gelu_quant_fusion_blaze.h
// 修改BlockEpilogue定义

// 原始: BlockEpilogueEmpty
using BlockEpilogue = Block::BlockEpilogueEmpty;

// 修改为: BlockEpilogueFusion
using BlockEpilogue = 
    Block::BlockEpilogueFusion<OutType, FinalOutType, ScaleType>;

// Kernel组装保持不变
using FusionKernel = 
    Blaze::Gemm::Kernel::GemmUniversal<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
```

#### Step4: TilingData设计（Day 2下午）

```cpp
// 文件: op_kernel/qbmm_gelu_quant_fusion_tiling_data.h
struct FusionTilingData : public DequantBmm::QuantBatchMatmulV3BasicAPITilingData {
    
    // 继承QBMM参数
    DequantBmm::BasicAPICubeTiling matmulTiling;
    DequantBmm::SlidingWindowParams adaptiveSlidingWin;
    
    // 新增GELU参数
    struct GeluParams {
        bool approximate = true;
        int64_t tempBufSize = 0;
        int64_t ubBufferSize = 0;
    } geluParams;
    
    // 新增DynamicMXQuant参数
    struct DynamicMxQuantParams {
        int64_t scaleGroupSize = 32;
        int64_t quantBufSize = 0;
        int64_t scaleBufSize = 0;
    } quantParams;
    
    // 新增流水线参数
    struct PipelineParams {
        int64_t l0c2UbOverlap = 1;
        int64_t vectorCubeParallel = 1;
    } pipelineParams;
};
```

#### Step5: UT测试（Day 3）

```cpp
// 文件: tests/ut/op_kernel/test_qbmm_gelu_quant_fusion.cpp

// Level 0: 最小规模测试
void TestFusionLevel0() {
    int64_t M = 8;
    int64_t K = 32;
    int64_t N = 32;
    // 输入: FP8 [M, K], FP8 [K, N], E8M0 scales
    // 输出: FP8 [M, N], E8M0 scale
    // 验证完整流程
}

// Level 1: 基础规模测试
void TestFusionLevel1() {
    int64_t M = 128;
    int64_t K = 256;
    int64_t N = 64;
}

// Level 2: Batch测试
void TestFusionLevel2() {
    int64_t M = 128;
    int64_t K = 256;
    int64_t N = 64;
    int64_t Batch = 8;
}

// Level 3: 大规模测试
void TestFusionLevel3() {
    int64_t M = 1024;
    int64_t K = 4096;
    int64_t N = 512;
}
```

### 6.4 精度验证策略

**对标PyTorch实现**:
```python
# PyTorch参考实现
import torch
import torch.nn.functional as F

# Step1: MXFP8量化Matmul（使用torch_npu或自定义实现）
matmul_out = torch_npu.qbmm(x1, x2, x1_scale, x2_scale)  # BF16输出

# Step2: GELU激活
gelu_out = F.gelu(matmul_out, approximate='tanh')  # BF16

# Step3: DynamicMX量化
max_val = gelu_out.abs().max()
scale = max_val / 448.0
quant_out = (gelu_out / scale).round().clamp(-448, 448)  # FP8

# 对比NPU输出
assert torch.allclose(quant_out_npu, quant_out, rtol=1e-3, atol=1e-3)
```

### 6.5 交付物

- BlockEpilogueFusion完整实现
- qbmm_gelu_quant_fusion_blaze.h集成版本
- FusionTilingData完整定义
- 融合算子UT测试报告
- 端到端精度验证报告

---

## 7. 阶段5: 性能优化与测试（2天）

### 7.1 目标

- 性能瓶颈识别与优化
- SWAT流水线调优
- 完整测试与文档编写

### 7.2 任务清单

| 序号 | 任务 | 优先级 | 预估时间 | 关键点 |
|-----|------|--------|---------|--------|
| 5.1 | 性能profiling分析 | 高 | 3小时 | 使用npu-prof工具 |
| 5.2 | 识别性能瓶颈 | 高 | 2小时 | L0C→UB搬运, ReduceMax等 |
| 5.3 | 优化SWAT流水线 | 高 | 4小时 | Cube/Vector并行重叠 |
| 5.4 | 优化UB缓冲区管理 | 中 | 2小时 | 减少临时缓冲区数量 |
| 5.5 | 性能对比测试 | 高 | 3小时 | 对比非融合版本 |
| 5.6 | 稳定性测试 | 高 | 2小时 | 长时间运行测试 |
| 5.7 | 编写算子文档 | 高 | 3小时 | ACLNN API文档 |
| 5.8 | 编写测试报告 | 中 | 2小时 | 功能+性能+精度报告 |

### 7.3 性能优化策略

#### 优化点1: SWAT流水线重叠

```cpp
// BlockScheduler优化
// 增加Epilogue阶段的并行重叠

Time Slot 0: Cube Stage2 (MMAD), Vector空闲
Time Slot 1: Cube Stage4 (Load), Vector Stage3 (Epilogue) ⭐并行重叠
Time Slot 2: Cube Stage5 (MMAD), Vector Stage6 (Epilogue) ⭐并行重叠

// 预估性能提升: 30%
```

#### 优化点2: UB缓冲区复用

```cpp
// 减少临时缓冲区数量
// GELU需要的8倍缓冲区可以复用部分Quant缓冲区

geluEpilogue_.Init(elementCount * 5 * sizeof(InputT));  // 减少到5倍
quantEpilogue_.Init(elementCount * 2 * sizeof(InputT));  // 复用GELU的3倍
```

#### 优化点3: ReduceMax优化

```cpp
// 如果ReduceMax API效率不高，手动优化
// 分组ReduceMax可以使用循环展开

for (int64_t g = 0; g < numGroups; g++) {
    // 手动ReduceMax实现（展开8次）
    LocalTensor<float> maxValFp32;
    for (int64_t i = 0; i < M * 32; i += 8) {
        Max(maxValFp32, absFp32[i], absFp32[i+1]);
        Max(maxValFp32, maxValFp32, absFp32[i+2]);
        ...
    }
}
```

### 7.4 性能测试用例

| 用例ID | M | K | N | Batch | 性能指标 | 目标 |
|--------|---|---|---|-------|---------|------|
| PT1 | 128 | 256 | 64 | 1 | 执行时间(ms) | < 5ms |
| PT2 | 1024 | 4096 | 512 | 1 | AI Core利用率 | > 80% |
| PT3 | 128 | 256 | 64 | 8 | 带宽利用率 | > 70% |
| PT4 | 1024 | 4096 | 512 | 8 | 吞吐量(op/s) | 对比非融合版本 |

### 7.5 交付物

- 性能优化报告（含profiling分析）
- 性能对比报告（融合 vs 非融合）
- 算子文档（ACLNN API文档）
- 完整测试报告（功能+精度+性能）

---

## 8. 开发资源索引

### 8.1 代码样例资源

| 资源 | 路径 | 用途 |
|------|------|------|
| QBMM TensorAPI样例 | matmul/quant_batch_matmul_v3/op_kernel/arch35/ | 直接复用QBMM实现 |
| GELU量化样例 | activation/gelu_quant/op_kernel/arch35/ | GELU计算和E8M0转换参考 |
| Blaze框架组件 | blaze/gemm/block/ | BlockScheduler, BlockMmad等组件 |

### 8.2 文档资源

| 资源 | 路径/来源 | 用途 |
|------|---------|------|
| Blaze框架文档 | cann-samples文档 | TensorAPI架构理解 |
| FP8/E8M0数据类型 | ascendc-npu-arch skill | 数据类型说明 |
| API使用最佳实践 | ascendc-api-best-practices skill | AscendC API用法 |
| NPU架构知识 | ascendc-npu-arch skill | Ascend950特性 |

### 8.3 调试工具

| 工具 | 用途 | 命令 |
|------|------|------|
| npu-smi | NPU设备信息 | `npu-smi info` |
| npu-prof | 性能profiling | `npu-prof --mode profiling` |
| AscendC::printf | Kernel调试 | 在Kernel中打印中间值 |
| ut测试框架 | 单元测试 | `tests/ut/op_kernel/` |

---

## 9. 风险与应对汇总

### 9.1 高优先级风险

| 风险 | 影响 | 应对策略 | 预留时间 |
|------|------|---------|---------|
| L0C→UB DataCopy不支持 | 架构失败 | 1. 查阅文档确认<br>2. 备选方案：GM中转 | +2天 |
| Blaze框架集成困难 | 进度延误 | 1. 深入研读样例<br>2. 分阶段验证 | +3天 |
| E8M0格式转换错误 | 精度失败 | 1. 参考gelu_quant实现<br>2. 手动实现转换逻辑 | +1天 |

### 9.2 中优先级风险

| 风险 | 影响 | 应对策略 | 预留时间 |
|------|------|---------|---------|
| ReduceMax效率低 | 性能不达标 | 1. 手动优化Reduce逻辑<br>2. 循环展开 | +1天 |
| UB缓冲区溢出 | 运行时错误 | 1. 精确计算缓冲区需求<br>2. 分block处理 | +0.5天 |
| SWAT流水线冲突 | 性能下降 | 1. 调整流水线编排<br>2. 减少并行重叠 | +1天 |

---

## 10. 最终交付物清单

### 10.1 代码交付物

| 文件类型 | 文件名 | 描述 |
|---------|--------|------|
| Kernel头文件 | qbmm_gelu_quant_fusion_blaze.h | TensorAPI融合Kernel |
| Epilogue头文件 | block_gelu_epilogue.h | GELU Epilogue模块 |
| Epilogue头文件 | block_dynamic_mx_quant_epilogue.h | DynamicMXQuant Epilogue模块 |
| Epilogue头文件 | block_epilogue_fusion.h | 融合Epilogue组合模块 |
| TilingData头文件 | qbmm_gelu_quant_fusion_tiling_data.h | 融合TilingData定义 |
| Tiling计算文件 | qbmm_gelu_quant_fusion_tiling.cpp | Host端Tiling计算 |
| ACLNN接口文件 | aclnn_qbmm_gelu_quant_fusion.cpp | ACLNN接口实现 |
| Kernel入口文件 | qbmm_gelu_quant_fusion.cpp | Kernel入口实现 |
| UT测试文件 | test_qbmm_gelu_quant_fusion.cpp | UT测试用例 |
| 测试样例文件 | test_aclnn_qbmm_gelu_quant_fusion.cpp | 功能测试样例 |

### 10.2 文档交付物

| 文档类型 | 文件名 | 描述 |
|---------|--------|------|
| 架构设计文档 | qbmm_gelu_dynamicmxquant_tensorapi_architecture.md | 整体架构设计 |
| 实现方案文档 | qbmm_gelu_dynamicmxquant_tensorapi_implementation.md | 详细实现方案 |
| 开发路线图 | qbmm_gelu_dynamicmxquant_tensorapi_roadmap.md | 分阶段开发计划 |
| API文档 | aclnnQbmmGeluQuantFusion.md | ACLNN接口文档 |
| 测试报告 | qbmm_gelu_quant_fusion_test_report.md | 功能+精度+性能测试报告 |

---

## 11. 总结

### 11.1 开发周期预估

| 阶段 | 预估时间 | 关键里程碑 |
|------|---------|-----------|
| 阶段0: 环境准备 | 1天 | 环境验证完成，TensorAPI理解完成 |
| 阶段1: QBMM验证 | 2天 | QBMM功能正确，建立性能基线 |
| 阶段2: GELU Epilogue | 3天 | GELU Epilogue实现完成，精度验证通过 |
| 阶段3: Quant Epilogue | 4天 | DynamicMXQuant Epilogue实现完成，精度验证通过 |
| 阶段4: 融合集成 | 3天 | 融合算子完整流程运行正确 |
| 阶段5: 性能优化 | 2天 | 性能达标，文档完整 |
| **总计** | **15天** | **融合算子完整交付** |

### 11.2 成功标准

| 标准 | 指标 |
|------|------|
| **功能正确性** | 所有测试用例通过（Level 0-3） |
| **精度达标** | rtol ≤ 1e-3, atol ≤ 1e-3（对标PyTorch） |
| **性能达标** | AI Core利用率 > 80%，对比非融合版本提升 > 30% |
| **代码质量** | 无内存泄漏，无运行时错误，代码符合规范 |
| **文档完整** | 架构设计、实现方案、API文档、测试报告齐全 |

---

**文档版本**: v1.0
**创建日期**: 2026-06-01
**作者**: CANNBot
**状态**: 设计阶段