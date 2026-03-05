# AddRmsNormDynamicMxQuant 新增算子设计文档(R全载模板+FP8Mx量化)

## 1. 概述

### 
本次生成任务只针对（R全载模板+FP8Mx量化）的tiling部分,由于shape输入shape抽象为[A, R]，代码生成只有尾轴量化场景。beta为可选输入，Rstd为可选输出。AddRmsNormDynamicMxQuant Tiling测切分逻辑可参照add_rms_norm_tiling_arch35.cpp的全载切分。生成算子在./norm目录下新增算子文件夹。


### 1.1 算子功能

AddRmsNormDynamicMxQuant 是一个融合算子，将 **AddRmsNorm** 和 **DynamicMxQuant** 两个算子进行端到端融合。该算子在大模型推理场景中，通过将归一化和量化操作合并执行，减少中间结果的 Global Memory 读写，提升整体性能。

### 1.2 计算公式

**Step 1: Add + RmsNorm (AddRmsNorm)**
$$
x = x1 + x2
$$
$$
\text{RmsNorm}(x) = \frac{x}{\text{Rms}(x)} \cdot \gamma, \quad \text{where} \quad \text{Rms}(x) = \sqrt{\frac{1}{n}\sum_{i=1}^{n}x_i^2 + \epsilon}
$$

**Step 2: Dynamic MX Quantization (DynamicMxQuant)**


### 1.3 产品支持情况

| 产品 | 是否支持 |
|------|----------|
| Ascend 950PR/Ascend 950DT | **√** |
| Atlas A3 训练系列产品/Atlas A3 推理系列产品 | × |
| Atlas A2 训练系列产品/Atlas A2 推理系列产品 | × |

> **注意**: 由于 DynamicMxQuant 仅支持 Ascend 950 系列，融合算子也仅支持该系列。

---

## 2. 接口设计

### 2.1 函数原型

```cpp
aclnnStatus aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize(
    const aclTensor *x1,              // 输入1: Add的第一个输入
    const aclTensor *x2,              // 输入2: Add的第二个输入
    const aclTensor *gamma,           // 输入3: RmsNorm的缩放因子
    const aclTensor *betaOptional,    // 输入4: RmsNorm的扩展输入
    double           epsilon,         // 属性: 数值稳定性参数
    char            *roundMode,       // 属性: 舍入模式 ("rint"/"floor"/"round")
    int64_t          dstType,         // 属性: 目标量化类型 (35/36/40/41)
    int64_t          quantAlg,        // 属性: 量化计算算法 (0或1)
    aclTensor       *yOut,            // 输出1: 量化后的结果
    aclTensor       *mxscaleOut,      // 输出2: 量化尺度
    aclTensor       *rstdOut,         // 输出3: RmsNorm的标准差倒数 
    aclTensor       *xOut,            // 输出4: Add的结果 
    uint64_t        *workspaceSize,
    aclOpExecutor  **executor);

aclnnStatus aclnnAddRmsNormDynamicMxQuant(
    void          *workspace,
    uint64_t       workspaceSize,
    aclOpExecutor *executor,
    aclrtStream    stream);
```

### 2.2 参数说明

#### 输入参数

| 参数名 | 类型 | 描述 | 约束 |
|--------|------|------|------|
| x1 | aclTensor* | Add计算的第一个输入 | 不支持空Tensor; shape 2-8维 |
| x2 | aclTensor* | Add计算的第二个输入 | shape和dtype需与x1一致 |
| gamma | aclTensor* | RmsNorm的缩放因子 | shape只支持一维 |
| betaOptional | aclTensor* | RmsNorm的可选扩展输入 | shape只支持一维 |
| epsilon | double | 数值稳定性参数 | >= 0, 建议 1e-6 |
| roundMode | string | 舍入模式 | "rint"/"floor"/"round" |
| dstType | int64_t | 目标量化类型 | 35(E5M2)/36(E4M3)/40(E2M1)/41(E1M2) |
| quantAlg | int64_t | 量化计算算法 | 0(标准MX)/1(CuBLAS兼容, 仅FP8) |

#### 输出参数

| 参数名 | 类型 | 描述 | shape约束 |
|--------|------|------|-----------|
| yOut | aclTensor* | 量化结果 | 与AddRmsNorm输出shape一致 |
| mxscaleOut | aclTensor* | 量化尺度 | Shape为norm轴上为x的对应轴的值除以blocksize向上取整，并对其进行偶数pad，pad值填充为0 |
| rstdOut | aclTensor* | 标准差倒数(可选) | 前几维与x一致 |
| xOut | aclTensor* | Add结果 | 与x1 shape一致 |

#### 数据类型组合

| x1/x2/gamma/beta | yOut | mxscaleOut | rstdOut | xOut |
|-------------|------|------------|---------|------|
| FLOAT16 | FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT32 | FLOAT16 |
| FLOAT16 | FLOAT4_E1M2 | FLOAT8_E8M0 | FLOAT32 | FLOAT16 |
| FLOAT16 | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT32 | FLOAT16 |
| FLOAT16 | FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT32 | FLOAT16 |
| BFLOAT16 | FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT32 | BFLOAT16 |
| BFLOAT16 | FLOAT4_E1M2 | FLOAT8_E8M0 | FLOAT32 | BFLOAT16 |
| BFLOAT16 | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT32 | BFLOAT16 |
| BFLOAT16 | FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT32 | BFLOAT16 |

| x1/x2 |gamma/beta| yOut | mxscaleOut | rstdOut | xOut |
|-------|----------|------|------------|---------|------|
| FLOAT16 |FLOAT32| FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT32 | FLOAT16 |
| FLOAT16 |FLOAT32|FLOAT4_E1M2 | FLOAT8_E8M0 | FLOAT32 | FLOAT16 |
| FLOAT16 |FLOAT32|FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT32 | FLOAT16 |
| FLOAT16 |FLOAT32| FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT32 | FLOAT16 |
| BFLOAT16 |FLOAT32| FLOAT4_E2M1 | FLOAT8_E8M0 | FLOAT32 | BFLOAT16 |
| BFLOAT16 |FLOAT32| FLOAT4_E1M2 | FLOAT8_E8M0 | FLOAT32 | BFLOAT16 |
| BFLOAT16 |FLOAT32| FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT32 | BFLOAT16 |
| BFLOAT16 |FLOAT32| FLOAT8_E5M2 | FLOAT8_E8M0 | FLOAT32 | BFLOAT16 |

---

## 3. 算子实现设计

### 3.1 Tiling 策略

#### 3.1.1 切分维度定义

本次生成任务只针对（R全载模板+FP8Mx量化）的tiling部分,由于shape输入shape抽象为[A, R]，代码生成只有尾轴量化场景。

融合算子切分策略参照 AddRmsNorm算子 的切分方法


```
shape抽象：
输入 x1/x2: [A, R]  (A为batch维度聚合, R为需要norm的维度) ---AddRmsNorm部分
gamma: [R] 或 [1, R] ---AddRmsNorm部分

输入 ytmp: [A, CeilDiv(R,32), 32]---DynamicMxQuant部分
输出 mxScale: [A, CeilAlign(CeilDiv(R,32),2)]
输出 y: [A, R]

切分策略:
AddRmsNormDynamicMxQuant Tiling测切分逻辑可参照add_rms_norm_tiling_arch35.cpp的全载切分。
核心：多核切分在A轴,先切多核，再切UB，根据UB上的buffer分配计算出可以全载的R轴的数量。

需要用到的tilingdata结构体，大部分参照AddRmsNorm,缺少部分参照DynamicMxQuant部分
```

#### 3.1.2 UB 空间规划

```
总UB空间分配: InQue + OutQue + TmpBuffer
├── x1_Q: DoubleBuffer_2 * R_Align * xSize * A        // 输入x1
├── x2_Q: DoubleBuffer_2 * R_Align * xSize * A        // 输入x2 
├── gamma_Q: R_Align * gammaSize         // 输入gamma
├── beta_Q: R_Align * gammaSize   // 输入bata
├── x_Q: DoubleBuffer_2 * R_Align * xSize * A         // 输出x
├── rstd_Q: DoubleBuffer_2 * FP32Size * A_Align             // 输出rstd
├── mxscale_Q: DoubleBuffer_2 * A * CeilAlign(CeilDiv(R,32),32) * FP8Size         // mxscale输出
├── y_Q: DoubleBuffer_2 * R_Align * QuantSize * A  //输出y
├── x_tmp: R_Align * xSize * A   //xtmpB
├── binAdd_tmp: CeilAlign(CeilDiv(R_Power_Align,64),8) * A * FP32Size // binAddtmpB
├── Max_tmp: A * CeilDiv(R, 32) * B16Size // maxtmpB
└── Half_tmp: A * CeilDiv(R, 32) * B16Size // halftmpB 

备注：
Gamma和Beta全载部分使用一个InQue，x_tmp和y_tmp共用一个tmpBuffer
公式根据R_Align计算出A的大小，其中A_Align和A的差值通过在UB一次性预留(预留Rstd在UB上的32B对齐空间)
约束: 总空间 <= UB_SIZE
```

```