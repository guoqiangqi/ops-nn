# CANN 方案分析

## 算子概述

GlobalLpPool 是 CANN ops-nn 算子仓中的一个 Reduction 类算子，对输入张量的空间维度进行全局 Lp 池化计算。目标平台为 Ascend 950（arch35），采用 regbase 路线开发。

## 交付件覆盖总览

| 交付件 | 状态 | 路径 |
|:-------|:-----|:-----|
| GEIR 原型 | 已找到 | op_graph/global_lp_pool_proto.h |
| OpDef | 已找到 | op_host/global_lp_pool_def.cpp |
| 信息库 | 已找到 | op_host/config/ascend950/ |
| aclnn API | 未找到 | 暂无 aclnn 接口（当前仅 GEIR 调用） |
| InferShape | 已找到 | op_host/global_lp_pool_infershape.cpp |
| Tiling | 已找到 | op_host/arch35/global_lp_pool_tiling_arch35.cpp |
| Kernel | 已找到 | op_kernel/arch35/global_lp_pool.cpp + global_lp_pool_kernel.h |
| 融合 PASS | 未找到 | 暂无 |
| 框架注册 | 未找到 | 暂无 op-plugin 适配 |
| Torchair | 未找到 | 暂无 |
| op-plugin | 未找到 | 暂无 |

## GEIR 原型

### 注册信息

```cpp
REG_OP(GlobalLpPool)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(p, Float, 2.0)
    .OP_END_FACTORY_REG(GlobalLpPool)
```

### 类型支持矩阵

| 输入 x | 属性 p | 输出 y | Format |
|:-------|:-------|:-------|:-------|
| DT_FLOAT16 | Float(2.0) | DT_FLOAT16 | ND |
| DT_FLOAT | Float(2.0) | DT_FLOAT | ND |
| DT_BF16 | Float(2.0) | DT_BF16 | ND |

## OpDef 定义

OpDef 中 Input x 支持 bf16/fp16/fp32，Format 为 ND，启用 AutoContiguous。属性 p 为 OPTIONAL float，默认 2.0f。Output y 与输入同 dtype。

AICore 配置：
- DynamicCompileStaticFlag = true（静态 shape 统一 kernel）
- DynamicFormatFlag = false（固定 ND）
- DynamicRankSupportFlag = true
- DynamicShapeSupportFlag = true
- PrecisionReduceFlag = true

## InferShape 实现

InferShape 逻辑：
1. 获取输入 shape
2. 处理 unknown rank（输出也设为 unknown rank）
3. 校验 rank 必须为 4 或 5
4. keepdims=True：输出 rank 与输入相同，前 2 维（N, C）保持不变，空间维度（2 到 rank-1）全部设为 1

## Tiling 实现

### TilingKey 模板划分

两个模板参数（ASCENDC_TPL_BOOL）：
- `isEmptyTensor` (0=normal, 1=empty)
- `isTailR` (0=tail-A, 1=tail-R)

### TPL_SEL 组合

| TPL_SEL | isEmptyTensor | isTailR | 场景 |
|:--------|:--------------|:--------|:-----|
| 0 | 0 | 1 | normal, tail-R |
| 1 | 1 | 0 | empty tensor |

### Tiling 流程

1. GetPlatformInfo：获取 UB size、core num、block size
2. GetShapeAttrsInfo：获取 dtype、shape、p 属性
3. FusedAxis：合并 A 轴（N*C）和 R 轴（H*W 或 D0*D1*D2），检测空 tensor
4. 空 tensor 短路：EMPTY_A (usedCoreNum=0) / EMPTY_R (填充 0.0f)
5. CalcAUbFactor：基于 cacheLineSize(512B) 和 coreNum 计算 aUbFactor
6. CalcRFromBudget：基于 UB 预算反推 rUbFactor
7. TryExpandA：R 全载时尝试扩大 aUbFactor
8. CheckCacheBufConstraint：二分缓存树超过 16KB 时缩减 aUbFactor
9. CalcBufferSizes：计算各 buffer 大小（含 VF LoadAlign 过读保护 +128B/+256B）
10. CalcMultiCoreSplit：大小核均衡分核
11. SetAndPrintTilingData：填充 TilingData + OP_LOGD 打印

### 关键设计

- **cacheBuf 16KB 恒定**：二分缓存树专用 buffer
- **VF LoadAlign 过读保护**：fp32 LoadAlign 访问 256B (64 lanes)，b16 访问 128B，不足时需 padding
- **cacheLevelStride**：32B 对齐的 per-layer stride，满足 VF LoadAlign 要求
- **p 值快速路径**：p=1→Abs，p=2→Mul，其余→Abs→Ln→Muls→Exp

## Kernel 实现

### Kernel 类结构

`GlobalLpPoolKernel<D_T, isEmptyTensor, isTailR>` 模板类，包含：
- preInQue_ (TQue, DB=2)：输入数据双缓冲
- tmpBuf_ (TBuf, copies=2)：Phase A 主+尾配对
- cacheBuf_ (TBuf, single)：16KB 二分缓存树
- outQue_ (TQue, single)：输出缓冲

### 计算流程

1. CopyInChunk：DataCopyPad 搬入数据到 preInQue
2. PreElewiseVf：Cast 到 fp32 + Power(|x|^p)
3. MergeTmpBufVf：主块+尾块合并
4. ReduceSumOnTmp0：ReduceSum (Pattern::AR)
5. DoCachingVf：二分缓存树吸收
6. PostElewiseVf：逆幂 (^(1/p)) + Cast 回原 dtype
7. CopyOutFn：DataCopyPad 搬出

### Power 计算分派

- p=1.0：AbsLoopVf（仅 Abs）
- p=2.0：Mul（x*x，省略 Abs）
- 其余 p：GeneralPowerVf（Abs→Ln→Muls→Exp）

### PostElewise 分派

- invP=1.0 (p=1)：直接 Cast 回原 dtype
- invP=0.5 (p=2)：Sqrt + Cast
- 其余 invP：Ln→Muls→Exp + Cast

## op-plugin 适配

当前无 op-plugin 适配，算子仅通过 GEIR（图模式）调用。调用样例见 `examples/arch35/test_geir_global_lp_pool.cpp`。
