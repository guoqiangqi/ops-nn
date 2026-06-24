# aclnnAdaLayerNormV3

> 自定义算子 ada_layer_norm_v3（OP_TYPE=AdaLayerNormV3）的 aclnn 两段式接口定义。
> dtype 矩阵 / 规格 / 公式 / 错误码参照 `/workspace/ops-nn/norm/ada_layer_norm/docs/aclnnAdaLayerNorm.md`；芯片支持矩阵按 ascend950（arch35）重声明。

## 产品支持情况

| 产品 | 是否支持 |
|------|---------|
| Ascend 950PR / Ascend 950 (arch35 / DAV_3510) | **√（本自定义算子目标平台）** |
| Atlas A2 训练/推理系列 | ×（本版本聚焦 950，不重复适配） |
| Atlas A3 训练/推理系列 | ×（同上） |

> 说明：原 `aclnnAdaLayerNorm` 产品表标注 950 为 ×、A2/A3 为 √。本自定义算子 ada_layer_norm_v3 **自行适配 950（arch35）**，故产品支持表按 950 重新声明。

## 功能说明

- **算子功能**：AdaLayerNormV3 将 LayerNorm 与下游 Add、Mul 融合，通过自适应参数 scale、shift 调整归一化过程（AdaLN）。
- **计算公式**：

  $$ out = LayerNorm(x) \* (1 + scale) + shift $$

  $$ LayerNorm(x) = \frac{x - E(x)}{\sqrt{Var(x) + epsilon}} \* weightOptional + biasOptional $$

  其中 E(x)、Var(x) 为 x 沿最后一维 H 的均值、方差（总体方差）。

## 函数原型

每个算子分为两段式接口，必须先调用 `aclnnAdaLayerNormV3GetWorkspaceSize` 获取计算所需 workspace 大小及执行器，再调用 `aclnnAdaLayerNormV3` 执行计算。

```Cpp
aclnnStatus aclnnAdaLayerNormV3GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* scale,
    const aclTensor* shift,
    const aclTensor* weightOptional,
    const aclTensor* biasOptional,
    double           epsilon,
    aclTensor*       out,
    uint64_t*        workspaceSize,
    aclOpExecutor**  executor);
```

```Cpp
aclnnStatus aclnnAdaLayerNormV3(
    void*          workspace,
    uint64_t       workspaceSize,
    aclOpExecutor* executor,
    aclrtStream    stream);
```

## 参数说明

### aclnnAdaLayerNormV3GetWorkspaceSize

| 参数 | 方向 | 类型 | shape | dtype | 数据格式 | 非连续 | 说明 |
|------|------|------|-------|-------|----------|--------|------|
| x | 输入 | aclTensor* | [B,S,H]，rank 2~8（B 0~6 维）；**H 任意大（无上限）** | FLOAT32/FLOAT16/BFLOAT16 | ND | √ | 计算输入；不支持空 Tensor，沿最后一维 H 归一化 |
| scale | 输入 | aclTensor* | [B,H] 或 [B,1,H]，rank 1~8 | = x dtype | ND | √ | 自适应缩放；B 维与 x 一致、H 与 x 一致，在 S 维广播；不支持空 Tensor |
| shift | 输入 | aclTensor* | [B,H] 或 [B,1,H]，rank 1~8 | = x dtype | ND | √ | 自适应偏移；约束同 scale；不支持空 Tensor |
| weightOptional | 输入 | aclTensor* | [H]，rank 1 | = x dtype | ND | √ | **可选**，归一化缩放参数；空指针视为全 1；不支持空 Tensor |
| biasOptional | 输入 | aclTensor* | [H]，rank 1 | = x dtype | ND | √ | **可选**，归一化偏移参数；空指针视为全 0；不支持空 Tensor |
| epsilon | 输入 | double | — | — | — | — | 加到分母确保数值稳定 |
| out | 输出 | aclTensor* | 与 x 一致 [B,S,H]，rank 2~8 | = x dtype | ND | √ | 计算输出；shape/dtype 与 x 一致；不支持空 Tensor |
| workspaceSize | 输出 | uint64_t* | — | — | — | — | 返回 Device 侧 workspace 大小 |
| executor | 输出 | aclOpExecutor** | — | — | — | — | 返回 op 执行器 |

### aclnnAdaLayerNormV3

| 参数 | 方向 | 类型 | 说明 |
|------|------|------|------|
| workspace | 输入 | void* | Device 侧 workspace 内存地址 |
| workspaceSize | 输入 | uint64_t | 由第一段接口获取的 workspace 大小 |
| executor | 输入 | aclOpExecutor* | op 执行器 |
| stream | 输入 | aclrtStream | 指定执行任务的 Stream |

## 返回值

aclnnStatus：返回状态码。第一段接口完成入参校验，出现以下场景报错：

| 返回码 | 错误码 | 描述 |
|--------|--------|------|
| ACLNN_SUCCESS | 0 | 成功 |
| ACLNN_ERR_PARAM_NULLPTR | **161001** | 传入的 x、scale、shift、out 是空指针 |
| ACLNN_ERR_PARAM_INVALID | **161002** | x/scale/shift/out 的 dtype 或 format 不在支持范围；weightOptional/biasOptional 不为空时 dtype/format 不支持；scale/shift/weight/bias/out 与 x 的 dtype 不一致；x/scale/shift/weight/bias/out 的 shape 与参数说明不一致 |

## 约束说明

- **shape 约束**：x rank 2~8（B 0~6 维 + S + H）；scale/shift rank 1~8（[B,H] 或 [B,1,H]）；weight/bias rank 1（[H]）；out 与 x 一致。**不支持空 Tensor（所有 in/out）**。**H 维任意大（无上限）**——归约相位沿 R 流式二分、仿射相位沿 H 分段两遍流式（hSlice），单核常驻 O(hSlice) 而非 O(H)；大 H（4096~40000）三 dtype 实测上板通过。
- **dtype 约束**：x ∈ {FLOAT32, FLOAT16, BFLOAT16}；scale/shift/weight/bias/out 必须与 x 同 dtype。内部 FP16/BF16 升 FP32 累加与仿射。
- **一致性约束**：B 维（前缀 0~6 维）在 x/scale/shift 间数量+大小一致；H 在 x/scale/shift/weight/bias/out 间一致。
- **inplace / 别名约束**：**禁止 inplace / 别名**（复合含 reduce 轴，恒禁 out 复用 in GM）。
- **确定性计算**：默认确定性实现（相同输入产生相同输出，归约累加顺序固定）。
- **平台约束**：Ascend 950 / arch35（DAV_3510），CANN ≥ 9.1.0。

## 调用示例

<TODO: ops-math 框架自动生成 aclnn C API 后回填；本 skill 不提供 PyTorch binding。函数名 aclnnAdaLayerNormV3，入参顺序见函数原型。>
