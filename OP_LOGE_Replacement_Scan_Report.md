# OP_LOGE_WITH_INVALID_XXX 替换质量扫描报告

**扫描日期**: 2026-04-29
**设计文档版本**: v6.0
**扫描范围**: sorted_map.log 中 39 个算子的 tiling 文件
**仓分类**: ops-nn (33个) + ops-transformer (6个)

---

## 一、总体总结

### 1.1 覆盖率统计

| 仓 | 算子数 | 有tiling文件的算子 | 已替换的算子 | 完全未替换的算子 |
|---|---|---|---|---|
| ops-nn/activation | 6 | 6 | 6 | 0 |
| ops-nn/index | 1 | 1 | 1 | 0 |
| ops-nn/loss | 12 | 12 | 11 | 1 |
| ops-nn/matmul | 1 | 1 | 1 | 0 |
| ops-nn/norm | 12 | 11 | 11 | 0 |
| ops-transformer | 6 | 6 | 6 | 0 |
| **合计** | **38** | **37** | **36** | **1** |

> 注：`inplace_add_rms_norm` 无 tiling 实现文件，不纳入统计。

### 1.2 替换数量统计

| 指标 | 数量 |
|---|---|
| 新接口替换总调用数 | ~473 |
| 未替换的旧 OP_LOGE 调用数 | ~250 |
| 应替换但未替换的调用数 | **8** |
| 替换接口选错/参数错误 | **0** |
| reason 字符串拼写/语法错误 | **1** (缺空格) |
| reason 描述不够详细/存在瑕疵 | **2** (前导空格) |

### 1.3 质量评估

**整体质量等级: 优良**

- 接口选择准确性: **100%** — 所有已替换的调用均使用了正确匹配的接口
- reason 描述质量: **99.6%** — 绝大多数 reason 字符串详细、准确、符合"基础原因+条件/说明"格式
- 未替换场景合理性: **96.8%** — 绝大部分未替换的 OP_LOGE 属于不需整改的类别（API返回值检查、内部计算、系统参数、编排失败等）
- 参数名正确性: **100%** — 所有参数名均使用 _def 中的算子原型名

### 1.4 需整改问题汇总

| 编号 | 算子 | 文件:行号 | 问题描述 | 严重度 |
|---|---|---|---|---|
| [I-01](#i-01-swi_glu) | SwiGlu | swi_glu_tiling.cpp:192 | shapeAfter % 2 != 0 输入形状校验未替换 | 中 |
| [I-02](#i-02-swi_glu) | SwiGlu | swi_glu_tiling.cpp:409 | Non-64B对齐输入形状校验未替换 | 中 |
| [I-03](#i-03-sigmoid_v2) | SigmoidCrossEntropyWithLogitsV2 | sigmoid_cross_entropy_with_logits_v2_tiling.cpp | 全部验证使用 VECTOR_INNER_ERR_REPORT_TILIING，未替换任何新接口 | 高 |
| [I-04](#i-04-ln_v3) | LayerNormV3 | layer_norm_v3_tiling_base.cpp:94,98,116 | begin_norm_axis/begin_params_axis 属性值校验未替换 | 低 |
| [I-05](#i-05-rmsnq_v2) | RmsNormQuantV2 | rms_norm_quant_v2_tiling_regbase_base.cpp:461,466 | bf16路径的dtype校验未替换（fp16路径已替换，不一致） | 中 |
| [I-06](#i-06-rmsnq_v2) | RmsNormQuantV2 | rms_norm_quant_v2_tiling_regbase_base.cpp:63 | CheckDtypeVaild 通用dtype校验使用旧 OP_LOGE | 低 |
| [I-07](#i-07-stdm) | SparseTensorDenseMatMul | sparse_tensor_dense_mat_mul_tiling_arch35.cpp:531 | reason字符串缺少句间空格 | 低 |
| [I-08](#i-08-in) | InstanceNorm | instance_norm_tiling_base_arch35.cpp:357,366 | reason字符串存在前导空格 | 低 |

---

## 二、各算子详细分析

### 2.1 ops-nn / activation

<a id="log_softmax_grad"></a>

#### 2.1.1 LogSoftmaxGrad

**替换文件清单**:
- `activation/log_softmax_grad/op_host/arch35/log_softmax_grad_tiling_base.cpp`

| 行号 | 替换接口 | 校验内容 | 评估 |
|---|---|---|---|
| L42 | OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON | grad/x/y dtype一致性 | ✅ 正确，reason清晰 |
| L48 | OP_LOGE_FOR_INVALID_DTYPE | x dtype须为FLOAT/FLOAT16/BF16 | ✅ 正确 |

**未替换OP_LOGE**: 无

**结论**: 替换完整，无问题。

---

<a id="log_softmax_v2"></a>

#### 2.1.2 LogSoftmaxV2

**替换文件清单**:
- `activation/log_softmax_v2/op_host/arch35/log_softmax_v2_tiling_base.cpp`

| 行号 | 替换接口 | 校验内容 | 评估 |
|---|---|---|---|
| L37 | OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON | logits/logsoftmax dtype一致性 | ✅ 正确 |
| L43 | OP_LOGE_FOR_INVALID_DTYPE | logits dtype须为FLOAT/FLOAT16/BF16 | ✅ 正确 |

**未替换OP_LOGE**: 无

**结论**: 替换完整，无问题。

---

<a id="softmax_cross_entropy_with_logits"></a>

#### 2.1.3 SoftmaxCrossEntropyWithLogits

**替换文件清单**:
- `activation/softmax_cross_entropy_with_logits/op_host/arch35/softmax_cross_entropy_with_logits_tiling.cpp`

| 行号 | 替换接口 | 校验内容 | 评估 |
|---|---|---|---|
| L123 | OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON | labels/features dtype一致性 | ✅ 正确 |
| L129 | OP_LOGE_FOR_INVALID_DTYPE | features dtype | ✅ 正确 |

**未替换OP_LOGE (11条, 全部合理)**:

| 行号 | 日志内容 | 分类 |
|---|---|---|
| L336 | GetHardwareInfo Failed vectorCoreNum | 系统参数检查 |
| L340 | GetHardwareInfo Failed ubSize | 系统参数检查 |
| L349 | get tilingdata ptr failed | API返回值检查 |
| L356 | memset tilingdata failed | 内部计算结果 |
| L383 | broadcast only support dim size 2 | 内部计算结果(DimensionCollapse后) |
| L410 | CheckInputParams is failed | 编排失败 |
| L413 | CheckInputShapes is failed | 编排失败 |
| L420 | DoDimCollapse is failed | 编排失败 |
| L438 | Calculate TilingData failed | 编排失败 |
| L464 | Tiling4... init failed | 编排失败 |
| L469 | Tiling4... do tiling failed | 编排失败 |

**结论**: 替换合理，未替换的均属于不需整改范围。

---

<a id="softmax_grad"></a>

#### 2.1.4 SoftmaxGrad

**替换文件清单**:
- `activation/softmax_grad/op_host/arch35/softmax_grad_tiling_base.cpp`

| 行号 | 替换接口 | 校验内容 | 评估 |
|---|---|---|---|
| L65 | OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON | softmax/grad_softmax/grad_x dtype一致性 | ✅ 正确 |
| L72 | OP_LOGE_FOR_INVALID_DTYPE | softmax dtype | ✅ 正确 |
| L106 | OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON | 维度数一致性 | ✅ 正确 |
| L114 | OP_LOGE_FOR_INVALID_SHAPEDIM | 维度数上限 | ✅ 正确 |
| L121 | OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON | 空tensor检查 | ✅ reason详细 |
| L130 | OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON | 形状一致性 | ✅ 正确 |
| L136 | OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON | 非空/非负校验 | ✅ 正确 |
| L157 | OP_LOGE_FOR_INVALID_LISTSIZE | axes属性列表大小 | ✅ 正确 |
| L164 | OP_LOGE_FOR_INVALID_VALUE_WITH_REASON | axes属性值范围 | ✅ reason含动态范围 |

**未替换OP_LOGE (5条, 全部合理)**: context null (L178), coreNum (L250), ubSize (L256), tiling context null (L265, L276)

**结论**: 替换优秀，9条替换全部正确，reason质量高。

---

<a id="softmax_v2"></a>

#### 2.1.5 SoftmaxV2

**替换文件清单**:
- `activation/softmax_v2/op_host/arch35/softmax_v2_base_tiling.cpp`

| 行号 | 替换接口 | 校验内容 | 评估 |
|---|---|---|---|
| L91 | OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON | x/y dtype一致性 (half_to_float=false) | ✅ reason含条件说明 |
| L97 | OP_LOGE_FOR_INVALID_DTYPE | x dtype | ✅ 正确 |
| L105 | OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON | x=FLOAT16且y=FLOAT (half_to_float=true) | ✅ reason含条件说明 |
| L141 | OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON | x/y维度数一致性 | ✅ 正确 |
| L149 | OP_LOGE_FOR_INVALID_SHAPEDIM | 维度数上限 | ✅ 正确 |
| L155 | OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON | 空tensor检查 | ✅ 正确 |
| L162 | OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON | 形状一致性 | ✅ 正确 |
| L168 | OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON | 非空/非负校验 | ✅ 正确 |
| L188 | OP_LOGE_FOR_INVALID_LISTSIZE | axes属性列表大小 | ✅ 正确 |
| L195 | OP_LOGE_FOR_INVALID_VALUE_WITH_REASON | axes属性值范围 | ✅ 正确 |

**未替换OP_LOGE (8条, 全部合理)**: context/platform null, coreNum, ubSize, compileInfo null, Binary add error

**结论**: 替换优秀。half_to_float条件dtype检查（L91, L105）的reason尤为出色。

---

<a id="swi_glu"></a>

#### 2.1.6 SwiGlu

**替换文件清单**:
- `activation/swi_glu/op_host/swi_glu_tiling.cpp`

| 行号 | 替换接口 | 校验内容 | 评估 |
|---|---|---|---|
| L179 | OP_LOGE_FOR_INVALID_VALUE_WITH_REASON | dim属性值范围 | ✅ 正确 |

**未替换OP_LOGE (6条)**:

| 行号 | 日志内容 | 分类 | 是否应替换 |
|---|---|---|---|
| L192 | SetTotalShape Unsupported inDim...shapeAfter % 2 != 0 | 输入形状校验 | ⚠️ **应替换** |
| L241 | CalcTiling Get bufferNum...failed | 内部计算 | ✅ 不需替换 |
| L254 | SaveOptBaseShape devide by 0 | 内部变量 | ✅ 不需替换 |
| L409 | input shape is not support Non-64B aligned | 输入形状校验 | ⚠️ **应替换** |
| L488 | Compile Info is invalid, coreNum/ubSize | 系统参数 | ✅ 不需替换 |
| L509 | Get op attrs failed | API返回值 | ✅ 不需替换 |

<a id="i-01-swi_glu"></a>
**问题 I-01**: L192 — `shapeAfter % 2 != 0` 校验输入形状沿split维度是否可被2整除，属于用户可感知的输入形状约束。建议替换为:
```
OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), "x", ..., 
    "the shape of input x along the split dimension must be divisible by 2")
```

<a id="i-02-swi_glu"></a>
**问题 I-02**: L409 — Non-64B对齐校验是平台相关的输入形状约束。建议替换为:
```
OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName_.c_str(), "x", ..., 
    "the shape of input x must be 64-byte aligned on the current platform")
```

---

### 2.2 ops-nn / index

<a id="unique_consecutive"></a>

#### 2.2.1 UniqueConsecutive

**替换文件清单**:
- `index/unique_consecutive/op_host/op_tiling/unique_consecutive_tiling_arch35.cpp`

| 行号 | 替换接口 | 校验内容 | 评估 |
|---|---|---|---|
| L109 | OP_LOGE_FOR_INVALID_VALUE | axis属性值 | ✅ 正确 |
| L116 | OP_LOGE_FOR_INVALID_VALUE | return_idx属性值 | ✅ 正确 |
| L119 | OP_LOGE_FOR_INVALID_VALUE | out_idx属性值 | ✅ 正确 |

**未替换OP_LOGE (14条, 全部合理)**: GetBaseInfo/GetShapeInfo/DoBlockTiling等编排失败, platform info null, ubSize/coreNum系统参数, context null

**结论**: 替换正确，无问题。

---

### 2.3 ops-nn / loss

<a id="kl_div_loss_grad"></a>

#### 2.3.1 KlDivLossGrad

**替换文件清单**:
- `loss/kl_div_loss_grad/op_host/arch35/kl_div_loss_grad_tiling.cpp`

**替换调用 (12条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 4: grad/input/target/y 的 dtype 单项校验
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 4: grad/input, grad/target, grad/y, y/grad dtype一致性
- OP_LOGE_FOR_INVALID_VALUE × 1: reduction属性值
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 2: input非空tensor (when reduction=mean), input N轴不为0 (when reduction=batchmean)
- OP_LOGE_FOR_INVALID_DTYPE × 1: grad dtype在DoOpTiling中的回退检查

**未替换 (16条, 全部合理)**: attrs null, 内部计算变量, context null, dtype获取失败(编排), reducationCof, DoTiling编排, coreNum/ubSize系统参数

**结论**: 替换完整，所有reason描述详细准确。

---

<a id="l1_loss_grad"></a>

#### 2.3.2 L1LossGrad

**替换文件清单**:
- `loss/l1_loss_grad/op_host/arch35/l1_loss_grad_tiling.cpp`

**替换调用 (6条)**:
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 3: grads/predict, grads/label, y/grads dtype一致性
- OP_LOGE_FOR_INVALID_DTYPE × 1: predict dtype
- OP_LOGE_FOR_INVALID_VALUE × 1: reduction属性值
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 1: label非空 (when reduction=mean)

**未替换 (3条, 全部合理)**: CheckGradsIsScalar/CaluateReduceElts/DoTiling 编排失败

**结论**: 替换完整，无问题。

---

<a id="l2_loss"></a>

#### 2.3.3 L2Loss

**替换文件清单**:
- `loss/l2_loss/op_host/arch35/l2_loss_tiling.cpp`

**替换调用**: 0条（dtype验证由 reduce tiling 框架内部处理）

**未替换 (4条, 全部合理)**: ReduceOp get x input failed, ReduceOp Tiling failed, do tiling failed, context null

**结论**: 该算子无直接的输入参数校验 OP_LOGE，验证由 reduce 框架处理。无问题。

---

<a id="lp_loss"></a>

#### 2.3.4 LpLoss

**替换文件清单**:
- `loss/lp_loss/op_host/arch35/lp_loss_tiling_arch35.cpp`

**替换调用 (7条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 2: y dtype (主路径+回退)
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 1: predict/label dtype一致性
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 1: predict/label shape一致性
- OP_LOGE_FOR_INVALID_VALUE × 3: p属性值, reduction属性值 (主路径+回退)

**未替换 (16条, 全部合理)**: DoTiling编排失败, ReduceOp编排, coreNum/ubSize/cacheLineSize/ubBlockSize/vRegSize系统参数

**结论**: 替换正确，无问题。

---

<a id="mse_loss"></a>

#### 2.3.5 MseLoss

**替换文件清单**:
- `loss/mse_loss/op_host/arch35/mse_loss_tiling_arch35.cpp`
- `loss/mse_loss/op_host/arch35/mse_loss_tiling.cpp`

**替换调用 (6条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 2: y dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 1: predict/label dtype一致性
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 1: predict/label shape一致性
- OP_LOGE_FOR_INVALID_VALUE × 2: reduction属性值 (主路径+回退)

**未替换 (11条, 全部合理)**: DoTiling编排, ReduceOp编排, context null, coreNum/ubSize

**结论**: 替换正确，无问题。

---

<a id="mse_loss_grad"></a>

#### 2.3.6 MseLossGrad

**替换文件清单**:
- `loss/mse_loss_grad/op_host/arch35/mse_loss_grad_tiling_arch35.cpp`

**替换调用 (7条)**:
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 3: predict/label, predict/dout, predict/y dtype一致性
- OP_LOGE_FOR_INVALID_DTYPE × 2: predict dtype回退
- OP_LOGE_FOR_INVALID_VALUE × 1: reduction属性值
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 1: predict非空 (when reduction=mean)

**未替换 (14条, 全部合理)**: DoTiling编排, CheckDoutIsScalar/CalcReduceMeanCof, DoScalarDagOpTiling/DoTensorDagOpTiling编排, context null, coreNum/ubSize

**结论**: 替换正确，无问题。

---

<a id="nll_loss"></a>

#### 2.3.7 NLLLoss

**替换文件清单**:
- `loss/nll_loss/op_host/arch35/nll_loss_tiling_arch35.cpp`

**替换调用 (11条)**:
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 4: target/x形状关系 (1D/2D/4D多种场景), reason描述了具体的轴对应关系
- OP_LOGE_FOR_INVALID_SHAPEDIM × 3: target/x维度数
- OP_LOGE_FOR_INVALID_SHAPESIZE × 1: x shape size
- OP_LOGE_FOR_INVALID_DTYPE × 2: x/target dtype
- OP_LOGE_FOR_INVALID_VALUE × 1: reduction属性值

**未替换 (2条, 全部合理)**: coreNum/threadNum系统参数

**结论**: 替换最全面的算子之一，reason字符串详细描述了batch/N/H/W轴对应关系，质量极高。

---

<a id="nll_loss_grad"></a>

#### 2.3.8 NLLLossGrad

**替换文件清单**:
- `loss/nll_loss_grad/op_host/arch35/nll_loss_grad_tiling_arch35.cpp`

**替换调用 (6条)**:
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 2: x H轴/W轴须为正数 (reason标注了轴索引)
- OP_LOGE_FOR_INVALID_SHAPEDIM × 1: x维度数
- OP_LOGE_FOR_INVALID_VALUE × 1: reduction属性值
- OP_LOGE_FOR_INVALID_DTYPE × 2: x/target dtype

**未替换 (3条, 全部合理)**: platform info null, coreNum, ubSize

**结论**: 替换正确，无问题。

---

<a id="sigmoid_v2"></a>

#### 2.3.9 SigmoidCrossEntropyWithLogitsV2

**替换文件清单**:
- `loss/sigmoid_cross_entropy_with_logits_v2/op_host/arch35/sigmoid_cross_entropy_with_logits_v2_tiling.cpp`

<a id="i-03-sigmoid_v2"></a>

**问题 I-03 (高)**: 该算子的全部输入/参数校验均使用 `VECTOR_INNER_ERR_REPORT_TILIING` 而非新接口，共约10处校验点未替换：
- predict dtype (FLOAT16/FLOAT32/BF16) — 应使用 OP_LOGE_FOR_INVALID_DTYPE
- target dtype — 应使用 OP_LOGE_FOR_INVALID_DTYPE
- output dtype — 应使用 OP_LOGE_FOR_INVALID_DTYPE
- output/predict dtype一致性 — 应使用 OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON
- predict/target shape一致性 — 应使用 OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON
- reduction属性值 — 应使用 OP_LOGE_FOR_INVALID_VALUE
- dtype回退检查 — 应使用 OP_LOGE_FOR_INVALID_DTYPE

**未替换 (1条合理)**: context null

**结论**: 需要全面整改。

---

<a id="smooth_l1_loss_grad_v2"></a>

#### 2.3.10 SmoothL1LossGradV2

**替换文件清单**:
- `loss/smooth_l1_loss_grad_v2/op_host/arch35/smooth_l1_loss_grad_v2_tiling.cpp`
- `loss/smooth_l1_loss_grad_v2/op_host/arch35/smooth_l1_loss_grad_v2_tiling_base.cpp`

**替换调用 (9条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 3: predict dtype (主路径+两条回退)
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 3: predict/label, predict/dout, predict/gradient dtype一致性
- OP_LOGE_FOR_INVALID_VALUE × 2: reduction属性值, sigma属性值
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 1: predict非空 (when reduction=mean)

**未替换 (11条, 全部合理)**: DoTiling编排, CheckDoutIsScalar/CalcReduceMeanCof/CalcSigma, DoScalarDagOpTiling/DoTensorDagOpTiling, context null, coreNum/ubSize

**结论**: 替换正确，无问题。

---

<a id="smooth_l1_loss_v2"></a>

#### 2.3.11 SmoothL1LossV2

**替换文件清单**:
- `loss/smooth_l1_loss_v2/op_host/arch35/smooth_l1_loss_v2_tiling_arch35.cpp`

**替换调用 (7条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 2: y dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 1: predict/label dtype一致性
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 1: predict/label shape一致性
- OP_LOGE_FOR_INVALID_VALUE × 3: sigma属性值, reduction属性值 (主路径+回退)

**未替换 (10条, 全部合理)**: DoTiling编排, ReduceOp编排, CheckShape, context null

**结论**: 替换正确，无问题。

---

<a id="sparse_softmax"></a>

#### 2.3.12 SparseSoftmaxCrossEntropyWithLogits

**替换文件清单**:
- `loss/sparse_softmax_cross_entropy_with_logits/op_host/sparse_softmax_cross_entropy_with_logits_tiling_arch35.cpp`

**替换调用 (5条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 2: features/labels dtype
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 1: labels维度数须比features少1
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 1: labels形状须匹配features前缀
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 1: backprop reduce轴须为正数

**未替换 (11条, 全部合理)**: coreNum/ubSize系统参数, tilingData null, memset失败, CheckInputParams/CheckInputShapes编排, CalTilingData, perBlock除零保护, Tiling4...编排, context null

**结论**: 替换正确，无问题。

---

### 2.4 ops-nn / matmul

<a id="sparse_tensor_dense_mat_mul"></a>

#### 2.4.1 SparseTensorDenseMatMul

**替换文件清单**:
- `matmul/sparse_tensor_dense_mat_mul/op_host/op_tiling/sparse_tensor_dense_mat_mul_tiling_arch35.cpp`
- `matmul/sparse_tensor_dense_mat_mul/op_host/op_tiling/sparse_tensor_dense_mat_mul_tiling.cpp` (无OP_LOGE)

**替换调用 (23条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM × 4: x1_indices/x1_values/x1_shape/x2/y 维度数
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 4: x1_indices结构, x1_values范围, nnz范围, x2范围
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 10: x1_values/x1_indices关系, x1_shape/x2矩阵乘维度匹配, x1_shape/x2范围, x2/x1_indices范围, x1_indices nnz>m×n, y/x1_shape关系, y/x2关系
- OP_LOGE_FOR_INVALID_SHAPESIZE × 1: x1_shape元素数
- OP_LOGE_FOR_INVALID_DTYPE × 3: x1_indices/x1_values/x1_shape dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 2: x2/x1_values dtype一致性, y/x1_values dtype一致性

<a id="i-07-stdm"></a>
**问题 I-07 (低)**: L531 reason字符串在句间缺少空格 — `"shape." + "Currently"` 拼接后变为 `"shape.Currently"`，句号后无空格。

**未替换 (4条, 全部合理)**: maxThreadNum/aivCoreNum/ubSize平台参数, x1_shape null (ValueDepend)

**结论**: 替换覆盖面广，reason详细。仅1处格式瑕疵。

---

### 2.5 ops-nn / norm

<a id="instance_norm"></a>

#### 2.5.1 InstanceNorm

**替换文件清单**:
- `norm/instance_norm/op_host/instance_norm_tiling_base_arch35.cpp` (含主要替换)
- 其余6个tiling文件仅有内部计算相关OP_LOGE

**替换调用 (22条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON × 5: x维度数 (按NCHW/NCDHW/NHWC/NDHWC/ND不同格式)
- OP_LOGE_FOR_INVALID_FORMAT × 1: x格式
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 2: x N/C轴正数, x非负dim
- OP_LOGE_FOR_INVALID_DTYPE × 1: x dtype
- OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON × 3: gamma/mean dtype条件校验
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 4: beta/gamma, y/x, variance/mean dtype一致性
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 2: x/y维度一致性, output维度一致性
- OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON × 1: x/y格式一致性
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 5: x/y形状一致性, gamma/beta形状, mean/variance形状
- OP_LOGE_FOR_INVALID_SHAPEDIM × 1: gamma/beta须为1D

<a id="i-08-in"></a>
**问题 I-08 (低)**: L357, L366 reason字符串存在前导空格（`" The C axis..."`）。

**未替换 (21条, 全部合理)**: chip不支持, coreNum/ubSize/blockSize/vectorLength系统参数, compile info null, 编排失败(Not supported...), Binary add, tiling data size溢出

**结论**: 替换非常全面，22条替换覆盖了所有输入/输出参数校验。

---

<a id="layer_norm"></a>

#### 2.5.2 LayerNorm

**替换文件清单**: `norm/layer_norm/op_host/arch35/layer_norm_tiling_arch35.cpp`

**结论**: 该文件无OP_LOGE调用（委托给LayerNormV3），无问题。

---

<a id="layer_norm_grad"></a>

#### 2.5.3 LayerNormGrad

**替换文件清单**:
- `norm/layer_norm_grad/op_host/layer_norm_grad_tiling_base.cpp`

**替换调用 (13条)**:
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 2: inputN/inputM形状一致性, dy/gamma后缀形状匹配
- OP_LOGE_FOR_INVALID_DTYPE × 3: dy/variance/mean dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 4: x/dy, pd_x/dy, pd_gamma/pd_beta dtype一致性
- OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON × 2: gamma/pd_gamma dtype条件校验
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 1: dy/gamma维度关系
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 1: dy非空/非负

**未替换 (3条, 全部合理)**: coreNum/ubSize系统参数, InputDtypeCheck编排

**结论**: 替换正确，无问题。

---

<a id="layer_norm_grad_v3"></a>

#### 2.5.4 LayerNormGradV3

**替换文件清单**:
- `norm/layer_norm_grad_v3/op_host/layer_norm_grad_v3_tiling_base.cpp`

**替换调用 (15条)**:
- 与LayerNormGrad类似，额外增加了:
- OP_LOGE_FOR_INVALID_LISTSIZE × 1: output_mask列表大小

**未替换 (5条, 全部合理)**: coreNum/ubSize, InputDtypeCheck编排, ub计算, single_read UB限制

**结论**: 替换正确，无问题。

---

<a id="layer_norm_quant"></a>

#### 2.5.5 LayerNormQuant

**替换文件清单**:
- `norm/layer_norm_quant/op_host/layer_norm_quant_tiling.cpp`
- `norm/layer_norm_quant/op_host/layer_norm_quant_tiling_arch35.cpp`
- `norm/layer_norm_quant/op_host/layer_norm_quant_tiling_base.h`

**替换调用 (1条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM × 1: x维度数范围[1,8]

**未替换 (15条, 全部合理)**: RowBufferSize/sumData/totalMemNeed内部计算, SocInfo/coreNum/ubSize系统参数, tilingDataPtr null, tmpNumRow/numCol/row_work+row_step内部计算

**结论**: 该算子大部分OP_LOGE为内部计算检查，输入校验仅有1处且已替换。合理。

---

<a id="layer_norm_v3"></a>

#### 2.5.6 LayerNormV3

**替换文件清单**:
- `norm/layer_norm_v3/op_host/arch35/layer_norm_v3_tiling_base.cpp`

**替换调用 (11条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 1: gamma/x维度关系
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 5: beta/gamma, gamma/x, y/x, mean, rstd(variance) 形状校验
- OP_LOGE_FOR_INVALID_VALUES_WITH_REASON × 1: begin_norm_axis/begin_params_axis属性值
- OP_LOGE_FOR_INVALID_DTYPE × 2: x dtype (主路径+回退)
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 1: gamma/beta dtype一致性
- OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON × 1: gamma dtype条件校验

<a id="i-04-ln_v3"></a>
**问题 I-04 (低)**: L94, L98, L116 — `begin_norm_axis is invalid.` / `begin_params_axis is invalid.` 使用旧 OP_LOGE。这是属性值校验，应使用 `OP_LOGE_FOR_INVALID_VALUE_WITH_REASON`，并提供reason说明有效范围（如 `-N ≤ value < N`）。

**未替换 (12条, 其中3条应替换见上, 其余合理)**: colSize/rowSize内部变量, compile info null, AddReduceMeanCof编排, InputDtypeCheck/InputShapeAndAxisCheck/OutputShapeCheck编排, coreNum/ubSize

---

<a id="layer_norm_v4"></a>

#### 2.5.7 LayerNormV4

**替换文件清单**:
- `norm/layer_norm_v4/op_host/layer_norm_v4_tiling_base.cpp`

**替换调用 (3条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 1: x dtype
- OP_LOGE_FOR_INVALID_SHAPEDIM × 1: normalized_shape维度数
- OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON × 1: x维度数须≥normalized_shape批次数

**未替换 (8条, 全部合理)**: coreNum/ubSize, compile info null, colSize/rowSize内部变量, eps null, normalizedShapeLen, common_tiling UB限制

**结论**: 替换正确，无问题。

---

<a id="lp_norm_v2"></a>

#### 2.5.8 LpNormV2

**替换文件清单**:
- `norm/lp_norm_v2/op_host/arch35/lp_norm_v2_tiling_arch35.cpp`

**替换调用 (2条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 1: x dtype
- OP_LOGE_FOR_INVALID_VALUE_WITH_REASON × 1: axes属性值范围

**未替换 (12条, 全部合理)**: ReduceOp编排, coreNum/ubSize/cacheLineSize/ubBlockSize/vRegSize系统参数, context null, dtypes/axis/attr检查编排

**结论**: 替换正确，无问题。

---

<a id="renorm"></a>

#### 2.5.9 Renorm

**替换文件清单**:
- `norm/renorm/op_host/arch35/renorm_tiling_arch35.cpp`

**替换调用 (2条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 1: x dtype
- OP_LOGE_FOR_INVALID_VALUE_WITH_REASON × 1: dim属性值范围

**未替换 (15条, 全部合理)**: ReduceOp编排, dim/maxnorm_ null, context null, dtypes/axis/attr检查编排, coreNum/ubSize/cacheLineSize/ubBlockSize/vRegSize系统参数

**结论**: 替换正确，无问题。

---

<a id="rms_norm"></a>

#### 2.5.10 RmsNorm

**替换文件清单**:
- `norm/rms_norm/op_host/rms_norm_tiling.cpp`

**替换调用 (11条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON × 1: x维度数范围
- OP_LOGE_FOR_INVALID_SHAPEDIM × 1: gamma维度数范围
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 2: gamma/x, y/x 维度一致性
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 4: gamma非空, x非空, y非空, rstd非空
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 3: gamma/x后缀形状, y/x形状, rstd/x前缀形状

**未替换 (7条, 全部合理)**: col内部计算, InputShape编排, CalMixDtypeTiling编排, 910 chip限制, dy空检查

**结论**: 替换全面正确，reason描述清晰。

---

<a id="rms_norm_grad"></a>

#### 2.5.11 RmsNormGrad

**替换文件清单**:
- `norm/rms_norm_grad/op_host/rms_norm_grad_tiling.cpp`
- `norm/rms_norm_grad/op_host/rms_norm_grad_empty_tiling.cpp`
- `norm/rms_norm_grad/op_host/rms_norm_grad_regbase_tiling.cpp`

**替换调用 (29条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON × 1: x维度数
- OP_LOGE_FOR_INVALID_SHAPEDIM × 1: gamma维度数
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 5: gamma/x, dy/x, dx/dy, dgamma/gamma, gamma/dy 维度关系
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 8: dy/x/rstd/gamma非空非负, dy最后dim不为0, x特定范围dim
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 9: x/dy, dx/dy, rstd/x, gamma/dy, dgamma/dy 形状关系
- OP_LOGE_FOR_INVALID_FORMAT × 2: 格式校验
- OP_LOGE_FOR_INVALID_DTYPE × 4: dy/rstd/dgamma dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 2: x/dy, dx/dy dtype一致性
- OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON × 1: gamma dtype条件

**未替换 (23条, 全部合理)**: 各种编排失败包装, context null, maxRowsNumDG_内部变量, 910 chip限制, CheckShapeAllPositive/CheckShapesEqual内部helper

**结论**: 替换极为全面（29条），跨3个tiling文件一致性良好。

---

<a id="rms_norm_quant_v2"></a>

#### 2.5.12 RmsNormQuantV2

**替换文件清单**:
- `norm/rms_norm_quant_v2/op_host/rms_norm_quant_v2_tiling_regbase_base.cpp`

**替换调用 (14条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON × 1: 输入维度数上限
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 2: scales1/x形状关系
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 5: y1/y2, x/gamma, x/beta, scales1/scales2, zero_points1/zero_points2 dtype一致性
- OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON × 5: scales1/k_cache/k_rope_scale/k_rope_offset等 dtype条件
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 1: x INT4输出时最后维度须为偶数

<a id="i-05-rmsnq_v2"></a>
**问题 I-05 (中)**: L461, L466 — bf16路径的zeropoints dtype校验使用旧 OP_LOGE，而fp16路径（L441, L447）已使用 `OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON`。两处应替换:
```
OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "zero_points1",
    ToString(zeroPointsDtype).c_str(),
    "the dtype of input zero_points1 should be FLOAT or INT32 when the dtype of input x is BF16 and the dtype of input scales1 is FLOAT");
```

<a id="i-06-rmsnq_v2"></a>
**问题 I-06 (低)**: L63 — `CheckDtypeVaild` 函数内的通用dtype校验使用旧 OP_LOGE，建议替换为 `OP_LOGE_FOR_INVALID_DTYPE`。

**未替换 (22条, 其中3条见上, 其余合理)**: chip不支持, context/platform/compileInfo null, strcat_s, simplifiedKey, Scales2依赖检查, CheckShapeSame/CheckShapeBC helper, 各种编排包装

---

### 2.6 ops-transformer

<a id="attention_update"></a>

#### 2.6.1 AttentionUpdate

**替换文件清单**:
- `attention/attention_update/op_host/attention_update_tiling.cpp`
- `attention/attention_update/op_host/decode_update_tiling.cpp`

**替换调用 (14条)**:
- OP_LOGE_FOR_INVALID_DTYPE × 2: go/lse dtype
- OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON × 2: go[i]/lse[i] tensor dtype一致性
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 3: go H维度范围与可整除性, go[i] H一致性, batch轴一致性
- OP_LOGE_FOR_INVALID_SHAPEDIM × 2: go[i]/lse[i] 维度数
- OP_LOGE_FOR_INVALID_VALUE × 2: update_type/sp 属性值
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 1: go/output dtype一致性
- OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON × 1: lse_m output dtype
- OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON × 1: lse/go tensor数量与sp关系

**未替换 (8条, 全部合理)**: compile info null, coreNum/ubSize, context null, dtype size为0

**结论**: 替换全面，接口选择精准（特别是TENSORNUMS的使用）。

---

<a id="ring_attention_update"></a>

#### 2.6.2 RingAttentionUpdate

**替换文件清单**:
- `attention/ring_attention_update/op_host/ring_attention_update_tiling.cpp`
- `attention/ring_attention_update/op_host/ring_attention_update_tiling_arch35.cpp`

**替换调用 (58条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM × 12: prev_attn_out/prev_softmax_max/prev_softmax_sum/cur_attn_out/cur_softmax_max/cur_softmax_sum 维度数 (SBH/TND)
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 1: 多参数维度一致性
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 15: last dim == 8, headNum != 0, actual_seq_qlen batch, prev_softmax_max N轴, H/N可整除性, empty tensor
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 14: attn_out/softmax_max/softmax_sum 形状关系 (SBH/TND)
- OP_LOGE_FOR_INVALID_DTYPE × 12: 各输入dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 2: prev_attn_out/cur_attn_out dtype一致性
- OP_LOGE_FOR_INVALID_VALUE × 2: input_softmax_layout属性值

**未替换 (约30条, 全部合理)**: Division by zero, dtype size检查, compile info null, coreNum, platformInfo null, tiling编排, memset, CheckShape编排

**结论**: 替换最为全面的算子之一（58条），跨SBH/TND两种布局均有完整覆盖。

---

<a id="apply_rotary_pos_emb"></a>

#### 2.6.3 ApplyRotaryPosEmb

**替换文件清单**:
- `posembedding/apply_rotary_pos_emb/op_host/apply_rotary_pos_emb_tiling.cpp`
- `posembedding/apply_rotary_pos_emb/op_host/apply_rotary_pos_emb_tiling_base_arch35.cpp`

**替换调用 (43条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM × 6: query/key/cos/sin/query(output)/key(output) 维度数
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 3: key/query, cos/query, sin/query 维度一致性
- OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON × 2: query维度数 (BSND/TND条件)
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 7: query D轴限制/可整除性/负dim, cos N轴, query D轴值
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 11: cos/sin, query input/output, key input/output, batch一致性, S/D/B轴一致性, query last dim
- OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON × 1: 所有输入非空
- OP_LOGE_FOR_INVALID_DTYPE × 1: query dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 5: key/query, cos/query, sin/query, query output/input, key output/input dtype一致性
- OP_LOGE_FOR_INVALID_VALUE × 2: rotary_mode/layout 属性值

**未替换 (约28条, 全部合理)**: API null检查, coreNum/ubSize系统参数, dSplitCoef/blockNum内部变量, D too big for UB, 编排失败, check param/dtype/shape子函数

**结论**: 替换极其全面（43条），reason字符串详细描述了BSND/TND条件下的轴约束。

---

<a id="kv_rms_norm_rope_cache"></a>

#### 2.6.4 KvRmsNormRopeCache

**替换文件清单**:
- `posembedding/kv_rms_norm_rope_cache/op_host/kv_rms_norm_rope_cache_base_tiling.cpp`
- `posembedding/kv_rms_norm_rope_cache/op_host/kv_rms_norm_rope_cache_regbase_full_load_tiling.cpp`
- `posembedding/kv_rms_norm_rope_cache/op_host/kv_rms_norm_rope_cache_regbase_recompute_tiling.cpp`

**替换调用 (34条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIM × 2: input/optional input 维度数
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 8: kv batch/seq正数, kv N轴限制, optional/required input非空, cos D轴偶数, kv N轴==1
- OP_LOGE_FOR_INVALID_DTYPE × 4: kv/index dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 4: gamma/kv, sin/cos/kv dtype一致性
- OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON × 14: k_cache/k_rope_scale/k_rope_offset/ckv_cache/c_kv_scale/v_kv_offset dtype条件 (full_load + recompute两个实现)

**未替换 (约27条, 全部合理)**: Shape null, NZ对齐, PA blockSize对齐, B/N dimension警告(OP_LOGW), Index shape内部helper, compileInfo/context null, coreNum/ubSize, ds_tiling中的各种限制, scale/offset shape, k_cache/v_cache shape, 编排失败

**结论**: 替换全面，full_load和recompute两个实现的替换模式一致性好。

---

<a id="rotary_position_embedding"></a>

#### 2.6.5 RotaryPositionEmbedding

**替换文件清单**:
- `posembedding/rotary_position_embedding/op_host/rope_rotate_half_tiling.cpp`
- `posembedding/rotary_position_embedding/op_host/rope_regbase_tiling_base.cpp`
- `posembedding/rotary_position_embedding/op_host/rope_interleaved_tiling.cpp`
- `posembedding/rotary_position_embedding/op_host/rope_rotate_matrix_tiling.cpp`

**替换调用 (38条)**:
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 4: x/cos/sin 维度一致性 (rotate_half + rotate_matrix)
- OP_LOGE_FOR_INVALID_SHAPEDIM × 9: x/cos/sin/y/rotate 维度数
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 10: x D轴限制/偶数, input负dim, y D轴, rotate D轴
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 8: cos/sin, x/y, x/cos, x/cos/sin, x/cos/rotate
- OP_LOGE_FOR_INVALID_DTYPE × 3: x dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 3: input dtype一致性, y/x dtype一致性
- OP_LOGE_FOR_INVALID_VALUE × 1: mode属性值

**未替换 (约41条, 全部合理)**: compile info null, desc/shape null, positive shape检查, platform constraint, D too big for UB, stride限制, TilingSplit编排, layout不支持, dtype不支持, memset, check param编排

**结论**: 4个不同tiling模式（rotate_half/regbase/interleaved/matrix）均有完整覆盖。

---

<a id="rotary_position_embedding_grad"></a>

#### 2.6.6 RotaryPositionEmbeddingGrad

**替换文件清单**:
- `posembedding/rotary_position_embedding_grad/op_host/rotary_position_embedding_grad_tiling.cpp`
- `posembedding/rotary_position_embedding_grad/op_host/rope_interleaved_grad_tiling.cpp`
- `posembedding/rotary_position_embedding_grad/op_host/rope_half_grad_tiling.cpp`
- `posembedding/rotary_position_embedding_grad/op_host/rope_grad_regbase_tiling_base.cpp`

**替换调用 (35条)**:
- OP_LOGE_FOR_INVALID_VALUE × 2: mode属性值
- OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON × 3: dy/cos/sin 维度一致性
- OP_LOGE_FOR_INVALID_SHAPEDIM × 8: dy/x/dcos/dsin/cos/sin/dx 维度数
- OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON × 7: input/output负dim, dy D轴限制/偶数/可整除性
- OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON × 10: cos/sin, dy/dx, x/dx, cos/dcos, sin/dsin, dy/cos, x/dy, dy/cos关系
- OP_LOGE_FOR_INVALID_DTYPE × 2: dy dtype
- OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON × 3: input/output dtype一致性

**未替换 (约47条, 全部合理)**: compile info null, desc/shape null, positive shape检查, platform null, D too big for UB, TilingSplit编排, ReduceOp编排, memset, division by zero, layout不支持, coreData, check param编排

**结论**: 4个tiling模式均有完整覆盖，与前向算子替换模式一致。

---

## 三、最佳实践示例

以下列出替换质量优秀的典型案例供参考：

### 3.1 条件dtype校验

```cpp
// softmax_v2_base_tiling.cpp:91
OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "x and y", dtypeMsg.c_str(),
    "The dtypes of input x and output y should be the same when attribute half_to_float is false");
```
**优点**: reason包含条件（when half_to_float is false），具备完整定位能力。

### 3.2 轴对应关系描述

```cpp
// nll_loss_tiling_arch35.cpp:230
OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "target and x", shapeMsg.c_str(),
    "The 0th dim of input target should be equal to or greater than the batch of input x...");
```
**优点**: 明确指出哪个轴对应哪个语义。

### 3.3 多参数dtype一致性

```cpp
// log_softmax_grad_tiling_base.cpp:42
OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grad, x and y", dtypeMsg.c_str(),
    "The dtypes of input grad, input x and output y should be the same");
```
**优点**: 三个参数的dtype一致性检查，reason清晰列出所有参数角色。

### 3.4 属性值范围校验

```cpp
// softmax_grad_tiling_base.cpp:164
OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "axes", axesMsg.c_str(),
    "The value of attr axes should be in the range of [-N, N)");
```
**优点**: 使用动态范围描述，适用于不同维度的输入。

---

**报告结束**
