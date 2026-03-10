# 2.7.6 ACLNN API接口定义

每个算子分为[两段式接口](../../../docs/zh/context/两段式接口.md)，必须先调用“aclnnSwigluMxQuantGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnSwigluMxQuant”接口执行计算。

```Cpp
aclnnStatus aclnnSwigluMxQuantGetWorkspaceSize(
  const aclTensor *x,
  const aclTensor *groupIndexOptional,
  int64_t          activateDim,
  bool             activateLeft,
  int64_t          swigluMode,
  double           clampLimit,
  double           gluAlpha,
  double           gluBias,
  int64_t          groupMode,
  int64_t          axis,
  int64_t          dstType,
  char            *roundModeOptional,
  int64_t          scaleAlg,
  double           maxDtypeValue,
  const aclTensor *yOut,
  const aclTensor *mxscaleOut,
  uint64_t        *workspaceSize,
  aclOpExecutor  **executor)
```

```Cpp
aclnnStatus aclnnSwigluMxQuant(
  void          *workspace,
  uint64_t       workspaceSize,
  aclOpExecutor *executor,
  aclrtStream    stream)
```

# 2.7.7 图模式IR

```Cpp
REG_OP(SwigluMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(y, TensorType({DT_FP8_E4M3FN, DT_FP8_E5M2, DT_FP4X2_E2M1, DT_FP4X2_E1M2}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT, DT_FLOAT8_E8M0}))
    .ATTR(activate_dim, Int, -1)
    .ATTR(activate_left, Bool, false)
    .ATTR(swiglu_mode, Int, 0)
    .ATTR(clamp_limit, Float, 7.0)
    .ATTR(glu_alpha, Float, 1.702)
    .ATTR(glu_bias, Float, 1.0)
    .ATTR(group_mode, Int, 0)
    .ATTR(axis, Int, -1)
    .ATTR(dst_type, Int, DT_FP4X2_E2M1)
    .ATTR(round_mode, String, "rint")
    .ATTR(scale_alg, Int, 0)
    .ATTR(max_dtype_value, Float, 0)
    .OP_END_FACTORY_REG(SwigluMxQuant)
```

# 2.7.8 Torch NPU API与AtenIR定义(PTA接口设计)

```Python
  - func: npu_swiglu_mx_quant(Tensor x, *, Tensor? group_index=None, int activate_dim=-1, bool activate_left=False,  int swiglu_mode=0, float clamp_limit=7.0, float glu_alpha=1.702, float glu_bias=1.0, int group_mode=0, int axis=-1, int dst_type=1, int round_mode=0, int scale_alg=0, float max_dtype_value=0) -> (Tensor, Tensor)
```