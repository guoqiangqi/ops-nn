# InstanceNormGrad 需求文档

> 转测交付件 01 —— 只做 A5(arch35 / Ascend950)。A2 仅作权威基线。
> A2 权威来源:canndev 开源仓 `/workspace/zl_tmp/canndev`
> - proto:`ops/built-in/op_proto/inc/nn_norm_ops.h:1712`(REG_OP InstanceNormGrad)
> - infershape:`ops/built-in/op_proto/nn_norm_ops.cc:2533`(InstanceNormGradInferShape)
> - TBE(TIK/DSL)实现:`ops/built-in/tbe/impl/instance_norm_grad.py`(TBE-DSL auto-schedule)
> - 算子信息配置(实际编译支持):`ops/built-in/tbe/op_info_cfg/ai_core/{ascend910b,ascend910_93,...}/aic-*-ops-info.ini`
>
> A5 结构参照:ops-nn `norm/group_norm_grad`(数学同宗:instance norm == group norm with num_groups=C)。

---

## 1. 功能概述

Instance Normalization 的**反向算子**。前向按 (N, C) 逐 instance、在空间维 (D,H,W) 做归一化;本算子给定上游梯度 `dy` 与前向的 `x / variance / mean / gamma`,求三个梯度:

- 输入:`(dy, x, variance, mean, gamma)`
- 输出:`(pd_x, pd_gamma, pd_beta)`

核心模式:**逐 (N, C) instance 在空间维 (D,H,W) 上归约**求 `pd_x`;`pd_gamma / pd_beta` 在归约空间维之外**再对 N 归约**,只保留 C 维。dtype 为 fp16/fp32,format 为 NDHWC 5D。`variance` 是**原始方差**(非 rstd),kernel 内部以固定 `eps=1e-6` 算 `rstd`;算子无任何属性。

## 2. 计算公式

设归约空间维 `R = {D, H, W}`(NDHWC 的第 1/2/3 轴),每 instance 空间元素数 `m = D*H*W`;`eps = 1e-6`(内部硬编码,不暴露);`rstd = (variance + eps)^(-1/2)`,`x_hat = (x - mean) * rstd`(mean/variance 在空间维广播)。

```
pd_xl    = dy * gamma                                              # gamma 沿 N,D,H,W 广播
pd_var   = sum_R( -0.5 * pd_xl * (x - mean) * (variance + eps)^(-1.5) )
pd_mean  = sum_R( -1.0 * pd_xl * rstd )
pd_x     = pd_xl * rstd + pd_var * (2.0/m) * (x - mean) + pd_mean * (1.0/m)
pd_gamma = sum_{N,R}( dy * (x - mean) * rstd )                     # 归约 N + 空间,保留 C
pd_beta  = sum_{N,R}( dy )                                         # 归约 N + 空间,保留 C
```

等价归一化形式(可做交叉校验):`pd_x = gamma*rstd * ( dy − mean_R(dy) − x_hat * mean_R(dy * x_hat) )`,均值在 m 个空间元素上取;`pd_gamma = sum_{N,R}(dy * x_hat)`,`pd_beta = sum_{N,R}(dy)`。

**数值:** fp16 输入先整体 cast 至 fp32,所有归约/计算在 fp32,输出再 cast 回 fp16(A2 `_check_params` check_list=`("float16","float32")`;`_get_pd_x/_get_pd_gamma/_get_pd_beta` 末尾对 fp16 做 cast)。`rstd = 1/sqrt` 可 Newton-Raphson 迭代精化。

**infershape 结论**(`nn_norm_ops.cc:2533` 仅做 SetShape/SetDataType,无校验分支,恒 `GRAPH_SUCCESS`):
- `pd_x` = `x` 的 shape 与 dtype;
- `pd_gamma` = `pd_beta` = `gamma` 的 shape 与 dtype;
- 无失败条件、无 UNKNOWN_RANK 处理。

## 3. 910B/910C 支持范围（canndev 权威）

> 910B = ascend910b,910C = ascend910_93(A2 家族两 config)。本节是客观基线,A5 对齐它。

### 3.1 原型（输入/输出/属性）

| 名称 | 角色 | dtype | format | shape 语义 |
|---|---|---|---|---|
| `dy` | Input | fp16, fp32 | NDHWC(5D) | 上游梯度,与 `x` 同 shape `[N,D,H,W,C]` |
| `x` | Input | fp16, fp32 | NDHWC(5D) | 前向输入 `[N,D,H,W,C]` |
| `variance` | Input | fp16, fp32 | NDHWC(DHW=1) | 逐 instance 原始方差 `[N,1,1,1,C]`(N,C 同 x,空间=1) |
| `mean` | Input | fp16, fp32 | NDHWC(DHW=1) | 逐 instance 均值,shape 同 `variance` |
| `gamma` | Input | fp16, fp32 | NDHWC | 逐通道 scale;1-D `[C]`,impl 内 reshape 为 `[1,1,1,1,C]` |
| `pd_x` | Output | fp16, fp32 | NDHWC | 对 x 的梯度,shape/dtype 同 `x` |
| `pd_gamma` | Output | fp16, fp32 | NDHWC | 对 gamma 的梯度,shape/dtype 同 `gamma` |
| `pd_beta` | Output | fp16, fp32 | NDHWC | 对 beta 的梯度,shape/dtype 同 `gamma` |
| 属性 | Attr | — | — | **无任何属性**(epsilon 硬编码 1e-6,不暴露,见 §6.2) |

依据:REG_OP `nn_norm_ops.h:1712`;实际编译配置 `aic-ascend910b-ops-info.ini` / `aic-ascend910_93-ops-info.ini` 的 `[InstanceNormGrad]` 段(dtype=`float16,float32`,format=`NDHWC`,5 input/3 output 全 required,无 attr)。

### 3.2 shape / dtype 约束

- **dtype:** 仅 fp16、fp32(`_check_params` check_list=`("float16","float32")`,`instance_norm_grad.py:34`);**无 bf16**(区别于 group_norm_grad 在 arch35 加了 bf16)。**八个张量(dy/x/variance/mean/gamma/pd_x/pd_gamma/pd_beta)的 dtype 必须全部相同**:A2 从 x 取出唯一 `dtype` 变量建全部 placeholder(含 `data_gamma`,`instance_norm_grad.py:69`)、输出再 `cast_to(dtype)`,结构上不存在混合 dtype;ini 五输入三输出的 `float16,float32` 是逐位对应的两组组合(全 fp16 或全 fp32),非自由组合。
- **format / rank:** 功能上**仅 NDHWC 5D**。REG_OP doc 注释列了 NCHW/NHWC/NDHWC/NCDHW,但 ini 只配 NDHWC,且 TBE impl 仅对 `format_x == "NDHWC"` 设 reduce/param 轴(其余 format 轴为空 → 非功能),见 §6.1。
- **shape 关系:** `shape(dy)==shape(x)`;`shape(variance)==shape(mean)`,其 N/C 与 x 一致、DHW=1;`gamma` 为逐通道 1-D `[C]`,内部 reshape 为 `[1,1,1,1,C]`(`instance_norm_grad.py:364`)。
- **epsilon:** 固定 `1e-6`,不作为输入/属性暴露。
- **输出:** 3 个输出恒产出,无 `*_is_require` 开关、无确定性模式属性。

### 3.3 通路(canndev 源码 + torch_npu 二进制逐条核实)

| 通路 | 910B/910C | 依据 |
|---|---|---|
| GE 图 | ✅ | REG_OP `nn_norm_ops.h:1712` + `COMMON_INFER_FUNC_REG(InstanceNormGrad, ...)` `nn_norm_ops.cc:2558`;`[InstanceNormGrad]` 段同时存在于 `aic-ascend910b-ops-info.ini` 与 `aic-ascend910_93-ops-info.ini`(两 config 实际编译支持)。 |
| tf | ✅ | `framework/tf_plugin/instance_norm_grad_plugin.cc`:`REGISTER_CUSTOM_OP("InstanceNormGrad").FrameworkType(TENSORFLOW).OriginOpType("InstanceNormGrad").ImplyType(TVM)`;并配 scope 融合 pass `framework/tf_scope_fusion_passes/scope_instancenorm_grad_pass.{cc,h}`。 |
| onnx | ❌ | `framework/onnx_plugin/` 仅有 `instancenormalization_plugin.cc`(前向 ONNX InstanceNormalization),**无** InstanceNormGrad 的 onnx 解析器。 |
| caffe | ❌ | `framework/caffe_plugin/` 无 instance norm grad 插件(`find ... -ipath '*caffe*instance*'` 命中 0)。 |
| torch 单算子 | ❌ | torch_npu 二进制 0 引用:`strings /opt/buildtools/python-3.12.9/lib/python3.12/site-packages/torch_npu/lib/libtorch_npu.so \| grep -i aclnnInstanceNormGrad` = 0(且整个 so 无任何 `InstanceNorm` 字符串)。torch 的 InstanceNorm 在框架内经 batch_norm 分解,反向落到 BatchNormGrad,不调本算子。 |
| torch 图 | ❌ | 无 aclnn 后端(见下)且 torch_npu 二进制 0 引用 → 图/torchair 亦无法路由到本 GE 算子。 |
| aclnn | ❌ | canndev 无 `op_api/` 侧 `aclnnInstanceNormGrad`(`grep -rin aclnnInstanceNormGrad ...canndev` = 0;`find -ipath '*op_api*' -iname '*instance_norm_grad*'` 命中 0)。本算子是 TBE-DSL、仅 GE 通路。 |

### 3.4 产品

- **A2 家族基线(本次对齐对象):** `ascend910b`(910B)、`ascend910_93`(910C)——`[InstanceNormGrad]` 段均在其 ini 中。
- 另 canndev ini 还含 `ascend910`、`ascend310p`、`ascend310b`、`ascend610`、`ascend610lite`、`as31xm1`、`ascend031`、`bs9sx1a`、`bs9sx2a`、`mc61am21a`(非本次移植范围,仅记录)。
- **无 `ascend950`**(即无 arch35 config)→ 正是本次要新增的目标。

## 4. 本次需求目标架构

纯 A5:**Ascend950 / DAV_3510 / `__NPU_ARCH__==3510` / arch35**,regbase 范式(不照抄 A2 arch22/TBE-DSL)。

A5 与 A2 的 dtype/输入输出/属性完全一致(均 fp16/fp32、无 attr、不加 bf16),format 在 NDHWC 之外并列增配 ND(§5),故**只需追加 `AddConfig("ascend950", ...)`**(现代法,`opFile.value` 指向 arch35 入口),**不碰 A2 的 910b/910_93 config 与共享单内核**(红线 R2:A5 独立 regbase config,A5 过 ≠ A2 过)。arch35 内核/tiling/双代路由属实现细节,见 02 设计。

## 5. 新增范围

支持面**覆盖 910B/910C(§3)全集,无缩减**;另有三处放宽,逐条列明如下。

| 支持面 | 910B/910C(§3) | A5(arch35) | 相对 A2 |
|---|---|---|---|
| dtype | fp16 / fp32 | fp16 / fp32 | 一致(**不加 bf16**) |
| 属性 | 无 | 无 | 一致 |
| 输入输出 | 5 入 3 出全 required | 同 | 一致 |
| format | NDHWC | **NDHWC + ND** | 🆕 放宽 |
| 张量 rank | 仅 5D | **rank ≥ 2**(N=首维、C=末维、M=中间维乘积) | 🆕 放宽 |
| 空张量 | 不支持(`para_check.check_shape` 拒零维) | **支持**,任一维为 0 走 tilingKey 500 | 🆕 放宽 |
| 通路 | GE + tf | GE + tf | 一致(不新增 aclnn/onnx/caffe/torch) |

**新增部分**:

- 🆕 **format 增配 ND**:A2 权威 ini 只配 NDHWC,A5 在保留 NDHWC 的前提下并列增配 ND
  (dtype × format 四组合,各编独立二进制)。NDHWC 是 A2 的本来面、必须保证;ND 覆盖上游以
  通用布局下发本算子的场景。二者数据排布一致,内核同一份实现。
- 🆕 **rank 放宽到 ≥ 2**:A2 的 TBE impl 把 reduce/param 轴按 NDHWC 写死,非 5D 即失效;
  A5 的轴推导是通用的——首维为 N、末维为 C、中间各维乘积为 M(rank == 2 时 M = 1,空积),
  故 rank 2/3/4/6 同样成立。
- 🆕 **空张量成为功能路径**:任一维为 0 时走 tilingKey 500,输出 `pd_x` 为空、
  `pd_gamma / pd_beta` 按 C 置零;C 轴为 0 时二者亦为空,不启用任何核。

> 实现细节(arch35 内核/tiling/regbase 路由等)见 02 设计,不在本节。

## 6. 附录

### 6.1【A2】REG_OP doc 列多 format,实机仅 NDHWC 功能

REG_OP 注释块声明 `Support format: [NCHW, NHWC, NDHWC, NCDHW]`,但:
- ini(`aic-ascend910b-ops-info.ini` 等)`[InstanceNormGrad]` 各 input/output 的 `format` 只配 `NDHWC`。
- TBE impl `_get_params`(`instance_norm_grad.py:76-91`)**只在 `format_x == "NDHWC"` 分支**设 `param_axis=[0,1,2,3]`、`reduce_axis=[1,2,3]`;其余 format 落到空轴 → `reduce_sum` 无归约,结果非功能。
- 入口(`:364`)仅当 `format_x in ("NDHWC",) and len(shape_gamma)==1` 时把 `gamma` reshape 成 `[1,1,1,1,C]`。

结论:**功能 format = NDHWC 5D only**;A5 对标时排除其余 format 的"声明支持"。

### 6.2【A2】epsilon 硬编码 1e-6,不暴露

`instance_norm_grad.py:111`:`default_instance_norm_grad_epsilon = 1e-6`,在 `_get_pd_var_front` 内以 `tbe.vadds(variance, 1e-6)` 使用。**无 epsilon 输入/属性**。A5 保持内部硬编码 1e-6,不新增 attr。

### 6.3【A2】fp16 内部转 fp32 计算,无 bf16

`_check_params` check_list=`("float16","float32")`(`:34`);fp16 输入整体 cast 至 fp32 归约、输出 cast 回 fp16。**A2 不支持 bf16**(与 group_norm_grad 在 arch35 扩了 bf16 不同)——A5 严格对齐 A2,**不加 bf16**。

### 6.4【A2】输入是原始 variance(非 rstd),输入顺序区别于 group_norm_grad

InstanceNormGrad 输入顺序为 `(dy, x, variance, mean, gamma)`,index 2 是**原始方差 variance**,kernel 须内部算 `rstd = (variance + 1e-6)^(-1/2)`。数学同宗的 group_norm_grad 输入顺序为 `(dy, mean, rstd, x, gamma)`、直接吃预算好的 `rstd`。A5 复用 group_norm_grad 骨架时,**必须接 A2 的输入顺序并补 eps+rsqrt 步骤**,勿盲抄。

### 6.5【A2】三输出恒产出,infershape 无校验

`InstanceNormGradInferShape`(`nn_norm_ops.cc:2534-2558`)仅 `SetShape/SetDataType` 后 `return GRAPH_SUCCESS`,无 shape/dtype 校验、无 `*_is_require` 开关,`pd_x/pd_gamma/pd_beta` 三输出恒产出。

### 6.6【A2】A2 impl = TBE-DSL auto-schedule,无手写 kernel(留证)

`instance_norm_grad.py` 是 TBE-DSL 自动调度(`tbe.vmul/vsub/vsqrt/reduce_sum/... → tbe.auto_schedule → tbe.build`),**无手写 C/AscendC kernel 可移植**。arch35 是从上述 DSL 公式 + group_norm_grad 的 kernel/tiling/def 结构做的**全新 AscendC regbase 重写**(属实现细节,归 02;此处仅作背景留证,说明"移植"实为"重写")。

### 6.7【A5】待确认项(已核实收敛)

- **torch 通路结论已定为 ❌**(非待确认):`libtorch_npu.so` 0 引用 `aclnnInstanceNormGrad`、且无任何 `InstanceNorm` 字符串;命令见 §3.3。
- **format 边界对齐 A2**:A5 仍限 NDHWC 5D,非 NDHWC 一律按 A2 处理(拒绝/非功能),不自行放宽。
- 支持面无开放不确定项;A5 剩余工作(regbase 内核/tiling、真机泛化/精度/性能验证)属实现与验证阶段,归 02 及后续 step。
