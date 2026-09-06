# INTrainingUpdateGrad 需求文档

> 转测交付件 01 —— 只做 A5(arch35 / Ascend950)。A2 只作**权威基线**,不改任何 A2 代码/仓文件。
> A2 权威来源:canndev 开源仓 `/workspace/zl_tmp/canndev`
> - proto + docstring:`ops/built-in/op_proto/inc/reduce_ops.h`(`REG_OP(INTrainingUpdateGrad)` ~1264 行)
> - infershape:`ops/built-in/op_proto/runtime/intraining_ops.cc`(`InferShape4INTrainingUpdateGrad`)
> - TBE(TBE-DSL,非手写 C):`ops/built-in/tbe/impl/in_training_update_grad.py` + `dynamic/in_training_update_grad.py`
> - 算子信息(实际编译支持):`ops/built-in/tbe/op_info_cfg/ai_core/{ascend910b,ascend910_93,...}/aic-*-ops-info.ini`
> - 已发布二进制:`ops/built-in/kernel/binary_config/{ascend910,ascend910b,ascend910_93,ascend310p}/INTrainingUpdateGrad/in_training_update_grad.json`
>
> ⚠ 区分同名近亲 **INTrainingUpdateGradGammaBeta**(不是本算子,流水下游,见 §6.4)。

---

## 1. 功能概述

InstanceNorm **训练反向传播的第一阶段**(per-sample、对空间维归约、保留 per-(N,C) 的部分和)。

- 输入 4 个(全 REQUIRED):`dy`(梯度,含完整空间维)、`x`(前向输入,含完整空间维)、`variance`(每实例方差,空间维=1)、`mean`(每实例均值,空间维=1)。
- 输出 2 个(全 REQUIRED):`res_gamma`、`res_beta`,空间维=1(keepdims),形状同 `variance`。
- 核心模式:**对空间维求和归约(reduce over spatial,keepdims)**;先用 `variance/mean` 把 `x` 归一化再与 `dy` 相乘并沿空间求和(得 `res_gamma`),`dy` 直接沿空间求和(得 `res_beta`)。**不对 N 归约**(对 N 的归约是下游独立算子 `INTrainingUpdateGradGammaBeta` 的职责,见 §6.4)。

## 2. 计算公式

设 `mean/variance` 沿空间维广播;eps 硬编码 `1e-6`(`Constant.EPSLON`,非属性):

```
x_norm    = (x - mean) * rsqrt(variance + 1e-6)      # mean/variance 沿空间广播
res_gamma = Σ_spatial( dy · x_norm )                 # keepdims(空间维 -> 1)
res_beta  = Σ_spatial( dy )                          # keepdims(空间维 -> 1)
```

精确语义(对齐 dynamic impl `in_training_update_grad_compute`,行 116-184):

- **dtype 处理**:`dy`/`x` 若为 fp16 先 `cast_to` fp32,**中间及累加全程 fp32**,输出 fp32。
- **rstd**:`data_adds = variance + 1e-6` → `vsqrt` → `1 / sqrt(...)`(即 `rsqrt(variance+1e-6)`);A5 建议用 Newton-Raphson(norm 家族默认)。
- **归约轴**(归约空间维、保留 (N,C1,C0)/(N,C)):

  | format | rank | reduce_axis | 保留维 |
  |---|---|---|---|
  | NC1HWC0 | 5D (N,C1,H,W,C0) | **[2,3]** (H,W) | N,C1,C0 |
  | NCHW(特例) | 4D (N,C,H,W) | **[2,3]** (H,W) | N,C |
  | NDC1HWC0 | 6D (N,D,C1,H,W,C0) | **[1,3,4]** (D,H,W) | N,C1,C0 |

- **infershape 结论**(`InferShape4INTrainingUpdateGrad` → `InferShape4InIdxAndOutVector(ctx, input#2=variance, {out0,out1})`):两输出**直接拷贝 input#2 `variance` 的 shape**(`variance`/`mean` 本就空间维=1),即 `res_gamma.shape = res_beta.shape = variance.shape = mean.shape`。纯 passthrough,无轴运算;`UNKNOWN_RANK` 直传。

## 3. 910B/910C 支持范围（canndev 权威）

> 910B = ascend910b,910C = ascend910_93(A2 家族两 config)。本节客观基线,A5 对齐它。

### 3.1 原型(输入/输出/属性)

| 名称 | 角色 | dtype | shape / format |
|---|---|---|---|
| dy | Input | **float16 / float32** | 含完整空间维;NDC1HWC0(6D)/NC1HWC0(5D)/NCHW(特例) |
| x | Input | **float16 / float32**(与 dy 同) | 同 dy |
| variance | Input | **float32 恒定** | 空间维=1;同 layout |
| mean | Input | **float32 恒定** | 空间维=1;同 layout |
| res_gamma | Output | **float32 恒定** | 空间维=1;同 variance |
| res_beta | Output | **float32 恒定** | 空间维=1;同 variance |

- **属性:无。** eps 为编译期常量 `1e-6`,不是 REG_OP attr(见 §6.2)。
- **无 bf16**(REG_OP 只有 `DT_FLOAT16, DT_FLOAT`)。
- **format 说明**:通用/**已发布二进制** = `NDC1HWC0`;`op_select_format` 代码另提供 `NC1HWC0`(5D 通用)与 `NCHW`(仅 `ori_format==NCHW && rank==4 && ori_shape[0]==1 && ori_shape[2]==1` 特例)。**但 ini 声明面 + 4 个 soc 的预编译二进制只覆盖 NDC1HWC0**(见 §6.1)。

### 3.2 shape / dtype 约束

- **rank**:5D(NC1HWC0)/ 6D(NDC1HWC0)/ 4D(NCHW 特例);`variance`/`mean`/两输出携带空间维=1。
- **dtype**:`dy`/`x` ∈ {float16, float32} 且两者同 dtype;`variance`/`mean`/`res_gamma`/`res_beta` 恒为 float32;**无 bf16**(A5 遵循 A2,不照抄 ops-nn `instance_norm` *前向* 新增的 bf16)。
- **动态性**:`dynamicShapeSupport.flag=true`、`dynamicRankSupport.flag=true`、`dynamicCompileStatic.flag=true`(ini)。已发布二进制 shape 均为 `[-2]`(unknown-rank)。
- 校验仅 `check_shape` / `check_dtype`,无额外结构约束。

### 3.3 通路(canndev 源码 + torch_npu 二进制逐条核实)

| 通路 | 910B/910C | 依据 |
|---|---|---|
| GE 图 | ✅ | `REG_OP` + `IMPL_OP_INFERSHAPE(INTrainingUpdateGrad)` + `@register_operator("INTrainingUpdateGrad")` + ini(`opFile.value=in_training_update_grad`)+ 4 soc 已发布二进制。本算子即 InstanceNorm 训练反向 GE 图内部节点。 |
| tf | ❌ | `ops/built-in/framework/tf_plugin` 全树 grep `INTrainingUpdateGrad` = 0 命中,无注册。 |
| onnx | ❌ | `ops/built-in/framework/onnx_plugin` grep = 0 命中,无 parser。 |
| caffe | ❌ | `ops/built-in/framework/caffe_plugin` grep = 0 命中,无 parser。 |
| torch 单算子 | ❌ | `strings /opt/buildtools/python-3.12.9/lib/python3.12/site-packages/torch_npu/lib/libtorch_npu.so \| grep -i INTrainingUpdateGrad` → **0 命中**(连 `INTraining` 子串都无);`nm -D` 亦无。无 aclnn 调用、无 aten/PrivateUse1 绑定。 |
| torch 图 | ❌ | 同上,torch_npu 二进制无任何 `INTrainingUpdateGrad` 绑定;该算子仅由上层(GE)图在做 InstanceNorm 训练反向时内部构造,torch 侧无直达通路。 |
| aclnn | ❌ | canndev 无 `op_api`/`aclnnINTrainingUpdateGrad`(find/grep 均 0)。GE/graph 算子,无 aclnn 单算子入口。 |

> 结论:**纯 GE 图算子**(唯一直达通路 = GE 图);tf/onnx/caffe/torch/aclnn 全部无。

### 3.4 产品

- **已发布二进制(binary_config,实际预编译)**:`ascend910`、`ascend910b`、`ascend910_93`、`ascend310p` —— 各恰 **2 个 config,均 NDC1HWC0**,dtype 组合 =(dy/x=fp16, 其余 fp32)与(全 fp32),shape `[-2]`。
- **A2 家族基线(本需求对齐目标)**:`ascend910b`(910B)/ `ascend910_93`(910C)。
- ini 声明面更广(另含 `as31xm1/bs9sx1a/bs9sx2a/mc61am21a/ascend610/ascend610lite/ascend310b/ascend031/ascend310p/ascend910` 等),但本次 A5 仅对齐 910B/910C 能力边界。

## 4. 本次需求目标架构

纯 A5:**Ascend950 / DAV_3510 / arch35**,regbase(A2 为 TBE-DSL auto-schedule,无手写 C 内核可 line-port → arch35 从零 AscendC/regbase 重写,DSL 仅作 §2 数学参照)。

- **A5 vs A2 原型完全一致**(同 4 输入 / 2 输出 / 无属性;dtype 集不变,无 bf16 扩展)→ def 用 **op 级原型 + 单个 `AddConfig("ascend950", aicore_config)`**(deep_norm / instance_norm 范式),**不做 per-config `regbaseConfig` I/O 重定义**。
- **SOC 隔离:不需要。** 本算子在 ops-nn 是**全新 arch35-only 目录**(grep 确认 ops-nn 尚无 INTrainingUpdateGrad host/kernel);A2 的 TBE-DSL 实现在**独立仓 canndev**,无共享单内核需保护 → 红线 `arch35-must-not-touch-a2-functionality` 在此不触发。只发 ascend950 config,canndev 的 910/910b/910_93/310p 二进制不动。

## 5. 新增范围

**无,全对齐 910B/910C 支持范围(§3)。** 仅新增 `ascend950` 目标产品;dtype/shape/format/通路边界一律对齐 A2(910B/910C)。

> arch35 内核 / tiling / 归约实现属**实现细节**,见 02 设计,不在本节。

## 6. 附录

### 6.1【A2】binary_config 实际只发布 NDC1HWC0(fp16+fp32)

- 证据:`ascend910b` ini `[INTrainingUpdateGrad]` 段 `input*.format=NDC1HWC0,NDC1HWC0`(仅 NDC1HWC0,两 dtype 列 fp16/fp32);`ascend910`/`ascend910b`/`ascend910_93`/`ascend310p` 四个 `in_training_update_grad.json` 各 2 config,`format` 全为 `NDC1HWC0`。
- 反差:`op_select_format`(dynamic 行 40-111)另提供 `NC1HWC0`(5D 通用分支)与 `NCHW`(`ori_format==NCHW && rank==4 && ori_shape[0]==1 && ori_shape[2]==1` 特例)。**但预编译二进制 + ini 声明只覆盖 NDC1HWC0。**
- 结论:A5 **首要对齐 NDC1HWC0 fp16+fp32**;`NC1HWC0`(5D)/`NCHW`(特例)是否落地,见 §6.5 待确认。

### 6.2【A2】eps 硬编码 1e-6,不是 REG_OP 属性

- `Constant.EPSLON = 1e-6`(dynamic 行 37);compute `data_adds = tbe.vadds(variance, Constant.EPSLON)`(行 172)。REG_OP 无任何 attr。A5 沿用常量 1e-6。

### 6.3【A2】op_select_format 签名/输出名陈旧,以 REG_OP 为准

- `op_select_format(dy, x, variance, mean, diff_scale, diff_offset, epsilon, ...)` 形参仍带**无用的 `epsilon`**、输出名仍是**陈旧的 `diff_scale/diff_offset`**(REG_OP 已是 `res_gamma/res_beta`,且无 epsilon attr)。属历史遗留,**以 REG_OP + compute 为权威**,A5 不复制这些陈旧命名。

### 6.4【A2】与 INTrainingUpdateGradGammaBeta 的流水关系(区分近亲)

InstanceNorm 训练反向三阶段:
1. **`INTrainingUpdateGrad`(本算子)**:对**空间维**归约 → `res_gamma/res_beta`,保留 per-(N,C)。
2. **`INTrainingUpdateGradGammaBeta`(独立算子,非本算子)**:对 **N** 归约(infershape `SetDim(0,1)`,dim0→1)→ per-channel `pd_gamma/pd_beta`。
3. `INTrainingReduceGrad`:产出 `pd_x`。

两者 infershape 明显不同(本算子拷贝 variance shape;GammaBeta 把 dim0 置 1)。**本需求仅阶段 1**,勿把 GammaBeta 的 N 归约并入。

### 6.5【A5】待确认项

- **(a) format 落地范围**:A5 是否需要 `NC1HWC0`(5D)/`NCHW`(N=1,H=1 特例),还是仅 `NDC1HWC0`(已发布二进制唯一覆盖)即可满足?建议**先对齐已发布 NDC1HWC0 fp16+fp32**,其余按需评估。
- **(b) DataCopyPad 对齐**:空间维/D 非 32B(block)对齐时 `rightPadding` 须按 block 对齐(非 VL 对齐),否则真机 VEC_ERROR(norm 家族踩坑)。
- **(c) 大空间回退**:整行加载需 UB 容量校验,大空间(D)溢出 UB 时 tiling 须拒绝或回退 welford/streaming 路径。
- **(d) 空归约保护**:zero-spatial / 空归约分支仍须写出两个输出(参照 instance_norm `ReduceEmpty` 模板)。
- **(e) torch 图通路**:当前 torch_npu 无任何绑定;如需从 torch 侧触达需上层 GE 图构造,本次不涉及。GE-only 验证走 `test_geir` 路径,无 aclnn 腿。
