# L2NormalizeGrad 需求文档

> 转测交付件 01 —— 只做 A5(arch35 / Ascend950)。A2 仅作权威基线。
> A2 权威来源:canndev 开源仓 `/workspace/zl_tmp/canndev`
> - proto:`ops/built-in/op_proto/inc/nn_batch_norm_ops.h:75-82`(`REG_OP(L2NormalizeGrad)`)
> - infershape:`ops/built-in/op_proto/nn_batch_norm_ops.cc:418-429`
> - TBE(TBE-DSL / auto_schedule):`ops/built-in/tbe/impl/l2_normalize_grad.py`
> - 算子信息(实际编译支持):`ops/built-in/tbe/op_info_cfg/ai_core/{ascend910b,ascend910_93,...}/aic-*-ops-info.ini`
>
> A5 结构参照:ops-nn `norm/rms_norm_grad`(dx 归约骨架)+ `norm/deep_norm`(arch35 接线)。

---

## 1. 功能概述

L2NormalizeGrad 是前向 L2Normalize(`y = x / max(sqrt(Σ_dim x²), eps)`)的**反向算子**。三输入 `x`(前向输入)、`y`(前向输出 = 归一化后的 x)、`dy`(上游梯度),单输出 `dx`(对 x 的梯度)。核心模式:沿属性 `dim` 指定的轴做**两次归约**(`Σ_dim x²` 求范数、`Σ_dim(y·dy)` 求校正项),将逐组标量 keepdims 广播回全形状后按元素合成。x/y/dy/dx 同形同 dtype、format ND。属于 GE 梯度图内部反向算子(无框架直接来源、无 aclnn)。

## 2. 计算公式

设沿 `dim` 轴集(keepdims + 广播回全形状)归约:

```
n  = max( sqrt( Σ_dim(x²) ), eps )      # 每组标量,广播回全形
s  = Σ_dim( y · dy )                     # 每组标量,广播回全形
dx = ( dy − y · s ) / n
```

即 **`dx = (dy − y·Σ_dim(y·dy)) / max(sqrt(Σ_dim x²), eps)`**。

- 每组两次归约:`Σ_dim(x²)`(算范数)与 `Σ_dim(y·dy)`(算校正项);fp16 路径 A2 全程 cast 到 fp32 做归约+计算再 cast 回 fp16(**arch35 同样 fp32 累加**,见 `l2_normalize_grad.py:70-101`)。
- **属性对语义的影响**:
  - `dim`(ListInt,proto 默认 `{}`;impl 默认 `1`)—— 归约/归一化轴集,决定按哪些轴分组归约。
  - `eps`(Float,proto 默认 `1e-4`)—— 分母下限(`vmaxs(||x||, eps)`,等价 torch `clamp_min`)。
- **infershape 结论**(`nn_batch_norm_ops.cc:418-426`):`dx` 取 `x` 的 shape 与 dtype,无失败分支、不涉及 UNKNOWN_RANK。host 侧另强制 `x==y==dy` 同形,否则 `raise_err_inputs_shape_not_equal`(`l2_normalize_grad.py:171-173`)。

## 3. 910B/910C 支持范围（canndev 权威）

> 910B = ascend910b,910C = ascend910_93(A2 家族)。本节是客观基线,A5 对齐它。

### 3.1 原型(输入/输出/属性)
| 名称 | 角色 | dtype | shape |
|---|---|---|---|
| x | Input | float16, float32 | ND,1D–8D;`= y = dy` 同形(host 强制) |
| y | Input | float16, float32 | ND,`= x`(前向输出/归一化后的 x) |
| dy | Input | float16, float32 | ND,`= x`(上游梯度) |
| dx | Output | float16, float32 | ND,`= x`(infershape 取 x 形状/dtype) |
| dim | Attr | ListInt(proto 默认 `{}`;impl 默认 `1`) | 归约/归一化轴集 |
| eps | Attr | Float(proto 默认 `1e-4`) | 分母下限 |

依据:`REG_OP` `nn_batch_norm_ops.h:75-82`;ini `aic-ascend910b-ops-info.ini:5793-5821`(`x/y/dy/dx` dtype=`float16,float`,format=`ND,ND`,`reshapeType=NC`,`attr.list=dim,eps`;`attr_dim.type=listInt` required、`attr_eps.type=float` required)。

### 3.2 shape / dtype 约束
- **dtype**:`float16` / `float32` 二选一,x/y/dy/dx **同 dtype**;**无 bf16**(`check_dtype(("float16","float32"))`,`l2_normalize_grad.py:153`)。
- **shape**:proto 1D–8D,ND;`x==y==dy` 同形(host 强制),`dx` 同形。
- **dim 实际支持**:impl docstring 明确"only support `dim=1`(for NC/NCHW)and `dim=[1,4]`(for NC1HWC0)in this version"(`l2_normalize_grad.py:56-57,138-139`),即实机落地/验证的仅**通道轴 `dim=1`** 与 **5HD 拆分 `dim=[1,4]`**。ini `attr_dim.value=all` 只是配置未收窄,不代表任意多轴已验证(见 §6.1)。
- **eps**:proto 默认 `1e-4`,调用时传入;impl 签名默认 `1e-12`(存在不自洽,见 §6.2)。

### 3.3 通路(canndev 源码 + torch_npu 二进制逐条核实)
| 通路 | 910B/910C | 依据 |
|---|---|---|
| GE 图 | ✅ | `REG_OP` + `L2NormalizeGradInferShape`(`nn_batch_norm_ops.cc:418`)+ TBE impl `l2_normalize_grad.py` + op_info_cfg 在 `ascend910b`/`ascend910_93` 均声明 |
| tf | ❌ | `framework/tf_plugin/` 无 `L2NormalizeGrad` 注册(`grep -rin normalize framework/` 仅命中无关的 `NormalizeBBox` / `ScopeNormalizeBBoxPass`);反向算子由 GE 梯度图内部生成,不来自框架 |
| onnx | ❌ | `framework/onnx_plugin/` 无任何 `L2Normalize*`(`grep -rin l2_normalize onnx_plugin/` = 0) |
| caffe | ❌ | `framework/caffe_plugin/` 仅有前向 Caffe 专有 `Normalize`(`normalize_plugin.cc:51` `OriginOpType("Normalize")`),非本反向算子 |
| torch 单算子 | ❌ | `strings /opt/buildtools/python-3.12.9/.../torch_npu/lib/libtorch_npu.so \| grep -i aclnnL2NormalizeGrad` → **0 命中**,且全库无 `L2Normalize` 串;无 aclnn 可分发 |
| torch 图 | ❌ | 无 aclnn,N/A |
| aclnn | ❌ | canndev 与 ops-nn 均无 `op_api/l2_normalize_grad`(`find -path *op_api* -iname *l2_normalize_grad*` = 空) |

> 结论:L2NormalizeGrad 是 **GE 梯度图专用反向算子,仅 GE 图通路**;无框架插件、无 aclnn/torch 单算子。此与 proto 注释"Compatible with the L2 scenario of PyTorch operator NormalizeGrad"(仅说明语义来源,非绑定)一致。

### 3.4 产品
- A2 家族:**ascend910b / ascend910_93**(op_info_cfg 声明)。
- 更广历史 soc(ini 亦声明,非本次范围):ascend910 / ascend310p / ascend310b / ascend610 / as31xm1 等。
- **无 ascend910_95**(该 soc ini 无 L2NormalizeGrad)。

## 4. 本次需求目标架构

纯 A5:**Ascend950 / DAV_3510 / arch35**,regbase(不照抄 A2 的 TBE-DSL auto_schedule)。A2 impl 为 TBE-DSL 自动调度(非手写 C),arch35 需**从零手写 AscendC 内核**(仅数学/归约语义沿用)。

原型与 A2 完全一致(3 输入 x/y/dy + 1 输出 dx,attr `dim` ListInt / `eps` Float,dtype {fp16,fp32},format ND),**无原型差异 ⇒ 不需 soc 隔离**:仅在 def 追加 `AddConfig("ascend950", aicoreConfig)`(同 fp16/fp32 I/O),内核经 `op_kernel/arch35/` + `add_kernel_sources ... ascend950` 双代生成自然隔离。🔴 不碰 A2 共享单内核 / 共享构建行为(红线 R2)。

## 5. 新增范围

**无,全对齐 910B/910C 支持范围(§3)。** dtype(fp16/fp32、无 bf16)、shape、`dim`/`eps` 语义、GE-only 通路、能力边界一律对齐 A2;仅新增 ascend950 目标产品。

> 实现细节(arch35 内核 / tiling / full_load vs split_d / 双代路由)属实现细节,见 02 设计,不在本节。

## 6. 附录

### 6.1【A2】闭式解仅在 `||x|| > eps` 区与 torch autograd 一致(clamp 区发散)
A2 闭式 `dx = (dy − y·Σ(y·dy)) / max(||x||, eps)` 由 `∂y_i/∂x_j = (δ_ij − y_i y_j)/n`(n=||x||)推导,**仅在 `||x|| > eps`(未触发 clamp)区与 torch autograd 完全一致**。在 clamp 区(`||x|| < eps`,n=eps 常数)真实 autograd 为 `dx = dy/eps`(无 `y·s` 校正项),而 A2 闭式仍保留 `y·s` 项,故对**近零行发散**。
- 影响:golden 用 torch autograd(`F.normalize(x,p=2,dim,eps)` 反传取 `x.grad`,`clamp_min(eps)==vmaxs`)时,输入须保持正常尺度使 `||x||>eps`,避开全近零行;泛化判读时"golden~1e-6 附近 >10% 相对误差"为伪告警,非真 bug(见 00_spec §7 裁决规则)。

### 6.2【A2】`dim` 历史用法(5HD)与多轴支持的待核实
impl docstring 声明仅支持 `dim=1`(NC/NCHW)与 `dim=[1,4]`(NC1HWC0)。`dim=[1,4]` 是 **5HD(NC1HWC0)对 C 轴的拆分**(C = C1×C0),属**历史 5HD 布局**;arch35 走 ND-only,该 5HD 多轴用法**是否保留需据 A2 owner 核实并标待确认**。`check_op_params` 同时接受 `REQUIRED_ATTR_LIST_INT` 或 `REQUIRED_ATTR_INT`(`l2_normalize_grad.py:109`),即单 int 与 list 均可传;但 ini `attr_dim.value=all` 仅表示配置未收窄,不等于任意多轴组合已实机验证 —— **实证支持面 = `dim=1` 单通道轴 + `dim=[1,4]` 5HD**,其余多轴未见验证。

### 6.3【A2】`eps` 默认值 proto(1e-4) vs impl(1e-12)不自洽
proto `ATTR(eps, Float, 0.0001f)` = **1e-4**;impl 签名默认 `eps=1e-12`,docstring 又称"Default: 1e-12(float32),1e-4(float16)"。三处不一致。eps 实际由调用时传入,**契约以 proto 默认 `1e-4` 为准**;A5 def/tiling 默认对齐 proto 的 1e-4。

### 6.4【A5】待确认项
- **`dim` 多轴支持范围**:arch35 拟 scope 为 ND + 单归约轴(对齐 A2 `dim=1`;`dim=last`/2D `[N,C]` 结构与 rms_norm_grad dx 一致)。5HD `dim=[1,4]` 与"4D NCHW 中间轴 `dim=1` 的跨步归约"是否需实现,**待 A2 owner 确认**后定;默认按 A2 实证支持面(单通道轴)落地,不擅自扩多轴。
- **无原型差异**:确认不新增 bf16、不新增通路(保持 GE-only)、不建 `config/ascend950`(ascend950 binary 走 def `AddConfig`)。
