# GemmaRmsNorm 需求文档

> 转测交付件 01 —— 本次交付 A5(arch35 / Ascend950)。
> A2 权威来源:ops-nn 本工程 `norm/gemma_rms_norm/`(def / A2 kernel / proto / aclnn docs)+ 复用的 `norm/rms_norm/` tiling。
> 版权年份:2026。

---

## 1. 功能概述

GemmaRmsNorm 是大模型常用的归一化算子,是 RmsNorm 的 Gemma 变体:归一化时对缩放因子 gamma 执行 **+1 偏置**(`(1 + gamma)`),其余与标准 RMSNorm 一致。

- 输入:`x`(待归一化张量)、`gamma`(每元素缩放因子);属性 `epsilon`(防除零,默认 1e-6)。
- 输出:`y`(归一化结果,与 x 同 dtype/shape)、`rstd`(均方根倒数,恒 float32)。
- 核心模式:沿末尾若干维(gamma 覆盖的维)做**均方根归约 + 逐元素仿射**,per-row(归约行)一遍/两遍 reduce。无 mean/beta,无量化。

## 2. 算法描述

设 x 的末尾 n 维与 gamma 的 shape 对齐(`gamma_shape = x_shape[n:]`,n < x.dims()),把 x 视作 `[num_row, num_col]`:`num_col = Π(gamma 覆盖的维)` 为归约长度,`num_row = Π(其余前置维)` 为归约行数。对每一行:

```
rstd = 1 / sqrt( mean(x_i^2) + epsilon )          # mean 沿 num_col,即 (Σ x_i^2)/num_col
y_i  = (1 + gamma_i) * (x_i * rstd)               # Gemma 特有:gamma 先 +1(fp32 下做),再乘
```

- **Gemma 偏置**:`(1 + gamma)`。实现里以 `Adds(gamma, 1.0f)`(fp32)完成,由 tiling 的 `is_gemma` 标志位选通(与 RmsNorm 共用同一套 kernel,`is_gemma=0` 即退化为普通 RmsNorm)。
- **数值口径**:平方和、mean、rstd 全程 fp32 计算;rstd 用 `Sqrt+Div` 精确路径(非 Rsqrt)。
- **epsilon**:加在 mean(x²) 之上再开方,防除零。全零行 → `rstd = 1/sqrt(epsilon)`(有限值),不产生 inf/nan。
- **infershape**(`op_graph/gemma_rms_norm_graph_infer.cpp`):
  - `y.shape = x.shape`;`y.dtype = x.dtype`。
  - `rstd`:x 的前 `x.dims() - gamma.dims()` 维保持,其余(被 norm 的维)置 1;`rstd.dtype = float32`(恒定)。
  - 失败条件:`x.dims() < gamma.dims()` → GRAPH_FAILED;输入/输出个数 ≠ 2/2 → GRAPH_FAILED。
  - UNKNOWN_RANK 透传:x 为 `[-2]` → rstd 取 x;gamma 为 `[-2]` → rstd 取 gamma。

## 3. A2 支持范围清单(ops-nn 本工程权威)

### 3.1 原型(输入/输出/属性)
| 名称 | 角色 | dtype | shape |
|---|---|---|---|
| x | Input(REQUIRED) | float16 / bfloat16 / float32 | 1D~8D,ND |
| gamma | Input(REQUIRED) | float16 / bfloat16 / float32(**与 x 同 dtype**) | 1D~8D,`gamma_shape = x_shape[n:]` |
| epsilon | Attr(OPTIONAL) | float32 | 默认 1e-6 |
| y | Output(REQUIRED) | 同 x | 同 x |
| rstd | Output(REQUIRED) | **float32(恒定)** | x 前 (dims_x − dims_gamma) 维,其余置 1 |

依据:`op_host/gemma_rms_norm_def.cpp`(910b/910_93 config)、`op_graph/gemma_rms_norm_proto.h`、`docs/aclnnGemmaRmsNorm.md`。

### 3.2 shape / dtype 约束
- x/gamma 秩 1~8;gamma 必须是 x 的末尾连续维(`gamma_shape = x_shape[n:]`,n < x.dims())。
- **dtype 三元组同型**:x/gamma/y 必须一致,取 {fp16,fp16,fp16} / {bf16,bf16,bf16} / {fp32,fp32,fp32} 之一;rstd 恒 fp32(见 def 索引 config、docs「各平台支持数据类型」表)。
- 不支持 double(指令不支持)。
- 仅 ND 格式;支持非连续(def `AutoContiguous()`,docs 非连续列 √)。
- 支持空 Tensor(docs 明确 x/gamma/y/rstd 均「支持空Tensor」)。
- 边界:输入含 inf → 输出 inf;输入含 nan → 输出 nan(docs 约束说明)。

### 3.3 通路(源码逐条核实)
| 通路 | A2 | 依据 |
|---|---|---|
| GE 图 | ✅ | `op_graph/gemma_rms_norm_proto.h` `REG_OP(GemmaRmsNorm)` + `gemma_rms_norm_graph_infer.cpp` `IMPL_OP_INFERSHAPE` |
| aclnn | ✅ | `docs/aclnnGemmaRmsNorm.md` `aclnnGemmaRmsNormGetWorkspaceSize/aclnnGemmaRmsNorm`;`examples/test_aclnn_gemma_rms_norm.cpp` |
| tf | ❌ | 无 tf plugin |
| onnx | ❌ | 无 onnx plugin |
| caffe | ❌ | 无 caffe plugin |
| torch 图 | ❌ | 无独立注册(经 aclnn/GE) |

### 3.4 产品
A2 侧:Ascend910b(Atlas A2)、Ascend910_93(Atlas A3)。另 def 还挂了 **kirinx90 / kirin9030** 两个端侧 config(fp16/fp32,**不含 bf16**)——见 §6.2。

## 4. A5 支持范围清单

A5(arch35 / Ascend950)是 A 类移植:A2 已存在,本次新增 arch35 通路。支持面默认对齐 A2:

| 维度 | A5 支持范围 | 相对 A2 |
|---|---|---|
| dtype(同型) | x/gamma/y 同型 {fp16,bf16,fp32};rstd 恒 fp32 | 一致 |
| **dtype(mix-type)** | **x=fp16/bf16 + gamma=fp32 + y=fp16/bf16**;rstd 恒 fp32 | 🆕 **新增** |
| shape | 1D~8D,gamma = x 末尾维,ND | 一致 |
| attr | epsilon(默认 1e-6) | 一致 |
| 输出语义 | y=(1+gamma)*x*rstd(同 x dtype);rstd=fp32 | 一致 |
| 空 Tensor / 非连续 / inf-nan | 支持(空表现同 A2;inf→inf,nan→nan) | 一致 |
| 通路 | GE 图 + aclnn | 一致 |
| 产品 | Ascend950(950PR/950DT) | 🆕 新增平台 |

### 新增部分(重点)
- 🆕 **Ascend950(arch35)平台支持**:A2 无 950 通路,本次新增 arch35 regbase 实现(README/docs 产品表 950PR/950DT = √)。
- 🆕 **mix-type(fp32 gamma + fp16/bf16 x)**:A5 def regbase config(ascend950)声明了 2 组 mix-type —— `(x=fp16, gamma=fp32, y=fp16)` 与 `(x=bf16, gamma=fp32, y=bf16)`,gamma 保 fp32 高精度。**gemma 自己的 A2 def 只有 3 组同型,无 mix-type**,故这是 A5 相对 gemma-A2 的新增。核实结论见 §6.3:**底层 rms_norm 的 A2(910b/910_93)本就量产 mix-type(同 5 组),gemma 复用的 `GemmaWithFloat` fp32-gamma kernel 路径 A2 已验证**;aclnn 由 def 生成、不拦 mix-type。**运行期精度待实测坐实**(重点覆盖 `+1` 在 fp32 域的正确性)。

> 实现细节(arch35 regbase 内核 / tilingKey 5000·2001 / tiling 复用 rms_norm)见 02 设计,不在本清单。

## 5. 目标架构

纯 A5:**Ascend950 / DAV_3510 / arch35**,**regbase**(Reg 矢量)实现。复用 `norm/rms_norm/op_kernel/arch35/` 模板 + `norm/rms_norm` 的 arch35 tiling(靠 `is_gemma` 标志区分 Gemma/普通),不照抄 A2 arch22/TIK。

## 6. 附属说明

### 6.1【A2】mean 语义 = 均方(非中心化方差)
GemmaRmsNorm 是 RMSNorm 家族:归约量是 `mean(x²)`(未减均值),不是 GroupNorm/LayerNorm 的中心化方差。rstd 名义为「标准差倒数」,实际是「均方根倒数」`1/sqrt(mean(x²)+eps)`。这是 proto 注释与 docs 公式的一致口径,勿套用两遍中心化方差。

### 6.2【A2】kirin 端侧 config 的 dtype 收窄
def 为 kirinx90/kirin9030 单独建了 config(`GetKirinCoreConfig`),**只支持 fp16/fp32,不支持 bf16**(README 明确「Kirin X90/Kirin 9030…不支持 BFLOAT16」)。这属于 A2/端侧既有支持面,不在本次 A5(950)交付范围内,A5 不改动 kirin。列此以免把 kirin 误并入 950 支持面。

### 6.3【A5】mix-type(fp32 gamma)= A5 新增,底座已验证(已核实,附证据)
**结论**:mix-type 是 A5 相对 gemma-A2 的**正式新增能力**(见 §4),不是存疑项。核实证据:

| # | 证据 | 结论 |
|---|---|---|
| 1 | `gemma_rms_norm_def.cpp` A2 config(910b/910_93)只列 **3 组同型**;ascend950 `config_regbase` 列 **5 组含 2 组 mix-type**(x=fp16/bf16 + gamma=fp32) | gemma **A2 无 mix-type,A5 有** → A5 新增 |
| 2 | `rms_norm_def.cpp` 的 **A2(910b/910_93)** config = 与其 950 完全相同的 5 组,**本就含 2 组 mix-type** | 底层 rms_norm 的 mix-type kernel 路径 **A2 已量产验证** |
| 3 | gemma/rms_norm **均无手写 op_api/aclnn**(只有 def+docs+example)→ aclnn **由 OpDef 自动生成**,def 声明 mix-type 即放行,无代码拦截 | mix-type **非死声明**,aclnn 会暴露 |
| 4 | 共用 kernel `rms_norm_regbase_common.h` 的 `GemmaWithFloat` 有 fp32-gamma 计算路径 | kernel 路径实在 |

**docs 表只列 3 组同型** = docs 未及时补 mix-type,非"不支持"(以 def config + kernel 为权威,对齐 §6.1「新增 dtype 三层声明」的判据)。

**待运行期坐实**:精度实测重点覆盖 mix-type(gamma=fp32 + x=bf16/fp16),确认 `+1` 偏置在 fp32 域做、低精度乘法路径无精度问题(见 02 §9)。

**遗留疑问(不阻塞)**:gemma-A2 为何刻意砍成同型(而 rms_norm-A2 有 mix-type)—— 可能是 gemma-A2 当年保守只验同型。A5 恢复 mix-type 有 rms_norm-A2 背书,风险可控。

### 6.4【A5】空 Tensor 无独立 tilingKey
arch35 tiling(复用 rms_norm_tiling_arch35)对 `num_col==0` 只把 `avg_factor` 置 0,未单开 empty tilingKey(不同于 GroupNormSiluQuant 的 1000 分支)。空场景走主路径 / aclnn 短路,行为对齐 A2「支持空Tensor」。
