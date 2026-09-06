# NonZeroWithValue 需求文档

> 转测交付件 01 —— 只做 A5(arch35 / Ascend950)。
> A2 权威来源:canndev 开源仓 `/workspace/gitCode/canndev`
> - proto + infershape:`ops/built-in/op_proto/inc/array_ops.h` REG_OP(NonZeroWithValue) + `array_ops.cc:1228 NonZeroWithValueInfer`
> - TBE(TIK)实现:`ops/built-in/tbe/impl/non_zero_with_value.py`
> - 算子信息配置(实际编译支持):`op_info_cfg/ai_core/{ascend910b,ascend910_93,ascend310p}/aic-*-ops-info.ini`
>
> A5 结构参照:ops-nn `index/non_zero`(已含 arch35 regbase 的普通 NonZero)。

---

## 1. 功能概述

NonZeroWithValue:找出 **2D 输入 `x`** 中的全部非零元素,一次返回三样:
- `value`:非零元素的值(同 x dtype)
- `index`:非零元素的坐标(每个非零 2 个:行、列)
- `count`:非零元素个数(标量)

采用 **"静态 max-size 输出缓冲 + count 标量"** 模式:输出 shape **不数据依赖**,按最大(即全非零)预留 —— `value=[numel]`、`index=[2×numel]`、`count=[1]`;真实有效长度由 `count` 给出。与 PyTorch NonZeroWithValue 对齐。下游若需实际 shape,由配套 NonZeroWithValueShape 处理(**本次不交付**)。

## 2. 计算公式

设 `x` 形状 `[row, col]`,`numel = row*col`:

1. 按行主序(row-major)遍历 `x`,判定每个元素是否非零。
2. 对第 k 个非零元素(遍历序):
   - `value[k]` = 该元素的值。
   - 记录其坐标 `(r_k, c_k)`。
3. `index` 按**坐标主序(transposed / 坐标分块)**排布,逻辑形如 `[2, numel]` 展平成 `[2×numel]`:
   前半段 `[0, numel)` 存所有行号 `r_0..r_{N-1}`,后半段 `[numel, 2×numel)` 存所有列号 `c_0..c_{N-1}`(**非** `(r,c)` 交错)。这正是 A2 TIK 中 `data_out[·,0,·]=行 / data_out[·,1,·]=列` 的排布,也是 `transpose=True` 的含义。
4. `count[0]` = 非零元素总数 N。value/index 中超出 N 的尾部为无效预留区。

属性:
- `transpose`(Bool):控制 index 排布。见 §6 —— A2 AICore 仅支持 `transpose=True`(坐标主序)。
- `dtype`(Type,默认 DT_INT32):控制 `index` 输出 dtype。

infershape(`NonZeroWithValueInfer`):`value=[numel]`、`index=[2×numel]`、`count=[1]`;`rank<2 → GRAPH_FAILED`;`UNKNOWN_RANK` 透传。

## 3. 910B/910C 支持范围

> 910B = ascend910b,910C = ascend910_93(A2 家族)。本节是客观基线,A5 对齐它。

### 3.1 原型(输入/输出/属性)
| 名称 | 角色 | dtype | shape |
|---|---|---|---|
| x | Input(REQUIRED) | **FLOAT32**(实机,见 §6.1) | **严格 2D**(rank==2) |
| value | Output | 同 x(FLOAT32) | `[numel]`(=row*col,max) |
| index | Output | INT32(由 attr `dtype` 定,默认 INT32) | `[2×numel]`(max) |
| count | Output | INT32 | `[1]` |
| transpose | Attr(OPTIONAL,默认 false) | BOOL | AICore 仅支持 true(见 §6.2) |
| dtype | Attr(OPTIONAL,默认 DT_INT32) | Type | 控制 index dtype |

### 3.2 shape / dtype 约束
- 输入**严格 2D**:`_check_input_params` 用 `min_rank=2, max_rank=2`;infershape `DimNum<2 → FAILED`。
- **dtype 实机仅 FLOAT32**:TBE `_check_input_params` 对 x/value `check_dtype(("float32",))`;index/count 恒 INT32。
- index 为 2×N 坐标;value/index 按**全非零最大 size** 申请。
- **元素总数 row×col ≤ INT32_MAX(2³¹-1)——A2 固有约束**:index/count 输出恒 INT32,坐标线性索引与 count 上限均为 numel,超出则 int32 坐标无法表示;A2 TIK 内部 count 亦用 uint32、index 输出 int32,受同一固有上限。**A2 无显式守卫(超限静默算错);A5 tiling 显式校验 `numel ≤ INT32_MAX` 干净返回 `GRAPH_FAILED`**(防御性加,对齐 A2 真实支持面;差异见 §6.4)。
- workspace 较大(TIK 用 data_out/value_out/shape_out/sync_barrier 多块),关注 device 内存。

### 3.3 通路(canndev 源码 + torch_npu 二进制逐条核实)
| 通路 | 910B/910C | 依据 |
|---|---|---|
| GE 图(geir) | ✅ 支持 | `array_ops.cc` `NonZeroWithValueInfer` + `INFER_FUNC_REG` |
| tf | ✅ 支持 | `tf_plugin/nonzero_with_value_plugin.cc` `REGISTER_CUSTOM_OP("NonZeroWithValue")`,含 `output_type→dtype` 映射 |
| onnx | ❌ 不支持 | `onnx_plugin/nonzero_plugin.cc` 仅映射 `ai.onnx::NonZero`→**普通 NonZero** |
| caffe | ❌ 不支持 | caffe_plugin 无 nonzero |
| torch 单算子 | ❌ 不涉及 | aclnn-only 架构,torch_npu 无 NonZeroWithValue 绑定;`aten::nonzero` 是不同算子(dispatcher 权威判定) |
| torch 图 | ❌ 无独立通路 | canndev 无 torch/pytorch plugin 目录;proto "Compatible with PyTorch" 仅 IR 层声明 |
| aclnn | ❌ 不支持 | canndev/ops-nn 均无 NonZeroWithValue aclnn(普通 NonZero 才有) |

### 3.4 产品
ascend910b / ascend910_93 / ascend310p(三者 op_info_cfg 均有)。

## 4. 本次需求目标架构

纯 A5:**Ascend950 / DAV_3510 / arch35**,regbase(或按设计选 SIMT)实现,不照抄 A2 arch22/TIK。**A5 vs A2 差异必 soc 隔离,不碰 A2 功能/原型**。

## 5. 新增范围

**🆕 x/value dtype 从 FLOAT32-only 扩展到全 12 类**(使 A5 proto 与实现一致)。其余支持面全部对齐 910B/910C(shape / attr / 输出语义 / 通路),无其它扩展。下表逐项:

| 维度 | A5 支持范围 | 相对 A2 |
|---|---|---|
| **dtype** | **x/value 支持 12 类:DOUBLE/FLOAT/FLOAT16/INT8/UINT8/INT16/UINT16/INT32/UINT32/INT64/UINT64/BOOL**;index/count 恒 INT32 | **🆕 新增**(A2 实机仅 FLOAT32) |
| shape | 严格 2D | 一致 |
| transpose | `transpose=True`(对齐 A2 AICore;false 见 §6.2) | 一致 |
| 输出语义 | 静态 max-size(value=[numel]/index=[2×numel]/count=[1])+ count | 一致 |
| 通路 | GE + tf | 一致 |
| Shape 变体 | 不交付 NonZeroWithValueShape | 一致(A2 有,本次不做) |

### 5.1 新增 dtype 支持(重点)
- **动机**:A2 存在"proto 声明 12 类 vs op_info/实机仅 float32"的三层不一致(见 §6.1)。本次把 A5 实现补齐到 proto 声明的全 12 类,**在 A5 上消除该不一致**(A5:proto = op_info = 实机 = 12 类)。
- **A2 不变**:A2(910B/910C)仍为 float32-only —— soc 隔离,本次**不碰** A2 原型/功能/产物(def 仅 `AddConfig("ascend950")`;proto 是 A5 独立扩展,无 A2 nzv 共享)。
- **支持边界**:12 类**仅 x/value**;index/count 恒 INT32;shape/attr/输出语义/通路均不变。dtype 之外无任何新增。
- 各 dtype 的内核实现分层(regbase / 非 regbase 兜底)属**实现细节**,见 02 设计,不在本支持面清单。

> **通路仍对齐 A2:GE + tf,无 aclnn**(canndev/ops-nn 的 NonZeroWithValue 本就无 aclnn;aclnn 架构上 SOC 无关,不单独在 A5 建)。本次唯一超出 A2 的支持面 = **x/value 12 类 dtype**;其余全对齐。

## 6. 附录

### 6.1【A2】dtype "三层次声明不一致" —— 实机只 float32
| 层次 | 声明 | 性质 |
|---|---|---|
| GE proto REG_OP | DOUBLE/FLOAT/FLOAT16/INT8/UINT8/INT16/UINT16/INT32/UINT32/INT64/UINT64/BOOL(12 类,无 BF16) | **IR 层宽泛声明**(TensorType 通用集),非实际支持 |
| op_info_cfg(实际编译产物) | `input0.dtype=float`(仅 float32) | **权威:真正编出来的 binary 支持面** |
| TBE `_check_input_params` | `check_dtype(("float32",))` | **权威:运行期只放行 float32** |

> `non_zero_with_value.py` 里 `dtype_dict={fp16,fp32,int32,uint32,int64}` 只是**按 dtype 取字节数的查表**,不是支持列表,易误读。
> **结论:A2 实机 = float32 + 2D only(A2 保持不变)。**
> **【A5】本次将 x/value 补齐到 proto 声明的全 12 类,在 A5 上消除此三层不一致(A5:proto = op_info = 实机 = 12 类);A2 仍 float32-only,soc 隔离不受影响。见 §5。**

### 6.2【A2】transpose=False 实际不支持 —— A5 对标只做 transpose=True(已查实,附证据)

**实际情况**:proto/infershape 默认 `transpose=false`,但 A2 实机 **transpose=False 跑不起来**——AICore 主动拒绝,且声明回落的 AICPU **没有本体 kernel 接住**,是悬空的死路径。**A2 实机唯一可跑的是 transpose=True**。

**逻辑链**:若 "false→AICPU 且 AICPU 通" 成立,则 A2 支持 false、A5 须对标。但前提**不成立**——AICPU 无 NonZeroWithValue 本体 kernel,故 false **不通**。

**证据(canndev 源码 + 部署 CANN 双查)**:

| # | 证据 | 结论 |
|---|---|---|
| 1 | TBE `non_zero_with_value.py` `check_supported`:`if transpose: return True`;else `return False,"the attr transpose if false is not supported!"` | AICore(TBE)对 false **主动拒绝**,声明"go to AICPU" |
| 2 | 全仓 `REGISTER_CPU_KERNEL` 仅 `kNonZero` / `kNonZeroWithValueShape` / `kNonZeroWithValueShapeV2` | AICPU **无 NonZeroWithValue 本体** kernel |
| 3 | canndev `aicpu_kernel.ini` + 部署 `aicpu_kernel.json`:仅 `[NonZero]`/`[NonZeroWithValueShape]`/`[NonZeroWithValueShapeV2]`,无 `[NonZeroWithValue]` 段 | 源码/部署双侧 AICPU **均未注册**本体 |
| 4 | 部署 CANN 精确 `NonZeroWithValue`(排 Shape) 仅出现在 `array_ops.h`/`ops_proto_legacy.h`(IR)、`npu_supported_ops.json`(tf)、`ai_core/tbe/impl/ops_legacy/non_zero_with_value.py`(仅 True);**aicpu 侧零命中** | 本体仅 ai_core(True) 一份实现,无 aicpu 落地 |
| 5 | ST `test_non_zero_with_value_custom.py:34` 传参 `True`(x=(1000,21136) fp32) | 唯一被测路径 = **transpose=True** |
| 6 | 全部 ops-xx 开源仓(ops-nn/ops-cv/ops-math/ops-blas/ops-transformer/ops-multimodal-fusion/ops-tensor/ops-sparse) 搜 `NonZeroWithValue` **零命中** | 本体**未开源**到任何 ops 仓,也无 aicpu 本体开源实现 |

> family 里 AICPU 确有实现,但落在 **`NonZeroWithValueShape`(第二段,收 max-size→实际 shape)**,不是本体;01 已明确不交付 Shape。

**结论**:A2 实机 = **transpose=True only**。→ **A5 对标,只做 `transpose=True`**(坐标主序);transpose=False 不交付。

### 6.3【A2】workspace 占用较大
- A2 TIK 用多块中间 buffer(data_out / value_out / shape_out)+ sync_barrier,workspace 较大。A5 设计需评估 device 内存占用。

### 6.4【A2/A5】元素总数 ≤ INT32_MAX 约束(A2 固有、无显式守卫;A5 显式守卫)
- **约束 A2/A5 共有**:index/count 输出恒 INT32,坐标线性索引与 count 上限均为 numel(=row×col),故 `numel ≤ INT32_MAX(2³¹-1)`。A2 TIK 内部 count 用 uint32、index 输出 int32,受同一固有上限。
- **A2 无显式守卫**:TBE `_check_input_params` 仅校验 2D,无 numel 上限校验;numel>2G 时 int32 坐标截断、uint32 count 前缀和回绕 → **静默算错**。
- **A5 显式守卫(防御性硬化,对齐 A2 真实支持面)**:tiling 显式 `numel_ > INT32_MAX → GRAPH_FAILED` + `row×col` 溢出安全乘法校验(`col > INT64_MAX/row → FAILED`)。对 numel≤2G 合法输入行为与 A2 一致,仅把 A2 会静默 botch 的超限输入改为干净拒绝。
- 该 host 守卫同时兜住 kernel 侧的 general.h `Arange(int32)` 截断与 base.h `uint32 gmOffset_` 前缀和回绕——kernel 类型不变,超限输入在 host 即被拦,永不进 kernel。
