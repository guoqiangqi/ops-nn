# MSELossV2 需求文档

> 转测交付件 01 —— 只做 A5(arch35 / Ascend950)。
> A2 权威来源:ops-nn 开源仓已有的 **AscendC 实现** `loss/mse_loss_v2/`(非仅 canndev TBE)——
> - 原型:`op_host/mse_loss_v2_def.cpp`
> - infershape:`op_host/mse_loss_v2_infershape.cpp`
> - tiling(实机 tilingKey/支持面):`op_host/mse_loss_v2_tiling.{cpp,h}`(本次移植后 A2 份挪至 `op_host/arch22/`,内容不变)
> - 各 SoC 实际编译支持:`op_host/config/{ascend910b,ascend910_93,ascend310p}/mse_loss_v2_binary.json`
> - aclnn(复用):`loss/mse_loss/op_api/{aclnn_mse_loss.cpp, mse_loss.cpp}`
>
> A5 结构参照:双代 elementwise 黄金模板 `activation/hard_swish_grad_v2`;归约段 `loss/poisson_nll_loss`。

---

## 1. 功能概述

均方误差损失(Mean Squared Error Loss)。输入预测 `input`(x)与目标 `target`(y)(**同 shape、同 dtype**),逐元素计算平方差 `(x−y)²`,再按属性 `reduction` 归约。核心模式:**逐元素(element-wise,无跨元素依赖)+ 末端可选全轴归约到标量**。对标 PyTorch `torch.nn.functional.mse_loss` / `torch.nn.MSELoss`。

## 2. 计算公式

逐元素:
```
l_n = (input_n − target_n)²
```
按 `reduction` 归约:
```
reduction=none : L = {l_1, …, l_N}      输出与 input 同形状
reduction=sum  : L = Σ_n l_n            输出 0 维标量
reduction=mean : L = (1/N) · Σ_n l_n    输出 0 维标量,N = input 总元素数
```

**算法与排布:**
- 平方差为逐元素运算,每个输出元素仅依赖同位 `input`/`target`;kernel 将张量展平为 1D 总长处理。
- `reduction=sum/mean` 在末端做全轴归约 → 标量(非 Norm 类,不回流);`1/N` 系数(mean)在 host 端算好(`scale = 1/totalNum`),kernel 归约时施加。

**infershape 结论**(`mse_loss_v2_infershape.cpp`):
- `reduction=none` → 输出 shape = `input` shape(`*output = *input`);
- `reduction=sum/mean` → 输出为 0 维标量(`SetDimNum(0)`);
- 输出 dtype = `input` dtype(`InferDataType`)。
- `input` 与 `target` **shape 必须相同、dtype 必须相同**(tiling 硬校验);kernel 不做广播(广播在 aclnn L2 层完成后才下发到本算子)。

## 3. 910B/910C 支持范围（ops-nn AscendC A2 实现权威）

> 910B = ascend910b,910C = ascend910_93(A2 家族两 config)。本节是客观基线,A5 对齐它。

### 3.1 原型(输入/输出/属性)

| 名称 | 角色 | dtype | shape/format |
|---|---|---|---|
| `input` | Input(x/self) | float16 / float / bfloat16 | ND,AutoContiguous |
| `target` | Input(y) | float16 / float / bfloat16(与 input 同) | ND,AutoContiguous |
| `output` | Output | 同 input dtype | none→同 input shape;sum/mean→标量 |
| `reduction` | Attr(OPTIONAL,String) | 取值 `none`/`sum`/`mean`,默认 `mean` | — |

> 依据 `mse_loss_v2_def.cpp`:op 级 I/O `{DT_FLOAT16, DT_FLOAT, DT_BF16}` × ND;`Attr("reduction").String("mean")`。

### 3.2 shape / dtype 约束

- `input.shape == target.shape`(严格非广播),`input.dtype == target.dtype`(tiling `CheckInputDtype` 硬校验,不一致 → `GRAPH_FAILED`)。
- dtype ∈ {float16, float32, bfloat16}(910b/910_93);**310p 无 bfloat16**(见 §3.4)。
- 维数:kernel 展平为 1D,对维数无内在限制;**aclnn L2 限制最多 8 维**(`aclnn_mse_loss.cpp` MAX_DIM_LEN=8)。1D/多维均支持。
- **空 tensor:不支持**——`totalLength==0` 时 tiling 直接返回 `GRAPH_FAILED`(空张量由 aclnn L2 短路处理:none 原样 / mean→NAN / sum→0,不进 kernel)。
- format:仅 ND。

### 3.3 通路（源码 + torch_npu 二进制逐条核实）

| 通路 | 910B/910C | 依据 |
|---|---|---|
| GE 图(geir) | ❌(不涉及) | 算子 README「调用说明」仅列 aclnn 调用一种方式,本算子是 `aclnnMseLoss` 的 **L0 内部实现**(`loss/mse_loss/op_api/mse_loss.cpp:27` `OP_TYPE_REGISTER` + `ADD_TO_LAUNCHER_LIST_AICORE`),不作为 GE 图节点对外暴露;GE 图中对应节点是 `MseLoss`(原型齐备)。正式包 `op_proto/inc` 与 `libopsproto.so` 中均无 `REG_OP(MSELossV2)`,A2/A3/310p 侧同样如此、行为一致。<br>⚠️ 此前本行填 ✅ 属误判:该结论取自**自建 custom vendor 包**——出包时 `tools/opbuild/op_build` 会从 `OpDef` 自动生成 `op_proto/inc/mse_loss_v2_proto.h`,而 built-in 打包只合并手写 `op_graph/*_proto*.h`(仓内 449 个有手写者 425 个进正式包原型头、61 个无手写者仅 10 个进),两条流程不等价。 |
| aclnn | ✅ | 复用 `loss/mse_loss` 的 `aclnnMseLoss`:`mse_loss.cpp:27` `OP_TYPE_REGISTER(MSELossV2)`,L77-81 当 `socVersion∈{910b,910_93,310p}` 且 `self.shape==target.shape` 且 ND/NCL 时 dispatch 到 `MSELossV2`,否则回退 MseLoss V1 |
| torch 单算子 | ✅ | `torch.nn.functional.mse_loss` / `torch.nn.MSELoss`:`libtorch_npu.so` 引用 `aclnnMseLoss` ×6(strings 二进制判定)→ NPU 侧经 aclnnMseLoss 到达 MSELossV2(shape 相同时) |
| torch 图 | ❌(不涉及) | 本算子不作为 GE 图节点对外暴露(见上),故 torch 图模式不经本算子;该场景由同族 `MseLoss` 承接 |
| tf | ❌ | 无 tf_plugin(`framework/` 不存在) |
| onnx | ❌ | 无 |
| caffe | ❌ | 无 |

### 3.4 产品

| 产品(SoC) | 支持 | dtype | 依据 |
|---|---|---|---|
| Atlas A2 训练系列(ascend910b) | ✅ | fp16/fp32/bf16 | def AddConfig + 910b binary.json(3 bin) |
| Atlas A3(ascend910_93) | ✅ | fp16/fp32/bf16 | def AddConfig + 910_93 binary.json(与 910b 逐字节相同) |
| Atlas 推理系列(ascend310p) | ✅ | fp16/fp32(**无 bf16**) | config_310p 只列 fp16/fp32 |

## 4. 本次需求目标架构

纯 A5:**Ascend950 / DAV_3510 / arch35**,regbase 实现(高层 AscendC 向量 API,后端自动 lower 成 regbase;非手写裸 VF),不照抄 A2 arch22 实现。**A5 vs A2 差异必 soc 隔离,不碰 A2 功能/原型**(红线 R2):def 仅追加 `AddConfig("ascend950")`;A2 tiling 整体挪进 `op_host/arch22/`(内容不变),A5 tiling 独立于 `op_host/arch35/`;A2 内核根文件不动,A5 内核独立于 `op_kernel/arch35/`。kernel/tiling/双缓冲分发属**实现细节**,见 02 设计。

## 5. 新增范围

支持面(dtype/shape/attr/reduction/GE·aclnn·torch 通路)**全对齐 910B/910C(§3),无新增对外能力**。移植性质的变化只有:

- 🆕【A5】**Ascend950(A5)产品的 arch35 实现**:A2 仅有 910b/910_93/310p 的 AscendC 实现,本次新增 ascend950 的 regbase 内核 + tiling + def config,使 MSELossV2 支持面覆盖到 A5 产品。这是"支持面对齐 A2、扩展到新产品",非新增算子能力。
- 🆕【A5】**共享 aclnn soc 门禁扩展到 ascend950**:`loss/mse_loss/op_api/mse_loss.cpp` 的 socVersion 判据当前只放 910b/910_93/310p;A5 追加 `ascend950` 分支(仅影响 950 的 dispatch,910b/910_93/310p 行为逐字不变),使 aclnn/torch/GE 通路在 950 上路由到本算子。属纯 A5 使能追加,不改 A2 逻辑。

> 实现细节(arch35 内核/tiling/CMake 接线)见 02 设计,不在本节。

## 6. 附录

### 6.1【A2】空 tensor 不支持(对齐)

`totalLength==0`(任一维为 0)→ A2 tiling `CoreSplit` 即 `OP_LOGE` 返回失败;空张量在 aclnn L2 层短路(none 原样 / mean→NAN / sum→0),不进 kernel。A5 保持同契约:arch35 tiling 对 `totalIdx==0` 返回 `GRAPH_FAILED`,kernel 不处理空输入。

### 6.2【A2】输入输出约束

- `input`/`target` 严格同 shape、同 dtype(非广播);输出 dtype = input dtype。
- bf16 仅 910b/910_93 支持,310p 不支持(与 A5 无关,A5 对齐 910b 全 dtype)。
- 低精度(fp16/bf16):内部提升 fp32 计算平方差与归约累加(golden torch 亦在 fp32 累加),输出再 Cast 回原 dtype(round-to-nearest-even)。

### 6.3【A2】NaN/Inf

无特判,靠 `Sub/Mul/ReduceSum` 自然传播,与 torch 语义一致(验证时用 torch golden 校验一致性,而非假设)。

### 6.4【A5】确定性

`sum`/`mean` 归约走两阶段确定性归约:各核 fp32 partial 写独立 32B workspace 槽 → `SyncAll()` → block0 按固定核序标量累加 → 写标量。**无 atomic add**,结果 bitwise 可复现 → **默认确定性实现**(与 op_api_list 现有 `aclnnMseLoss` 条目"默认确定性实现"一致)。

### 6.5【A5】待确认项

- config/ascend950/mse_loss_v2_binary.json 的 bin 组合(fp16/fp32/bf16 × reduction=mean 代表)照 910b 结构手写,出包后须验证 950 binary 正确生成(freshness)。
- ~~aclnn soc 门禁扩展(§5)是否需同步 GE 图侧的 soc 支持声明~~ —— 已确认不涉及:本算子不对外暴露 GE 图通路。
