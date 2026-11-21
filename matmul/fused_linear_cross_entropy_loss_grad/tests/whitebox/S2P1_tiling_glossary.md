# S2P1 Tiling Glossary — fused_linear_cross_entropy_loss_grad（A5 / DAV_3510）

> Task A Step 1 产物。配合 `S2P1_route_dispatch_model.md` 消费。

## variables

| 变量（tiling 源码名） | 来源表达式 | 类别 | 进入 case_values | 参与或控制的 tiling 侧路径条件 |
|---|---|---|---|---|
| `memSave` | `const bool memSave = (softmaxTensor == nullptr)`（arch35 tiling:165-166） | case value representative | 是 | 模式判定：memSave → F4a fwd/stripe/wave tiling 子分支；!memSave → F4b fwd/stripe 置 0 子分支；并决定 TilingKey MODE 位与 kernel 主线路径 |
| `inDtype` | `context->GetInputTensor(FLCEG_INPUT_IDX)->GetDataType()`（arch35 tiling:169） | case value representative | 是 | dtype 防御分支（:171-178）；TilingKey T_IN 位（:188） |
| `idxDtype` | `context->GetInputTensor(FLCEG_TARGET_IDX)->GetDataType()`（arch35 tiling:170） | case value representative | 是 | dtype 防御分支（:171-178）；TilingKey T_IDX 位（:187） |
| `bt` | `inputShape.GetDim(0)`（arch35 tiling:160） | case value representative | 是 | 短路分支 `bt==0 ∥ h==0`（:202）；GEMM dgrad M / wgrad K / fwd 语义行维 |
| `h` | `inputShape.GetDim(1)`（arch35 tiling:161） | case value representative | 是 | 短路分支（:202）；GEMM N 面 |
| `softmaxTensor` | `context->GetOptionalInputTensor(FLCEG_SOFTMAX_IDX)`（arch35 tiling:165） | equivalent variable | 否（memSave 的来源） | `memSave ⇔ softmaxTensor == nullptr` |
| `idxTplV` | `(idxDtype==DT_INT32) ? FLCEG_T_IDX_INT32 : FLCEG_T_IDX_INT64`（arch35 tiling:187） | derived route variable | 否 | TilingKey bit0 |
| `inTplV` | `(inDtype==DT_BF16) ? FLCEG_T_IN_BF16 : FLCEG_T_IN_FP16`（arch35 tiling:188） | derived route variable | 否 | TilingKey bit1 |
| `modeTplV` | `memSave ? FLCEG_MODE_MEM_SAVE : FLCEG_MODE_HIGH_PERF`（arch35 tiling:189） | derived route variable | 否 | TilingKey bit2 |
| `tilingKey` | `modeTplV*4 + inTplV*2 + idxTplV`（arch35 tiling:198） | derived route variable | 否 | kernel ASCENDC_TPL 编译期模板选择（8 组合） |
| `arch35EntryResolved` | 弱符号解析状态（tiling.cpp:582-589） | platform context | 否 | P0 分发桩 A5 分支（ascend950 构建恒真） |
| `curNpuArch` | `GetCurNpuArch()`（tiling.cpp:590） | platform context | 否 | P0 分发桩 A5 分支（目标恒为 DAV_3510） |
| `aicNum / aivNum / blockDim` | `GetCoreNumAic()/GetCoreNumAiv()/min(aicNum,aivNum)`（arch35 tiling:182-184） | platform context | 否 | SetBlockDim；AIC=32/AIV=64/blockDim=32（MIX_AIC_1_2） |
| `ubByteSize` | `GetCoreMemSize(UB)`（ASCEND950 无预留 =253952B） | platform context | 否 | tiling data 推导阈值（本算子 arch35 tiling 未直接消费 UB 分支） |
| `v` | `weightShape.GetDim(0)`（arch35 tiling:162） | internal audit only | 否 | 不参与 route 分支；仅影响 GEMM K/N 面、cb、wsLogits 等 tiling data（op_api 层要求 v≥128，Step 5 构造约束） |
| `stripeRows / stripeCnt / stripeTailRows / waveCnt` | STRIPE_ROWS=128 常量与 bt 推导（arch35 tiling:272-276） | internal audit only | 否 | tiling data（memSave wave 编排），不参与 route 判断 |
| `rb / cb / vecRowCnt / vecColCnt / vecTileCnt` | VEC_BT_TILE=16 与 v/bt 推导（arch35 tiling:287-299） | internal audit only | 否 | tiling data |
| `wsUSize / wsLogitsSize` | bt*v*2 / memSave 时 2*128*v*4，32B 对齐（arch35 tiling:302-304） | internal audit only | 否 | workspace 大小，不参与 route 判断 |

## route_shape_constraints

| # | 场景判别条件 | 输入构造所需约束 | output/optional output 规则 | dtype 约束 | Step 5 消费方式 |
|---|---|---|---|---|---|
| RC1 | 任意 route case（公共约束） | input [bt, h]；weight [v, h]；grad [bt]（FP32）；targetMask [ceil(bt/8)]（uint8 位图 LSB-first，spec.yaml dtype_set=[uint8]；BOOL 为 def.cpp 注册残留、spec 域外）；maskedTarget [bt]；v ≥ 128（softmax 提供时 aclnn 强制，docs 无条件）；softmax（提供时）[bt, v] | inputGradOut [bt, h] REQUIRED；weightGradOut [v, h] REQUIRED；两输出 dtype 与 input 同（T_IN 面） | grad/logits_max/sum_expLogits/softmax 恒 FP32；input/weight ∈ {fp16,bf16} 同 dtype；idxDtype ∈ {int64,int32}（maskedTarget）；targetMask uint8 | Step 5 按本表构造完整输入实例；bt/h 从 case_values，v 从网络配置采样 |
| RC2 | memSave=false（highPerf，softmax 提供） | softmax [bt, v] 必须提供（非空指针）；logitsMax/sumExp 可缺省（接口层 OPTIONAL，组合合法性由 op_api 拦截 161001） | 同 RC1 | softmax dtype 与 input 同（T_IN 面） | Step 5 构造 softmax tensor 并传入 → 触发 KEY 的 MODE=0 组合 |
| RC3 | memSave=true（memSave，softmax 缺省） | softmax 传 nullptr；logitsMax [bt]、sumExp [bt] 必须提供（FP32，aclnn 161001 拦截缺省组合） | 同 RC1 | logitsMax/sumExp 恒 FP32（def.cpp/aclnn） | Step 5 省略 softmax、提供 logitsMax/sumExp → 触发 MODE=1 组合 |
| RC4 | bt==0（短路，bt 边界值 0） | 全部输入第 0 维为 0：input [0,h]、grad [0]、targetMask [0] 或 [0]、maskedTarget [0]、softmax [0,v] 或缺省、logitsMax [0]、sumExp [0]；weight [v,h] 正常非空（v≥128）。注：aclnn 层 input 为空即走 host Fill 清零短路（aclnn cpp:299-319），kernel 不发射 | inputGradOut [0,h] 空；weightGradOut [v,h] 为对 0 行求和 → 全 0（host Fill 路径；kernel AIV 清零路径为源码在位路径） | 同 RC1 | Step 5 空 tensor 构造（第 0 维=0），weight 仍需正常 buffer |
| RC5 | h==0（短路，h 边界值 0） | input [bt,0]、weight [v,0]、grad [bt,v]（v≥128）、targetMask [bt]、maskedTarget [bt] | inputGradOut [bt,0] 空；weightGradOut [v,0] 空；kernel 直接 return（两输出均无元素） | 同 RC1 | Step 5 第 1 维=0 构造 |
| RC6 | 主线（bt≥1 && h≥1） | bt/h 在网络 shape 域内（常见 bt 1~8192、h 256~16384）；全量输入元素总字节 < 1GiB | 正常计算 | 同 RC1 | Step 5 以 low_configs 网络配置与随机 shape 组合 |
| RC7 | T_IDX 维度（maskedTarget dtype） | maskedTarget 可用 int64 或 int32 构造 | 无 | idxDtype ∈ {int64,int32}；kernel 侧统一 LocalTensor<TIdx> + static_cast<int64_t>，两 dtype 共用后续代码（flceg_tiling_key.h:23-25） | Step 5 对 maskedTarget 独立采样两种 dtype |

> 注：RC1/RC2/RC3 中 logitsMax/sumExp/targetMask 的精确形状与 dtype 以 Task B `S2P1_operator_model.json`（def.cpp + aclnn 权威）为准；本表仅绑定 route 场景到 Step 5 输入构造的映射关系。
