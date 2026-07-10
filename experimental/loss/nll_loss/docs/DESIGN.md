# NLLLoss 方案设计（ascend910b / DAV_2201 / Ascend C MemBase）

## 0. 结论摘要
- 归约范式：gather（按 target 索引取 x[n,t]、weight[t]）+ 逐样本 reduce（sum/mean）或逐样本落盘（none）。
- 芯片：仅 ascend910b（AddConfig("ascend910b")，arch 2201）。**不复用** arch35 SIMT kernel。
- 结构对标：`experimental/loss/l2_loss`（experimental 910b 归约模板：多核切分 + DataCopyPad + ReduceSum + 跨核 atomic-add）
  与 `activation/swi_glu`（op_host/config/ascend910b 布局），接口/错误码/op_api 对标已提升 `loss/nll_loss`。

## 1. 接口契约（op_kernel 实际所见，来自 aclnn 归一化——见 REQUIREMENTS §4）
- x: GM，2D [N, C]，dtype ∈ {FLOAT, BF16}（DTYPE_X 宏区分；FP16 已由 aclnn 上行为 FLOAT）。
- target: GM，1D [N]，dtype ∈ {INT32, INT64}（DTYPE_TARGET 宏区分）。
- weight: GM，1D [C]，dtype 同 x；`isWeightPresent` 由 tiling 传入（缺省视作全 1）。
- 属性：reduction ∈ {0=none,1=mean,2=sum}，ignore_index（int64）。
- 输出：y（none→[N]，否则 scalar），total_weight（scalar）。

## 2. op_host
### 2.1 def（nll_loss_def.cpp）
- 移植已提升 def：Input x/target/weight(OPTIONAL)，Output y/total_weight，Attr reduction/ignore_index。
- dtype 表同已提升（selfDataType {FLOAT,BF16,FLOAT16}×3、targetDataType {INT32,INT64,UINT8}）。
- **仅** `AICore().AddConfig("ascend910b", cfg)`（cfg 打开 DynamicCompileStatic/Rank/Shape），删除 arch35/ascend950。
- OpType 首选 `NLLLoss`；若注册冲突改 `NLLLossV2`（记 LOG）。

### 2.2 infershape（nll_loss_infershape.cpp）
- 移植已提升 InferShapeForNLLLoss + InferDtypeForNLLLoss（y shape 规则：none 且 2D→[N]，否则 scalar；total_weight scalar；y dtype = x dtype）。

### 2.3 tiling（nll_loss_tiling.cpp + op_kernel/nll_loss_tiling_data.h + _tiling_key.h）
- 参照 l2_loss_tiling.cpp 骨架：GetPlatformInfo（UB/coreNum）、GetWorkspaceSize（sys ws + 16MB）、SetBlockDim、SetTilingKey。
- **切分维度 = N（样本数）**，非 C。每核处理一段样本 [nStart, nEnd)。
- TilingData 字段（建议）：N, C, ignoreIndex(int64), reduction(uint32), isWeightPresent(uint32),
  coreNum, bigCoreSampleNum, smallCoreSampleNum, tailCoreNum, tileSampleNum（每 tile 样本数）, 及 tail 相关。
- TilingKey：schMode 编码 单核(0)/多核(1)；reduction 建议放 TilingData 字段在 kernel 内 `if constexpr`/运行期分支
  （迭代一先运行期分支；如需可提升为 tiling key 三态×core 两态）。
- weight 缺省：def 里 weight OPTIONAL；tiling 用 `context->GetOptionalInputShape/Desc` 判空置 isWeightPresent。

## 3. op_kernel（nll_loss.cpp 顶层 + nll_loss.h 实现类）
### 3.1 kernel 入口（nll_loss.cpp）
```
template <uint32_t schMode>
__global__ __aicore__ void nll_loss(GM_ADDR x, GM_ADDR target, GM_ADDR weight,
                                    GM_ADDR y, GM_ADDR totalWeight, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(NLLLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(NLLLossTilingData, tilingData, tiling);
    NsNLLLoss::NLLLoss<DTYPE_X, DTYPE_TARGET, schMode> op;
    op.Init(x, target, weight, y, totalWeight, workspace, &tilingData);
    op.Process();
}
```
### 3.2 算法（NsNLLLoss::NLLLoss<T, TIdx, schMode>）
1. Init：按 blockIdx 计算本核样本区间 [nStart,nEnd)；preload weight[0:C] 到 UB（若 isWeightPresent，DataCopyPad，Cast→float 若 T!=float）；
   多核 sum/mean 时 InitGlobalMemory(workGm) 清零 + SyncAll（同 l2_loss，为 total 与 lossSum 各留 1 个 float slot）。
2. 逐 tile 取 target（DataCopyPad target[nStart+off : ...] 到 UB，Cast/Reinterpret 到 int32）。
3. 逐样本 n：
   - t = targetLocal.GetValue(i)（UB 标量读）。
   - if (t == ignoreIndex) → loss_n=0, w_n=0。
   - else: w_n = isWeightPresent ? weightUB.GetValue(t)(float) : 1.0f；
           xval = 取 x[n*C + t]（**gather**，见 §3.3）；loss_n = -w_n * xval。
   - reduction=none → 写 yLocal[i]=loss_n（float，最后 Cast→T，DataCopyPad 落 yGm 段）。
   - reduction=sum/mean → lossSum += loss_n；twSum += w_n。
4. 收尾：
   - none：各核直接把自己那段 y 落盘（无需跨核归约）；total_weight 可选写（aclnn 对 none 不取用）。
   - sum：跨核 atomic-add lossSum→workGm[0]、twSum→workGm[1]；block0 写 y=Σloss、total_weight=Σtw（Cast→T，DataCopyPad）。
   - mean：同 sum 求 Σloss、Σtw；block0 计算 y = (Σtw==0)?0:Σloss/Σtw；total_weight=Σtw。

### 3.3 gather x[n, t]（关键，留给 developer 结合 API 取证 /ascendc-api-best-practices）
- 基线（correctness-first）：`xval = xGm.GetValue((int64)n * C + t)`（GM 标量读，天然免对齐；weight/target 已在 UB）。
- 若 GM 标量读性能/可用性受限：改 DataCopyPad 单元素（含 32B 起址对齐处理）或 Gather 类内建。
- ignore 掩码在标量分支内处理，避免越界（t 仅在非 ignore 时用于寻址）。

### 3.4 精度
- 累加一律用 float（half/bf16 输入先 Cast→float 计算，输出再 Cast→T，RoundMode 与 l2_loss 一致）。

## 4. op_api（GT2 硬门禁，移植已提升实现）
- `op_api/aclnn_nll_loss.{cpp,h}`（L2 两段式 aclnnNLLLossGetWorkspaceSize/aclnnNLLLoss）+ `op_api/nll_loss.{cpp,h}`（L0 NLLLoss）。
- 直接移植已提升 `loss/nll_loss/op_api/*`（已 arch-aware，DAV_2201 分支齐全）。若 OpType 改名 → 符号/注册同步改 `aclnnNLLLossV2` + `OP_TYPE_REGISTER(NLLLossV2)`。
- op_graph/nll_loss_proto.h（移植）。tests/ut/op_api/test_aclnn_nll_loss.cpp（dtype/错误码矩阵，仅校验 GetWorkspaceSize）。

## 5. 文件树
```
experimental/loss/nll_loss/
  CMakeLists.txt
  op_host/{nll_loss_def.cpp, nll_loss_infershape.cpp, nll_loss_tiling.cpp, CMakeLists.txt?}
  op_host/config/ascend910b/nll_loss_binary.json（如需，参照 swi_glu）
  op_kernel/{nll_loss.cpp, nll_loss.h, nll_loss_tiling_data.h, nll_loss_tiling_key.h, CMakeLists.txt}
  op_api/{aclnn_nll_loss.cpp, aclnn_nll_loss.h, nll_loss.cpp, nll_loss.h}
  op_graph/{nll_loss_proto.h, CMakeLists.txt, fusion_pass/.gitkeep}
  tests/ut/op_api/{test_aclnn_nll_loss.cpp, CMakeLists.txt} + tests/ut/op_host/...
  docs/, examples/, README.md
```
（op_host/op_kernel/op_graph/CMakeLists 的具体写法以 l2_loss + elu(带 op_api 的 experimental) + swi_glu 为准。）

## 6. spec.yaml 一致性映射
- dtype 矩阵 → REQUIREMENTS §4；shape 规则 → §2/infershape；tolerance → §6；boundary（ignore 全命中、total_weight=0、weight 缺省、x=[C]）→ §3/§8。
（本仓无 ops-spec-gen 校验基座，spec 以 REQUIREMENTS/DESIGN 文本契约替代，见 LOG「流程说明」。）
