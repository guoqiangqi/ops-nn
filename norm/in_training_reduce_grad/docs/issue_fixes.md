# INTrainingReduceGrad 问题修复详细文档

- 修复基线：`cann/ops-nn` fork `JasonZhang88/ops-nn` `reduceGrad` 分支（HEAD `27b157996`，rebase 上游 `43440d3dc`）
- 验证环境：Ascend950PR、TTK v3.0.0（`f798a1d`）、CANN 9.3.0、三方端点 xpu_server（torch/CPU）
- 关联 Issue：[cann/ops-nn#7370](https://gitcode.com/cann/ops-nn/issues/7370)（用户报告 GEIR 通路 2 例失败）
- 依据：多轮全量验证（静态检查 + ST 生成/评审/自验证 + 上板 TTK）发现的问题闭环；第十轮全量进行中（HEAD 基线复核）
- 提交链（rebase 后哈希）：`7bfbad107`（Host 双关口）、`f5fb768de`（结合次序重构+屏障）、`2c853648c`（精确开方）、`9536dd991`（先除后缩放）、`39df13c7b`（golden fp64）、`1b1eca2a1`（ascend350）、`80aa92067`（S1 清理）、`f26fb58c5`（注释修正）、`10427ee75`（NDDMA 值初始化）、`27b157996`（Div 合回 CoefVF）

---

## 一、P1 Host 推理双关口校验补齐

**提交**：`7bfbad107`、`978524da7`（InferShape 通道互一致 + UT 种子化）

### 问题 1.1 InferShape 校验缺失

**现象**：上游原始算子 InferShape 仅透传输出 shape，对 rank≠4、空维、x≠dy、通道张量形态错误、通道间不一致、声明输出冲突等非法输入一律放行，错误延迟到 Tiling 或执行期才以不明确方式失败。

**修复**（`op_host/in_training_reduce_grad_infershape.cpp`）：

```cpp
static ge::graphStatus InferShape4INTrainingReduceGrad(gert::InferShapeContext* context)
{
    ...
    // 未知秩 [-2] 早退透传（GEIR 动态描述符合法）
    if (IsUnknownRank(dyShape)) {
        *pdXShape = *dyShape;
        return ge::GRAPH_SUCCESS;
    }
    // rank=4 强制
    if (dyShape->GetDimNum() != RANK_4D || (!IsUnknownRank(xShape) && xShape->GetDimNum() != RANK_4D)) {
        OP_LOGE(context->GetNodeName(),
                "INTrainingReduceGrad only supports 4D (NCHW/NHWC) inputs, dy rank=%zu, x rank=%zu.",
                dyShape->GetDimNum(), xShape->GetDimNum());
        return ge::GRAPH_FAILED;
    }
    // 空维（任一维为 0）拒绝
    if (HasZeroDim(dyShape) || (!IsUnknownRank(xShape) && HasZeroDim(xShape))) {
        OP_LOGE(context->GetNodeName(), "INTrainingReduceGrad does not support empty tensor (dim value 0).");
        return ge::GRAPH_FAILED;
    }
    // x == dy（未知维 -1 跳过逐维比较）
    if (!IsUnknownRank(xShape) && !KnownDimsEqual(xShape, dyShape)) {
        OP_LOGE(context->GetNodeName(), "x shape must be the same as dy shape.");
        return ge::GRAPH_FAILED;
    }
    // 通道张量 [N,C,1,1]/[N,1,1,C] 双模式匹配 + 五通道互一致性
    const gert::Shape* channelRefShape = nullptr;
    for (size_t i = 0; i < PARAM_NUM; ++i) {
        const gert::Shape* paramShape = context->GetInputShape(PARAM_INDEX_BEGIN + i);
        OP_CHECK_NULL_WITH_CONTEXT(context, paramShape);
        if (IsUnknownRank(paramShape)) {
            continue;
        }
        if (paramShape->GetDimNum() != RANK_4D || !MatchesChannelPattern(paramShape, dyShape) ||
            HasZeroDim(paramShape)) {
            OP_LOGE(context->GetNodeName(),
                    "Input %zu must be a 4D channel tensor of [N,C,1,1] (NCHW) or [N,1,1,C] (NHWC) matching dy.",
                    PARAM_INDEX_BEGIN + i);
            return ge::GRAPH_FAILED;
        }
        // 通道张量互一致性：各通道分别匹配某一模式但模式互不相同时，
        // 不存在使全部通道合法的单一张量形态，须在 Host 关口拒绝
        if (channelRefShape == nullptr) {
            channelRefShape = paramShape;
        } else if (!KnownDimsEqual(paramShape, channelRefShape)) {
            OP_LOGE(context->GetNodeName(),
                    "Channel tensors (variance/mean/res_gamma/res_beta/gamma) must share the same shape: input %zu "
                    ...);
            return ge::GRAPH_FAILED;
        }
    }
    ...
}
```

### 问题 1.2 InferDataType 校验缺失

**修复**（`op_graph/in_training_reduce_grad_graph_infer.cpp`）：

```cpp
static ge::graphStatus InferDataTypeForINTrainingReduceGrad(gert::InferDataTypeContext* context)
{
    ...
    // dy ∈ {fp16, fp32} 白名单
    OP_CHECK_IF(dyDataType != ge::DT_FLOAT16 && dyDataType != ge::DT_FLOAT,
                OP_LOGE(node, "Unsupported dy dtype: %d. Only DT_FLOAT16(%d) and DT_FLOAT(%d) are supported.", ...),
                return ge::GRAPH_FAILED);
    // x 同 dtype
    OP_CHECK_IF(context->GetInputDataType(1) != dyDataType,
                OP_LOGE(node, "x dtype (%d) != dy dtype (%d).", ...), return ge::GRAPH_FAILED);
    // 五通道张量恒 fp32
    for (size_t i = 2; i < 7; ++i) {
        OP_CHECK_IF(context->GetInputDataType(i) != ge::DT_FLOAT,
                    OP_LOGE(node, "Input %zu dtype (%d) must be DT_FLOAT(%d).", i, ...),
                    return ge::GRAPH_FAILED);
    }
    // 声明输出 dtype 一致性
    OP_CHECK_IF(declaredOutDataType != ge::DT_UNDEFINED && declaredOutDataType != dyDataType, ...,
                return ge::GRAPH_FAILED);
    if (context->SetOutputDataType(0, dyDataType) != ge::GRAPH_SUCCESS) { ... }
    return ge::GRAPH_SUCCESS;
}
```

**验证**：UT 新增跨模式通道变异 REJECT、`[-2]` 未知秩透传、零维/输出 shape/通道不匹配 REJECT 共 12 类用例；板级 L2 负例 63/63 在 Host/Tiling 双关口受控拒绝。

---

## 二、P1 Tiling 校验补齐

**提交**：`7bfbad107`

### 问题 2.1 GetComputeNodeInfo 未判空

同文件其余指针均判空，唯此处缺失：

```cpp
auto computeNodeInfo = ctx_->GetComputeNodeInfo();
OP_CHECK_NULL_WITH_CONTEXT(ctx_, computeNodeInfo);   // 新增
```

### 问题 2.2 ValidateShape 空维与输出 shape 校验

```cpp
ge::graphStatus ValidateShape()
{
    auto& dy = rawInputShapes_[0];
    ...
    if (dyRank != RANK_4) {
        OP_LOGE(ctx_->GetNodeName(), "rank(dy)=%ld, only rank=4 (NCHW/NHWC) is supported", dyRank);
        return ge::GRAPH_FAILED;
    }
    // 空 Tensor：任一维为 0（README 声明不支持）
    for (int64_t d = 0; d < dyRank; d++) {
        if (dy[d] == 0) {
            OP_LOGE(ctx_->GetNodeName(), "invalid dim value 0: dy dim[%ld]=0 (empty tensor is not supported)", d);
            return ge::GRAPH_FAILED;
        }
    }
    if (dy != x) {
        OP_LOGE(ctx_->GetNodeName(), "dy shape != x shape");
        return ge::GRAPH_FAILED;
    }
    // 五通道张量 shape 一致 + NCHW/NHWC 模式 H/W=1 校验
    for (int i = 2; i < MAX_INPUT_SLOTS; i++) {
        if (rawInputShapes_[i] != varShape) {
            OP_LOGE(ctx_->GetNodeName(), "Input %d shape != variance shape", i);
            return ge::GRAPH_FAILED;
        }
    }
    ...
}
```

**验证**：板级 spec 边界集 4 例空 Tensor（N0/C0/H0/W0）与 4 例 shape 不一致全部被 Tiling 关口以明确消息拒绝（`EZ9999→E19999→E90003` 错误码链）。

---

## 三、P1 Kernel 数值精度（极值/次正规族，3 项）

三个缺陷同属**极值/次正规数值族**（P1），修改点相互衔接，先给出整体计算流程对照，再逐项展开。

### 3.0 修改前后计算流程对照

**修改前（上游原版）——逐通道 multiplier 预生成 + 乘法消费**：

```
每 tile 流程：
Phase A（通道标量预计算）
  S1  : variance →B0; data_sqrt = sqrt(variance + eps)         [MTE2 + Adds + Sqrt(INTRINSIC ~2ULP)]
  S2  : res_gamma →B5; scale_inv = res_gamma × (1/num) →B2     [MTE2 + Muls]
  S3  : multiplier = −scale_inv / data_sqrt →B1                 [Div + Muls(−1)]  ◄── 3.1 次正规风险点
  S4  : mean →B3
  S5  : res_beta →B5; offset = res_beta × (−1/num) →B4         [MTE2 + Muls]
  S6  : gamma →B5 →B2
Phase B（全量元素计算）
  S10 : x →B0; diff = x − mean →B0                             [Sub]
  S11 : dy →B3
  S12 : coef = dy + multiplier × diff + offset                  [CoefVF：Mul + Add + Add]  ◄── 消费点
  S13 : pd_x = (coef × gamma) / data_sqrt                       [Mul + Div]
```

**修改后（最终版）——全量元素结合、乘积先行、先除后缩放**：

```
每 tile 流程：
Phase A（通道标量预计算）
  S2  : mean →B3                                                [MTE2]
  S3  : res_beta →B5; offset = res_beta × (−1/num) →B4          [MTE2 + Muls]
  S4  : gamma →B5 →B2                                           [MTE2 + Copy]
Phase B（全量元素计算）
  S10 : x →B0（fp16 经 B5 Cast）; diff = x − mean →B0            [Sub]
  S11 : dy →B3（fp16 经 B5 Cast）
  S11b: res_gamma →B5（NEED_CAST 路径补 V_MTE2 屏障，问题 4）     [MTE2]
  S11c: prod = res_gamma × diff →B1                             [Mul]                ◄── 3.1 修改点
  S11d: variance →B5; data_sqrt = sqrt(var + eps)               [MTE2 + Adds + Sqrt(0ULP)]  ◄── 3.2 修改点
  S12 : coef = (prod/ds × (−1/num)) + dy + offset →B1            [CoefVF：Div+Muls+Add+Add（VF 链内，27b157996 合并）]  ◄── 3.3 修改点
  S13a: pd_x = coef × gamma →B0                                 [Mul]
  S13d: pd_x = pd_x / data_sqrt →B0                             [Div]
  S14 : CopyOut
```

**数学等价性**：代数上两种流程计算同一实数表达式

```
旧：coef = dy + (−res_gamma/(num·data_sqrt)) · diff + offset
新：coef = dy + ((res_gamma · diff)/data_sqrt) · (−1/num) + offset
```

实数域恒等；**浮点行为完全不同**——旧路径的中间量 `multiplier` 先行落入次正规区（3.1），新路径的乘积/商全程保持正规；开方精度（3.2）与缩放次序（3.3）的差异同理由此放大或消除。流程级变化另有：S1 的 data_sqrt 预计算移至 S11d（贴近消费点，B5 复用）、`CoefVF` 由 3 级乘加链简化为加法链（每 tile 消除一次 multiplier 的 `Div+Muls` 预计算）、S12 除法与缩放最终合入 VF 链（消除 0ULP 实验遗留的 B0 全量往返，见 3.3 后续闭环）。

### 问题 3.1 次正规逐通道 multiplier 被 FTZ 冲零 → NaN

**提交**：`f5fb768de`（结合次序重构与 V_MTE2 屏障，golden 次序同步）

**现象**：9 例 NaN/Inf mismatch（三模式一致），极值构造下输出 NaN 而数学真值为 ±inf。

**修改前代码**（上游原版，逐通道预生成 multiplier）：

```cpp
// S1: variance -> B0, data_sqrt = sqrt(variance + eps)
CopyInBrc(coord, IN_VAR, B0, aISeg);
... Adds/Sqrt ...

// S2: res_gamma -> B5 (temp), scale_inv = res_gamma / num -> B2
CopyInBrc(coord, IN_RES_GAMMA, B5, aISeg);
AscendC::Muls(buf_[B2].Get<float>(), buf_[B5].Get<float>(), numRec, count);

// S3: multiplier = -scale_inv / data_sqrt -> B1
AscendC::Div(buf_[B1].Get<float>(), buf_[B2].Get<float>(), buf_[B0].Get<float>(), count);
AscendC::Muls(buf_[B1].Get<float>(), buf_[B1].Get<float>(), negOne, count);
...
// 消费点（CoefVF）：coef = dy + multiplier * diff + neg_res_beta_num
```

**失效机理（逐步数值演算）**：

1. `multiplier = -res_gamma / (num × data_sqrt)`——res_gamma 极小时（如 res_gamma ~1e-42、num×ds ~O(10²)），multiplier ≈ 1e-44~1e-40，**落入次正规区**（|x| < FLT_MIN = 1.1754944e-38）；
2. 次正规区的乘法/除法结果被设备 **FTZ（Flush-To-Zero）** 冲为 ±0，符号丢失：`multiplier = ±0`；
3. 极值用例中 `diff = x − mean` 可达 **±inf**（fp32 溢出）；
4. `multiplier × diff = 0 × ±inf = NaN`（数学上应 ±inf）；
5. `coef = dy + NaN + addend = NaN` → NaN 向 pd_x 全量传播。

**修改后代码**（删除 multiplier 预生成，全量元素结合——乘积先行）：

```cpp
// S11b: res_gamma -> B5（逐通道广播，NEED_CAST 路径补 V_MTE2 屏障，见问题 4）
CopyInBrc(coord, IN_RES_GAMMA, B5, aISeg);

// S11c: prod = res_gamma * diff -> B1（替换 S2+S3 的 multiplier 预生成）
AscendC::Mul(buf_[B1].Get<float>(), buf_[B5].Get<float>(), buf_[B0].Get<float>(), count);

// S12: tds = (prod / data_sqrt) * (-numRec) -> B0（先除后缩放，见问题 3.3）
AscendC::Div(buf_[B0].Get<float>(), buf_[B1].Get<float>(), buf_[B5].Get<float>(), count);
AscendC::Muls(buf_[B0].Get<float>(), buf_[B0].Get<float>(), negNumRec, count);

// S12b: coef = tds + dy + neg_res_beta_num -> B1（VF：Add+Add，乘法已前移至 S11c）
```

**修复的数值原理**：`res_gamma × diff` 先行——合法 fp32 输入 `|res_gamma| ≥ FLT_MIN`，diff 无论有限（任意量级）或 ±inf，乘积落在：

- `≥ FLT_MIN × |diff|`（正规区，diff 有限时）；
- 或 ±inf（diff 溢出时，合法传递）；
- 或精确 ±0（diff = 0 时，数学正确）。

**任何路径都不经次正规区**，后续除法/缩放（问题 3.3 的次序）同样保持中间量正规。附带收益：消除每 tile 一次 `Div+Muls` 的 multiplier 预生成计算；`CoefVF` 由 3 级乘加链简化为 2 级加法链。golden 的 ThirdPartyImpl 同步镜像新结合序（竞品语义对齐）。

### 问题 3.2 INTRINSIC 开方 ~2 ULP 近似（L0_023 根因之一）

**提交**：`2c853648c`

**现象**：极值场景 cross_check 比值超限（mare 12.8~27.7×）；非精确平方根输入上链路误差 3 ULP 而非 1 ULP。

**定位（隔离实验，唯一变量为 data_sqrt 可精确性）**：

| 实验 | data_sqrt | 实测 NPU 误差 vs 正确舍入 | 结论 |
|---|---|---|---|
| ATTR-E | ds=1.0（开方+除法均精确） | **1 ULP** | 乘加链为纯舍入基线 |
| ATTR-G | ds=1.5（开方精确、除法非平凡） | **1 ULP** | **硬件除法与正确舍入一致** |
| ATTR-F | ds≈1.118（开方非平凡） | **3 ULP** | **额外 2 ULP 全部来自 INTRINSIC 开方近似** |

**传播机理**：ds 的 2 ULP 误差 ε 经**两次除法**（`tds = prod/ds`、`pd_x = (coef×gamma)/ds`）传播——每次除法的商相对误差 ~ε，两次叠加 ~2ε；在极值场景（大值域 rmse、小值域 mare、max-float 灾难性消融 inf-vs-0）相对正确舍入参考（golden/third_party）放大为 cross_check 比值超限。

**修改点**（`op_kernel/arch35/in_training_reduce_grad.h`，1 处常量 + 2 处调用）：

```cpp
// 新增：正确舍入（0 ULP）开方配置
constexpr AscendC::SqrtConfig kPreciseSqrtConfig = {AscendC::SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};

// 修改点 1（S1，时序上后移为 S11d）：
- AscendC::Sqrt(buf_[B5].Get<float>(), buf_[B5].Get<float>(), count);
+ AscendC::Sqrt<float, kPreciseSqrtConfig>(buf_[B5].Get<float>(), buf_[B5].Get<float>(), count);

// 修改点 2（冗余副本，随问题 6 的 S1 死代码清理一并消失）：
- AscendC::Sqrt(buf_[B0].Get<float>(), buf_[B0].Get<float>(), count);
+ AscendC::Sqrt<float, kPreciseSqrtConfig>(buf_[B0].Get<float>(), buf_[B0].Get<float>(), count);
```

**`FTZ_FALSE` 的选择依据**（`f26fb58c5` 注释修正后表述）：保留开方结果中的次正规值（variance+eps 极小时 sqrt 结果为次正规），避免 golden fp64→工作精度窄回的次正规值被冲零而产生新分歧——若用 `PRECISION_0ULP_FTZ_TRUE`，该场景下会引入次正规冲零分歧。

**探索过并回退的方案**（记录供追溯）：

| 方案 | 结果 |
|---|---|
| `DivAlgo::PRECISION_0ULP` 补偿除法 | 牛顿序列在 ~e35 极大商下内部溢出；Const 特化编译重排补偿算术，cst 模式 24 万元素符号翻转——回退为原生 INTRINSIC 除法（ATTR-G 已证明其正确） |
| `-ffp-contract=off` 编译选项 | 破坏精确开方库的舍入校准，dyn 模式反而出现新分歧——回退 |

**验证**：ATTR-F 复测 3 ULP → **0 ULP**；L0_023 直接复跑多次 PASS。

### 问题 3.3 tds 先乘 −1/num 落入次正规区（L0_030）

**提交**：`9536dd991`（golden 次序同步）

**现象**：`res_gamma=FLT_MIN` 且 num 较大时，762/7650 元素输出 0，偏离真值最高 4.2e6（6 个数量级）。

**修改前代码**（`f5fb768de` 重构后的中间版——问题 3.1 已消除 multiplier，但缩放次序仍有缺陷）：

```cpp
// S11c: prod = res_gamma * diff -> B1
AscendC::Mul(buf_[B1].Get<float>(), buf_[B5].Get<float>(), buf_[B0].Get<float>(), count);
// S11c': t = prod * (-1/num) -> B1          ← 修改点：先乘缩放因子
AscendC::Muls(buf_[B1].Get<float>(), buf_[B1].Get<float>(), negNumRec, count);
// S12:  tds = t / data_sqrt -> B0
AscendC::Div(buf_[B0].Get<float>(), buf_[B1].Get<float>(), buf_[B5].Get<float>(), count);
```

**失效机理（L0_030 数值演算）**：

1. `res_gamma = FLT_MIN ≈ 1.1754944e-38`（fp32 最小正规数），`num = 85`（H×W）；
2. `prod = FLT_MIN × diff`——diff ~O(1) 时 prod ≈ 1.18e-38，处于正规区**下边缘**；
3. 旧序先乘：`t = prod × (−1/85) ≈ −1.38e-40` → **落入次正规区**（缩小 85 倍越过 FLT_MIN）；
4. 设备 FTZ：`t → ±0` → `tds = ±0 / ds = ±0`；
5. 该通道 coef 缺失 tds 项，762/7650 元素输出 0（真值最高 4.2e6）。

**修改后代码**（先除后缩放——除法先行把商抬回正常区；`27b157996` 起合入 CoefVF VF 链）：

```cpp
// S12: coef = (prod / data_sqrt) × (−numRec) + dy + neg_res_beta_num -> B1（VF 链内完成）
//     先除后缩放：prod*margin 正常区先除以 data_sqrt 再乘 -1/num，中间量
//     全程避开次正规区。若先乘 -1/num（旧序），res_gamma=FLT_MIN 且 num 较大时
//     t 落入次正规区被设备 FTZ 冲零，输出偏离真值达 6 个数量级（L0_030）。
//     先除以小 data_sqrt 还能把商抬回正常区，与 torch CPU 渐变下溢结果对齐。
//     Div 曾为 0ULP 除法实验移出 VF，实验回退后合回（省一次 B0 全量往返）；
//     Reg 级 INTRINSIC 除法与独立 AscendC::Div 同算法逐位一致。
uint16_t rep12 = AscendC::CeilDivision(count, VL_F32);
asc_vf_call<CoefVF<float>>((__ubuf__ float*)buf_[B1].Get<float>().GetPhyAddr(),
                           (__ubuf__ float*)buf_[B1].Get<float>().GetPhyAddr(),
                           (__ubuf__ float*)buf_[B5].Get<float>().GetPhyAddr(),
                           (__ubuf__ float*)buf_[B3].Get<float>().GetPhyAddr(),
                           (__ubuf__ float*)buf_[B4].Get<float>().GetPhyAddr(), negNumRec, count, VL_F32, rep12);
```

CoefVF 函数体（`27b157996` 版，链长 4 ≤ 7 非 Cast 可融合；dst 与 prodAddr 同缓冲逐 repeat 原位安全）：

```cpp
__simd_vf__ inline void CoefVF(__ubuf__ T* dstAddr, __ubuf__ T* prodAddr, __ubuf__ T* sqrtAddr, __ubuf__ T* dyAddr,
                               __ubuf__ T* addendAddr, T scale, uint32_t count, uint32_t oneRepeatSize,
                               uint16_t repeatTimes)
{
    ...
    AscendC::Reg::Div(tdsReg, prodReg, sqrtReg, mask);      // t = prod / data_sqrt（INTRINSIC）
    AscendC::Reg::Muls(tdsReg, tdsReg, scale, mask);        // tds = t × (−1/num)
    AscendC::Reg::Add(tmpReg, tdsReg, dyReg, mask);
    AscendC::Reg::Add(dstReg, tmpReg, addReg, mask);
    ...
}
```

**后续闭环（`27b157996`）**：`2c853648c` 为 0ULP 除法实验曾把 Div 移出 VF（Reg 级无精度配置入口），实验回退后该拆分仅剩每 tile 一次 B0 全量 UB 往返、无剩余收益——已合回 VF 链。验证：新旧二进制同 seed dump **逐位一致**（fp16/fp32 双例 MD5 相同）；spec31 23 PASS + 8 负向受控拒绝、Issue #7370 两例 PASS；性能 A/B（10 轮均值）净收益 ~1-2%（大 shape -0.1%~-2.3%）。

**修复的数值原理**：`data_sqrt = sqrt(variance+eps)`，中段 variance 下 `ds < 1`（如 variance ~1e-3 → ds ≈ 0.032）——`prod / ds` 把商**放大 ~30 倍**抬回安全区，再乘 −1/85 后仍高于次正规阈值；该次序与 torch CPU（x86 无 FTZ，次正规渐变下溢保留）结果对齐。golden 的 ThirdPartyImpl 同步镜像该次序。

**残余声明**：属结构性 fp32 表示墙——中段 variance 使 `tds ≈ 1e-40` 本身次正规时，任何结合序都无法完全规避（乘除先后只能改变是否越界，不能改变最终量级），残余场景已在问题分析报告归因为 FTZ 语义差异并给出上层回避条件。

**验证**：三处修复后 Kernel L1 520/520、GEIR L1 520/520 PASS；历史失败用例（L0_006/L0_023/L0_028/L0_030/L1_058/L1_344）全部复跑 PASS。

---

## 四、P1 V_MTE2 流水线数据竞态

**提交**：`f5fb768de`

**现象**：NEED_CAST（fp16）路径中 dy 的 Cast（V 管道读 B5）与 res_gamma 加载（MTE2 管道写 B5）无屏障隔离，存在通道数据竞态。

**修复**：

```cpp
// S11b: res_gamma -> B5 (per-channel broadcast).
// Barrier is required in the NEED_CAST path: the dy Cast above reads
// B5 on the V pipe while this load writes B5 on MTE2.
AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);   // V 侧先行完成
AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);  // MTE2 等待 V
CopyInBrc(coord, IN_RES_GAMMA, B5, aISeg);
```

**验证**：修复后确定性验证 Kernel/GEIR 双通路 53 用例 ×10 轮输出 MD5 全一致（零漂移），无间歇性数据错乱。

---

## 五、Issue #7370 用例专项（golden 假阳性族）

**提交**：`2c853648c`、`39df13c7b`（golden 真值链全程 fp64）

### 问题 5.1 L0_006：max-float 精确消融假象（结论反转：缺陷在参考实现）

**现象**：~1494 元素 golden=±0.0 而 NPU=∓inf。用例构造使 `offset = res_beta×(−1/num)` 与 `t/data_sqrt`（商 ~e35）在 fp32 下恰好完全抵消；旧 golden（fp32 链）得 ±0.0。

**根因反转**：golden 真值链升级 fp64 后证明该位置数学真值本为 **±inf**——旧 golden 的 ±0.0 是 fp32 精确消融的算术假象，NPU 输出更接近精确值。

**修复**（`tests/assets/golden.py`）：真值计算链全程 fp64：

```python
dy_t = torch.from_numpy(dy_np.astype(numpy.float64))
x_t = torch.from_numpy(x_np.astype(numpy.float64))
variance_t = _align_stat(variance_np, dy_t.ndim, torch.float64)
mean_t = _align_stat(mean_np, dy_t.ndim, torch.float64)
res_gamma_t = _align_stat(res_gamma_np, dy_t.ndim, torch.float64)
res_beta_t = _align_stat(res_beta_np, dy_t.ndim, torch.float64)
gamma_t = _align_stat(gamma_np, dy_t.ndim, torch.float64)
# 全链 fp64 计算后出口窄回输入 dtype，消除三类 fp32 假阳性：
#   1) 上溢级联：inf + (−inf) = NaN
#   2) 精确消融假象：fp32 恰好抵消得 ±0.0 而真值 ±inf
#   3) torch fp32 开方 ~20% 输入偏离正确舍入 1 ULP
```

### 问题 5.2 L0_023：双重开方精度缺陷

**现象**：mare 比值超限 12.8~27.7×。内核 INTRINSIC 开方 ~2 ULP（问题 3.2）叠加 golden 参考 torch fp32 开方偏差（与三方镜像共享同一偏差 → cross_check 分母趋零放大分歧）。

**修复**：内核侧见问题 3.2；golden 侧开方随 5.1 的 fp64 链一并修正（fp64 开方后窄回），ThirdPartyImpl 保持 torch fp32 自然精度（竞品语义）使 cross_check 分母恢复健康。

**验证**（当前 HEAD 复跑，GEIR 通路）：L0_006 **PASS**（与三方逐位一致，误差 0）；L0_023 **PASS**（mare=1.0 / mere=0.36 / rmse=1.0，阈值 10/2/2）。

---

## 六、Kernel 热路径冗余清理（本 PR 内重构残留）

**提交**：`80aa92067`

**问题**：问题 3.1 的 multiplier 重构删除后，Phase A 的 variance 预取（S1）失去唯一消费者——其写入 B0 的 data_sqrt 在 S10（x 搬入 B0）被覆盖，实际消费的 data_sqrt 由 S11d 提供。S1 成为每 tile 冗余执行一次 variance GM 搬运 + 一次 0ULP 开方的死代码。

**修复**：整块删除（`-8` 行）：

```cpp
// 删除前（Phase A）：
//  S1: variance -> B0, data_sqrt = sqrt(variance + eps)
//  CopyInBrc(coord, IN_VAR, B0, aISeg);          ← 死代码：B0 随即被 S10 的 x 搬运覆盖
//  ...Adds/Sqrt 0ULP 全量执行...
// Phase A 现仅保留 S2/S3/S4（mean/res_beta/gamma 通道预取），data_sqrt 统一由 S11d 提供
```

**验证**：新旧二进制 31 例对跑功能零回归；大 shape（数千 tile）消除每 tile 一次冗余搬运与补偿型开方。

---

## 七、ascend350 平台适配

**提交**：`1b1eca2a1`

ascend350 与 ascend950 同为 dav_3510 架构，共享 arch35 内核与 tiling：

```cmake
# CMakeLists.txt
set(SUPPORT_COMPUTE_UNIT "ascend950" "ascend350")
set(SUPPORT_TILING_DIR "arch35" "arch35")
add_all_modules_sources(... COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} ...)
add_kernel_sources(COMPUTE_UNITS ascend950 ascend350 AUTO_SYNC false OPTIONS "--cce-no-dcache-flush")
```

```cpp
// op_host/in_training_reduce_grad_def.cpp
this->AICore().AddConfig("ascend950", aicoreConfig);
this->AICore().AddConfig("ascend350", aicoreConfig);   // 复用同一 aicoreConfig
```

新增 `op_host/config/ascend350/in_training_reduce_grad_binary.json`（fp16/fp32 × NCHW/NHWC 4 组二进制配置）。

**验证**：双平台包构建通过（`--soc=ascend950/ascend350`）。

---

## 八、样例输入缓冲所有权（潜在 use-after-free 风险消除）

**提交**：`0b8e6fb2e`

**问题**：样例以 `Tensor(desc, (uint8_t*)pData, len)` 构造后立即 `delete[] pData`——依赖构造函数拷贝语义（实测为拷贝，但语义未在声明中显式承诺），存在跨版本演化为悬垂指针的风险。

**修复**（参照 in_training_update_grad / PR #12482 模式，`SetData` + deleter 显式所有权移交）：

```cpp
// examples/test_geir_in_training_reduce_grad.cpp
// Hand the buffer to the Tensor with a deleter: ownership transfers and the memory is
// released by the Tensor itself, so the lifetime never depends on constructor copy semantics.
input_tensor.SetTensorDesc(input_tensor_desc);
if (input_tensor.SetData(reinterpret_cast<uint8_t*>(pData), data_len,
                         [](uint8_t* p) { delete[] reinterpret_cast<float*>(p); }) != ge::GRAPH_SUCCESS) {
    delete[] pData;   // SetData 未取得所有权时手动释放
    printf("%s - ERROR - [XIR]: Set tensor data failed\n", GetTime().c_str());
    return FAILED;
}
```

**安全性论证**：`ge::Tensor` 持有 `shared_ptr<TensorImpl>`（tensor.h:222），`push_back` 拷贝共享所有权，deleter 仅末次析构触发一次（无双释放）；输入 vector 存活覆盖 RunGraph 全程（无 UAF）。三参 `SetData` 在 CANN 9.2.0-beta.1（tensor.h:174）与 9.3.0（:177）均声明。

**验证**：ASAN 真机运行——GE IR PASS、无 use-after-free、样例帧 0 泄漏（残余泄漏全部来自 GE 运行时内部 Python 解释器，与样例无关）。

---

## 九、UT 测试基建

**提交**：`ca01ca9ba`（op_graph 编入）、`978524da7`（种子化）

### 问题 9.1 InferDataType 用例空转

ophost UT 原不链接 op_graph 产物，`IMPL_OP(...).InferDataType` 注册缺失，用例空转（断言恒过）。修复：UT 构建编入 op_graph 注册链，README 补充 `--soc=ascend950` 必需说明（无该参数 arch35 tiling 用例不收集）。

### 问题 9.2 断言依赖未初始化内存

`SetOutputDataType` 种子化——faker 丢弃 dtype 参数致断言读取未初始化内存。

**验证**：UT 29/29（新增跨模式通道变异、`[-2]` 触达 Tiling 拒绝、零维、输出 shape、通道不匹配、InferDataType 拒绝等 12 类）。

---

## 十、格式合规与注释失实修正

**提交**：`a2431e982`（格式）、`f26fb58c5`（注释修正）

- clang-format 18（6 个 C++ 文件换行与注释重排）+ ruff format（golden.py 长行折叠），pre-commit 全钩子通过（除回退项：README 仅保留样例表述、proto.h 注释保持上游原文）；
- `f26fb58c5` 修正 3 处注释与代码不符：h:59/h:367 "precise div" → INTRINSIC div（除法实为默认 INTRINSIC，隔离实验证明与正确舍入一致）；h:50 FTZ_FALSE 理由更新（golden 升级 fp64 后原"与 golden 的 numpy/torch 语义一致"表述过时，改为次正规窄回一致性）。

---

## 十一、NDDMA 参数未初始化读（mSan initcheck，UB）

**提交**：`10427ee75`

**问题**：`MultiCopyParams`（kernel_struct_data_copy.h:129-132）为纯聚合、无 NSDMI：

```cpp
struct MultiCopyParams {
    MultiCopyLoopInfo<dim> loopInfo;
    T constantValue;          // 无默认成员初始化
};
```

内核声明 `MultiCopyParams` 数组后 Init 只写 `loopInfo`、从未写 `constantValue`；而三参 NDDMA 重载 `DataCopy(dst, src, params)`（kernel_operator_data_copy_intf_impl.h:1879-1883）**无条件**传值 `params.constantValue`（与 NdDmaConfig pad 是否设置无关）→ 确定性未初始化读（UB），mSan initcheck 报 `uninitialized read of size 4 on PRIVATE`。

**修复**（参照仓内范本 `bn_training_update.h:338` Init 置零 / `batch_norm3d_ra_full_reduce.h:233` 聚合初始化，取声明处值初始化）：

```cpp
// 值初始化消除未初始化读：MultiCopyParams 为纯聚合（constantValue 无 NSDMI），
// 三参 DataCopy 重载无条件读取 params.constantValue；本算子 pad 关闭时该值
// 不参与搬运语义，置零仅消除 UB（mSan initcheck）。
AscendC::MultiCopyParams<T, ND> nddmaParamsT_[2]{};
AscendC::MultiCopyParams<float, ND> nddmaParamsF_[5]{};
```

**语义**：pad 关闭时 constantValue 不参与搬运，置零无行为变化。**验证**：构建 + UT 29/29；板级 spec31 23 PASS + 8 负向受控拒绝（与全部历史基线一致）、Issue #7370 两例 PASS（cvfix_spec31 / cvfix_issue1020.csv）。

**范围外登记**：同仓 `bn3_d_training_reduce_grad` 存在同样未初始化模式；框架侧根治（struct 加 NSDMI 或按 config 条件传值）属 CANN 头文件修复。

---

## 十二、S12 Div 合回 CoefVF（0ULP 除法实验遗留闭环）

**提交**：`27b157996`

**问题**：`2c853648c` 为 0ULP 除法实验将除法移出 VF（Reg 级无精度配置入口），实验回退（牛顿 ~e35 溢出 + Const 特化重排）后该拆分仅剩每 tile 一次 B0 全量 UB 往返、无剩余收益。

**修复**：合回 CoefVF 链（`Reg::Div` + `Reg::Muls` 标量入链，链长 4 ≤ 7 非 Cast 可融合；dst 与 prodAddr 同缓冲逐 repeat 原位安全；先除后缩放与乘积先行次序不变，代码见 §3.3）。

**验证**：新旧二进制同 seed dump **逐位一致**（fp16/fp32 双例 MD5 相同）；spec31 23 PASS + 8 负向受控拒绝、Issue 两例 PASS；性能 A/B（10 轮均值）净收益 ~1-2%（大 shape -0.1%~-2.3%）。

---

## 附：验证总览（第十轮全量，最终基线 HEAD `27b157996`，2026-10-27 16:14~28 02:14）

| 通路 | 例数 | 第十轮结果（HEAD `27b157996`，全内核冷缓存新编译） |
|---|---:|---|
| Kernel L1 | 520 | **520/520 PASS（100%）** |
| GEIR L1 | 520 | **520/520 PASS（100%）** |
| Kernel L0（oom 插桩） | 53 | **53/53 PASS** |
| Kernel L1（oom 3 模式插桩） | 520 | 519/520（1 例 `geir_0130` rmse 比值阈值边缘，插桩组合下判据敏感波动，无插桩主通路同例 PASS） |
| spec 边界集 | 31 | 23 PASS + 8 负向受控拒绝（预期） |
| L2 负例（oom 插桩） | 63 | 63/63 受控拒绝（EZ9999→E19999→E90003 ×56 + E80001 ×14，零崩溃） |
| 确定性 Kernel ×10 轮 | 53 | **precision 53/53 + deterministic 53/53 PASS** |
| 确定性 GEIR ×10 轮 | 53 | **precision 53/53 + deterministic 53/53 PASS** |
| UT | 29 | 29/29 |
| Issue #7370 用例 | 2 | 2/2 PASS（Kernel dyn + GEIR cst 双通路） |
| 逐位一致性（VF 合并 A/B） | 2 | 新旧二进制同 seed dump MD5 相同 |

- 功能精度 **1612/1613**（唯一 1 例为插桩组合下 rmse 阈值边缘判例，属 cross_check 判据敏感波动，非算子缺陷）；负向 **71/71** 受控拒绝；确定性 **106 例次 ×10 轮** MD5 零漂移；oom 插桩 **636 例次** 零设备级异常
- 第九轮（`a2431e982` 功能等价基线）结果同口径全过，历史证据见 `full2b/full2/r9x` 系列
- 证据：`validation-runs/p1-attribution-20261020/`（r10x/vfmerge/cvfix/issue1020 系列 CSV 与日志）
