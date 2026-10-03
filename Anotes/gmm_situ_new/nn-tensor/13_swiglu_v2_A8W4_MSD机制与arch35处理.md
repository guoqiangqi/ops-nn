# grouped_matmul_swiglu_quant_v2 的 A8W4/MSD 机制与 arch35 处理方式（业务段1 最终依据）

> 回答：走 weight INT4→INT8 解包路线时 bias 不传入算子（bias 是 MSD 算法一部分）——`grouped_matmul_swiglu_quant_v2` 在 A8W4 场景 arch35 是怎么处理的？
> 结论先行：**swiglu_quant_v2 在 950/arch35 上没有 INT8×INT4 的 A8W4 路径**（MSD 拆位只存在于 910B/910_93；950 的"A8W4"是 MxA8W4 = FP8×FP4 伪量化）。**950 上 INT8×INT4 的正确先例是 ops 仓 `gmm/grouped_matmul` v5 的 S8S4 per-channel 路径**（`gmm_s8s4_perchannel_tensor_api.h`）——它就是业务段1 的完整模板：现成 `Int4WeightToInt8Preprocess` + Blaze fixpipe_quant + rowSum⊗offset 修正，且无 bias 输入。

## 1. swiglu_quant_v2 的双平台真相（一套 OpDef，两套实现）

| 平台 | 注册/入口 | 实现技术栈 | "A8W4" 的含义 |
| --- | --- | --- | --- |
| ascend910b / 910_93 | def.cpp:82-83；`grouped_matmul_swiglu_quant_v2.cpp`，tiling key=2 | AscendC `MatmulImpl` + 手写 pre/mid/post 三段流水 | **INT8 x × INT4 weight 的 MSD 拆位算法** |
| **ascend950 (arch35)** | def.cpp:335-336；`_apt.cpp` | cgmct 模板（pertoken/mxquant）或手写 VCV | **MxA8W4 = FP8_E4M3FN × FP4_E2M1 伪量化**（E8M0 scale）——**无 INT8×INT4 注册**（950 config 中 x INT8 只与 weight INT8 配对） |

950 三条路径（`_apt.cpp:24-42` 按 dtype 组合编译期分流）：
- `xScale==FLOAT` → `arch35/grouped_matmul_swiglu_quant_v2_pertoken_quant.h`（cgmct 两段式：段1 `BlockEpilogueDequantSwiglu` → S 落 GM；`SyncAll` 后段2 `BlockEpiloguePertokenQuant` 整行 absmax/127 → INT8+FLOAT）。**x/w 支持 INT8×INT8**（C1Type=int32）；
- `xScale==E8M0, FP8×FP8/FP4` → `mxquant.h`/`mxfp4_weight_nz.h`（`KernelGmmSwiGluMixOnlineDynamic` + `BlockEpilogueSwigluQuant`，MX 32 组量化）；
- `xScale==E8M0, FP8×FP4` → `weight_quant_basic_block/`（手写 VCV：AIV 在线 FP4→FP8 反量化写 L1 共享给 AIC，LoadData2DMx + Mmad MX 通路 + Fixpipe，CrossCore SYNC_MODE4 交叉流水）。

**启示**：swiglu_quant_v2 的 arch35 方案证明了两件事——① 950 上"激活+整行量化"的模板化结构（pertoken 两段式，即 11 号文档方案 K-2）；② 950 上吃 W4 权重的两种姿势：MX 硬件通路（FP4+E8M0）或 AIV 在线反量化（FP4→FP8 写 L1）。**但业务的 INT8×INT4 + uint64 deqScale 两者都不是**——正解在 §3。

## 2. MSD 算法数学：bias 为什么"不传入"（910B a8w4_msd 文件族）

### 2.1 拆位与还原（README.md:82-147）

```
拆位（pre 阶段，AIV）：X_high = floor(X/16)，X_low = (X & 0x0F) - 8   ⇒ X = 16·X_high + X_low + 8
                       x [M,K] INT8 → workspace 双行 [K 个 int4 high | K 个 int4 low]（reinterpret 成 (2M,K) int4）
矩阵乘（mid 阶段，AIC）：int4×int4 cube + FIXPIPE×uint64 deqScale（mm.SetQuantVector）→ fp16 (2M,N) workspace
还原（post 阶段，AIV）：C = (C_high×16 + C_low + weightAssistMatrix) ⊙ x_scale
```

### 2.2 bias 的去向：weightAssistMatrix（离线折算，必传）

数学本质：`X·W·s = 16·(X_h·W·s) + (X_l·W·s) + 8·s·Σ_k W`——最后一项（每列常数，**等价于 bias**）由**调用方离线预计算**并显式传入：

- `weightAssistMatrix_i = 8 × weightScale × Σ_k weight[:,k,:]`（per-channel；per-group 时按 K 组加权求和，README:105-114，明确"离线生成作为输入，并非算子内部完成"）；
- API 强约束：**A8W4 场景 weightAssistMatrix 必传（FLOAT [E,N] 或多 tensor [N]），bias/smoothScale 必须为空**（`op_api/gmm_dsq_base.h:108-112, 559-563`）；
- post 阶段 `MergeAuxiliaryMatrix` 加回（`a8w4_msd_post.h:157-167`），随后 `Muls(perTokenScale)` → SwiGLU → absmax/127 → INT8。

### 2.3 三段流水组织（pipeline.h，供参考）

单 kernel MIX_AIC_1_2，`pre(n+1) ‖ mid(n) ‖ post(n-1)` 软流水（workspace 双缓冲 + `SyncAll` 两级同步，pipeline.h:100-139）；M 超 workspace 容量时按 mLimit 分 loop。tiling：baseM=128/baseN=256/baseK=256 强制（base_tiling.cpp:354-365）。

### 2.4 两种 bias 替代机制对照（不可混用）

| 机制 | 公式 | 计算位置 | 依赖 | 适用 |
| --- | --- | --- | --- | --- |
| **MSD weightAssistMatrix** | `8·scale·Σ_k W`（每列常数，x 无关） | **调用方离线**，post 阶段加回 | W、scale | 910B A8W4 拆位（INT8 x 拆双 INT4 进 int4 cube） |
| **fixpipe rowSum⊗offset** | `(Σ_k x_k)·offset_n`（x 行和 × 每通道零点） | AIV epilogue **在线**（`withOffset`） | x、offset | **950 S8S4 解包路线**（W4 非对称量化零点修正，`BlockEpiloguePerTokenScale` 内联） |

## 3. arch35 上 A8W4（INT8×INT4）的真正先例：ops 仓 grouped_matmul v5 S8S4

**这是业务段1 的最终模板**（`ops/gmm/grouped_matmul/op_kernel/arch35/weight_quant_basic_block/gmm_s8s4_perchannel_tensor_api.h`，132 行完整实现）：

### 3.1 结构：单 kernel 两阶段（预处理 → SyncAll → compute-only Blaze kernel）

```cpp
// gmm_s8s4_perchannel_tensor_api.h:33-130 核心骨架
template <typename YType, CubeFormat WFormat>
InvokeGmmS8S4TensorApi(x, weight, scale, offset, groupList, perTokenScale, y, workspace, pipe, tiling)
{
    // ── 阶段0：AIV 预处理（所有核参与，GM 写完后 SyncAll）──
    Int4WeightToInt8Preprocess<LayoutB>  // INT4 → workspace expandedWeight（标准 INT8 [E,K,N] NZ）
        {weightGmAddr, workspaceGmAddr, groupNum, n, k, inputTransposedNz, inputNzC032};
    S8S4RowSumPreprocess                 // x 每行和 → rowSumWorkspace（仅 hasOffset 时启用）
        {xGmAddr, rowSumGmAddr, m, k, enabled = dequantMode!=0 && hasOffset!=0};
    AscendC::SyncAll<false>();
    pipe->Reset();
    // ── 阶段1：compute-only Blaze fixpipe_quant kernel ──
    // 组装 = MatmulWithScaleFixpipeQuant<0,false,KernelGroupedMmadWithScaleFixpipeQuant>
    //        + BlockMmad<int8_t, tuple<int8_t,uint64_t>, LayoutB=nz, half, int32_t>
    //        + BlockEpiloguePerTokenScale<YType, half> + BlockSchedulerGmmSwatWithTailSplit
    params.bGmAddr = expandedWeight;                    // 解包后的 INT8 NZ
    params.scaleBGmAddr = scale;                        // uint64
    params.epilogueParams.perTokenScaleGmAddr / offsetGmAddr / xRowSumGmAddr / withOffset;
    params.gmmParams.quantMode = dequantMode==0 ? PERGROUP : PERCHANNEL;   // 业务 KGroupCount=1 → PERCHANNEL
    kernel(params);
}
```

关键设计点：
- **预处理与主 kernel 同 launch**：AIV 生产者完成 GM 写 → `SyncAll<false>()` + `pipe->Reset()` → 全核进 Blaze kernel（比 host 两次 launch 省一次调度；比双 kernel 同步简单）；
- workspace 三段式：`expandedWeight`（INT8 NZ 解包结果）+ `tileWorkspace`（Blaze per-core half 槽）+ `rowSumWorkspace`；
- **bias/aux 均无**：S8S4 路径的"偏置类"修正只有 rowSum⊗offset（非对称量化零点，可选）；对称量化（业务：deqScale 只有 scale 无零点）时 `withOffset=false`，什么都不加。

### 3.2 Int4WeightToInt8Preprocess：现成的 INT4 解包组件（业务 torch 5D 零开发匹配）

`ops/gmm/grouped_matmul/op_kernel/arch35/int4_weight_to_int8_preprocess.h` 支持四种输入（:15-17 注释 + :68-87 分支）：

| 输入布局 | 分支 | 与业务的关系 |
| --- | --- | --- |
| V5 special ENK-NZ（逻辑 [E,N,K] INT4 NZ） | `inputTransposedNz=true`（块内额外转置 C0=32 块） | 非业务 |
| **A5 `npu_format_cast(INT8 NZ)` + `npu_convert_weight_to_int4pack` INT32 载体（C0=32）** | `inputNzC032=true`（ACLNN reinterpret，线性展开） | 若业务走 A5 打包链路 |
| **legacy C0=64 KN-NZ INT4Pack** | 默认 NZ 分支（`ConvertNzTile`，n1=n/64 块转换） | **业务 torch int32 5D (14, 96=6144/64, 224=3584/16, 16, 8int32)** → n1=96 恰为 64 粒度 → **此分支** |
| ND | 线性展开 | 非业务 |

输出统一为标准 INT8 [E,K,N] NZ（Blaze 帧 k1×n1×k0(16)×n0(32)）。**host 侧只需设 `inputTransposedNz=false, inputNzC032=false`**（tiling 的 s8s4Params.specialWeightFormat=0）。工作量：0（对照 08 文档 §3.2 的"Phase 1 host 预处理 / Phase 2 自研 prologue"——**直接升级为 Phase 1 复用现成组件**）。

### 3.3 rowSum⊗offset 机制（`BlockEpiloguePerTokenScale` 的 withOffset 路径）

`out = (fixpipeResult + xRowSum[m] × offset[n]) × perTokenScale[m]`（block_epilogue_per_token_scale.h:15-16、:266-273）：
- 数学来源：W4 非对称量化 `W ≈ W_int4·scale + offset_n` ⇒ `x·W ≈ scale·(x·W_int8) + (Σ_k x_k)·offset_n`；
- `S8S4RowSumPreprocess`（gmm_s8s4_rowsum_preprocess.h）算 x 每行和（AIV，M 行均分）；
- **业务判定**：deqScale (14,1,6144) UINT64 仅含 scale（fp32 低 32 位）无零点 → weight 对称 INT4 量化 → `hasOffset=false`，rowSum 预处理不启用（`enabled=false` 时零开销）。

## 4. 对业务算子的最终结论（修订 07/08/10）

### 4.1 bias 处理（R2 风险消除）

业务框架为 MSD 算法：bias 作为 MSD 的一部分存在——**走 INT4→INT8 解包路线时，bias 等价项由 MSD 框架在上游处理**（离线折算进 weightAssistMatrix 语义的输入，或不产生），**融合算子接口不设 bias 参数**：

- 原 07 文档 §4.2 的"决策 a（DSQ 入口加）/ 决策 b（GMM epilogue 扩展）"→ **均废弃**；
- 原 10 文档 R2（bias 舍入点）→ **消除**；Phase 2.2（tensor 仓新增 BlockEpiloguePerTokenScaleBias）→ **取消**；
- 段1 公式简化为：`gmmOut[m,n] = Fixpipe(Σ_k x[m,k]·w8[g,k,n], deqScale[g,0,n]) × perTokenScale[m]`（无 bias 项，withOffset=false）；
- 接口（10 文档 §1.1）修订：删除 `biasOptional (G,N) FLOAT` 输入；段2 DSQ 移植中的 bias 加点（09 文档 §2.3"bias 加点"段）→ 删除。

### 4.2 段1 方案升级（照抄 gmm_s8s4_perchannel_tensor_api.h）

- Phase 1.2（INT4 host 预处理）→ **改为复用 `Int4WeightToInt8Preprocess`**（C0=64 KN-NZ 分支，kernel 内 AIV 预处理 + SyncAll，零 host 参与）；Phase 2.1（自研 AIV prologue）→ **取消**（现成组件已覆盖；性能不够再优化）；
- 组织方式采用"单 kernel 两阶段"（预处理 + Blaze 同 launch）而非两次 launch；
- 依赖注意：该组件在 **ops 仓**（`ops/gmm/grouped_matmul`）——ops-nn 新算子若要复用，需确认 ops 仓头文件的可引用性（nn→ops 引用机制，或直接拷贝该独立头文件——`int4_weight_to_int8_preprocess.h` 自包含性较好，拷贝成本低）；
- deqScale 编码风险（R1）不变：S8S4 先例 scale 同为 uint64（`GetTensorAddr<uint64_t>`），仍需 UT 实测核对位域。

### 4.3 swiglu_quant_v2 对段2 的补充启示

其 950 pertoken 路径证明段2 的模板化两段式（S 物化 GM + SyncAll + `BlockEpiloguePertokenQuant`）在生产可用——即 11 号文档方案 K-2 有现网背书；其 A8W8 融合路径（tiling key=3，AIC int32 workspace + AIV ProcessDSQ）是 910B 上"两算子融合"的另一个参照（业务在 950 用 Blaze fixpipe 替代其 MatmulImpl）。
