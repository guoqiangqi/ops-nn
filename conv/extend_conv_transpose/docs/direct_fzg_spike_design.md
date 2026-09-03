# Direct FZG 无前置转置 穿刺验证设计（Spike）

> 状态：穿刺方案（非正式实施设计）
> 范围：A16W16 + A8W8，仅 ExtendConvTranspose / Conv3DBackpropInputV2 的 Direct FRACTAL_Z 路径
> 目标：以最小改动、最小用例验证"L1 直搬新布局 + L1→L0B 走 TRANSPOSE_AND_REVERSE"方案的四个关键假设，全过后再进入正式实施。

## 1. 背景与目标

前置数据转换不再做组内 C/N transpose，Direct FZG 物理排布从 `[Gopt*N1*D*H*W, C1, C0, N0]`
变为 **`[Gopt*C1*D*H*W, N1, N0, C0]`**（4D 折叠视图不变，仍为 4D）。

适配方案（已定）：GM→L1 保持 DataCopy 直搬（新布局原样），L1→L0B 用 load2dv2 的
`ifTranspose=1`（TPL_TRANSPOSE_AND_REVERSE）完成块内 16×16 转置 + HkWk flip。
A 矩阵（dy）与 load3d 指令不受影响。

## 2. 待验证假设与判定标准

| # | 假设 | 判定方式 | 失败分支 |
|---|------|---------|---------|
| H1 | `ifTranspose=1` 将 B1 块 `[n0行, c0最内]` 转置为 L0B 契约序 `[Cin0行, Cout0(N0)最内]` | Case S1 精度 PASS | 见 §7.1 |
| H2 | GM→L1 新偏移公式与 DataCopyPad 参数正确 | Case S1/S2 精度 PASS | §7.2 |
| H3 | load2dv2 的块内转置支持 int8 c0=32 块（A8W8 N0=32） | Case S4 精度 PASS | §7.3 |
| H4 | HkWk flip（reverse）编排在新布局下等价 | Case S3 精度 PASS | §7.2 |
| H5 | host 校验、tiling key、tiling data 正确 | UT 全过（无硬件依赖，先行执行） | §7.4 |

优先级：H1 > H3 > H2/H4。H1 与 H3 是方案分水岭，任一失败需回到方案决策。

## 3. 布局与数据流对照

```
新 GM/L1（4D [GoptC1DHW, N1, N0, C0]，固定 g）：
  [c1][dhw][n1][n0][c0]      c1=Cin块(C0=16)  n1=Cout块  n0=Cout块内(N0=16/32)  c0=Cin块内(最内连续)

GM --DataCopyPad直搬--> L1 B1（序不变）
L1 --LoadData2D ifTranspose=1--> L0B 块内变为 [Cin0行, Cout0最内]（MMAD 契约）
     flip：hw 维逆序、n1 正序（与旧 REVERSE_ONLY 编排语义一致）

对照旧布局 [N1][dhw][C1][C0][N0]：Cout0 最内，前置 transpose 已把序转好，
故旧实现免转置（REVERSE_ONLY）；新布局把这个活儿还给 ifTranspose。
```

## 4. 最小改动集

| # | 文件:位置 | 改动 | 穿刺深度 |
|---|----------|------|---------|
| 1 | `conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp:771` `GetLoadB2Condition` | Direct FZ 分支 A16W16/A8W8 返回 `B2_TRANSPOSE_AND_REVERSE`（原 REVERSE_ONLY）；A16W8 分支不动（出范围） | 直接改 |
| 2 | `conv/conv3d_backprop_input_v2/op_kernel/conv3d_backprop_input_v2_arch35_tiling_key.h:62,86` | Direct FZ ENLARGE/ORIGIN 的 A16W16 组合 `loadB2Condition` 改 `TPL_TRANSPOSE_AND_REVERSE`；A8W8 无独立组合（复用 A16W16 组合，N0 由 tiling data 区分），A16W8 两个组合不动 | 直接改 |
| 3 | `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_load_gm_to_l1.h:379,445` | `LoadGmDataToB1ForFz` 按新布局重写偏移与 DataCopyPad 参数（公式见 §5.1） | 直接改 |
| 4 | `conv/conv3d_backprop_input_v2/op_kernel/arch35/convolution_3d_backprop/impl/conv_bp_input_sub_func_load_l1_to_l0.h:260,289` | Direct FZ 专用 LoadToB2 编排（见 §5.2）；`dkHkWk==1` 快路径对 FZ 强制走带 transpose 分支 | 新增分支 |
| 5 | `conv/conv3d_backprop_input_v2/op_kernel/arch35/conv3d_backprop_input_v2/conv3d_dx_block_base.h:152,177` | `cinStrideB_`/`groupStrideB_` 按新布局重算（§5.3） | 直接改 |
| 6 | `conv/conv3d_backprop_input_v2/op_host/op_tiling/common/conv_backprop_input_context_utils.cpp:33,1180` | FZG 轴常量/注释 + `ValidateDirectFzStorageShape` 期望 shape 对调：`{real_g*ci1g*d*h*w, co1g, b_shape.c0, kBlockSize}` | 直接改 |
| 7 | `conv/conv3d_backprop_input_v2/op_host/op_tiling/arch35/conv3d_backprop_input_v2_inner_product_tiling.cpp:1255` `ValidateDirectFzB1Copy` | 穿刺期仅按 §5.1 重推 blockLen/srcStride 上限检查，完整枚举（尾组/K 分段）留正式实施 | 最小重推 |
| 8 | `conv/conv3d_backprop_input_v2/tests/ut/op_host/arch35/test_conv3d_backprop_input_v2_arch35_tiling.cpp`、`conv/extend_conv_transpose/tests/ut/op_host/test_extend_conv_transpose_tiling.cpp` | direct_fz 系列期望 shape / tiling key 同步（key 尾数 2→1） | 直接改 |
| 9 | `case/ncdhw-fz.py` | 去掉 `ncdhw_to_cndhw_grouped` 转置，打包直接从 `[G, N, C, D, H, W]` 产 `[GoptC1DHW, N1, N0, C0]`，同步反解自检 | 直接改 |

### 穿刺期间明确不做

- A16W8 路径（前置 TransData 契约另议）
- `ValidateDirectFzB1Copy` 的尾组/K 跨 HkWk 分段完整枚举
- K 方向 baseK 分段编址（用例保证 B1 全载）
- 性能采集与优化（MTE2 16B 粒度带宽评估留正式实施）
- 知识库 tiling（Direct FZ 本就跳过）

## 5. 关键设计（穿刺版）

### 5.1 GM→L1 直搬（假设 H2）

新布局元素寻址（固定 g）：

```
elem(c1, dhw, n1, n0, c0) = ((c1*DHW + dhw) * CoutPhys + n1*N0 + n0) * C0 + c0
    CoutPhys = co1g * N0     （A16W16: N0=16；A8W8: N0=32）
    C0 = 16
```

每次 B1 加载（Direct FZ D=1，HkWk 完整加载，curCin 范围 × Cout 范围）：

- 每 c1 段连续长 = `DHW * CoutPhys * C0` 元素（含全部 hw/n1/n0/c0）；
- 全范围加载（curCin==cinG 且 Cout 全载，穿刺用例均满足）：
  `blockCount=1, srcStride=0, blockLen = ci1g段总长`；
- 部分范围：`blockCount = ci1g`，`blockLen = 段长*sizeof`，
  `srcStride = (DHW*CoutPhys - 段内Cout长)*C0*sizeof`（32B 对齐：段长 ≥ N0*C0 元素恒成立）；
- B1 内布局 = GM 同序 `[c1][dhw][n1][n0][c0]`，不做任何块间重排（优化留正式实施）。

### 5.2 L1→L0B 编排（假设 H1/H4）

L0B fractal 块粒度 = 三元组 `(c1, hw, n1)`，每块源数据 = B1 中
`(c1*DHW + hw)*CoutPhys + n1*N0` 起 `N0*C0` 元素**连续段**
（A16W16: 16×16=256 元素；A8W8: 32×16=512 元素）。

```
for c1 in curCin范围:            // L0B N 方向（正序推进 dstB2Offset）
    for K块序 dstIdx (正序):      // K = HkWk * Cout，dst 正序
        hw  = flip(dstIdx)       // hw 维逆序
        n1  = dstIdx 对应 Cout 块 // n1 正序
        srcOffset = (c1*DHW + hw)*CoutPhys + n1*N0
        LoadData(l0b[dstB2Offset], l1B1Matrix[srcOffset], load2dv2_/*ifTranspose=1*/)
```

- flip 语义对齐旧编排（`LoadToB2ReverseOnlyCommon`：hw 内倒序、Cout 正序）；
- `ifTranspose=1` 由 `InitLoadToB2Params:107` 的条件自动生效（TRANSPOSE_AND_REVERSE ∈ 非 REVERSE_ONLY/NO_TRANSPOSE 集合），需复核 `load2dv2_.srcStride/kStep/mStep` 初值在该路径下的赋值完整性；
- 1×1（`dkHkWk==1`）：FZ 场景禁止走 `LoadToB2NoTransposeNoReverse`（:260），统一进上述编排（1×1 时 flip 退化为恒等，逻辑自然覆盖）。

### 5.3 B 侧 stride（`InitBlockStride`）

```
cinStrideB_   = C0 * CoutPhys          // B1 中 c1 块间步长（dhw 展开在内）
groupStrideB_ = ci1g * DHW * CoutPhys * C0   // 组间（元素数）
offsetB_（核内 N 切分）= nCoreIdx * singleCoreCin 对应的 c1 块偏移
               = (nCoreIdx*singleCoreCin/C0) * DHW * CoutPhys * C0
```

### 5.4 host 期望 shape（假设 H5）

`ValidateDirectFzStorageShape` 期望值对调：

```
旧：[real_g*co1g*d*h*w, ci1g, kBlockSize, b_shape.c0]
新：[real_g*ci1g*d*h*w, co1g, b_shape.c0, kBlockSize]
     └dim0: C1*DHW折叠   └N1  └N0    └C0
```

tiling key：`GET_TPL_TILING_KEY(loadB2, 0, groupMode, true, TPL_FZ_GM_TO_L1)`，
`loadB2` 2→1：ENLARGE `0x0B010002→0x0B010001`，ORIGIN `0x0B000002→0x0B000001`。

## 6. 穿刺用例矩阵

filter 输入用位置编码（`v = idx_c1*256 + idx_n1` 类），使转置错/偏移错/flip 错的误差形态可区分。

| 用例 | dtype | shape (Cout,Cin,D,Hk,Wk) | dy | groups | 验证 | 判定 |
|------|-------|--------------------------|----|--------|------|------|
| S1 基准 | fp16 | (16,16,1,1,1) | 1×1×1×1×1 | 1 | H1+H2：单 16×16 块转置与直搬 | 精度 bit-exact |
| S2 块层次 | fp16 | (32,32,1,1,1) | 1×1×1×1×1 | 1 | H2：c1/n1 两级块序（4 块） | 精度 bit-exact |
| S3 flip | fp16 | (16,16,1,3,3) | 1×1×5×5 | 1 | H4：9 个 hw 逆序 + 转置叠加 | 精度达 ops-precision 标准 |
| S4 A8W8 | int8 | (16,16,1,1,1) | 1×1×1×1×1 | 1 | H3：int8 32×16 块 ifTranspose | 精度达 ops-precision 标准 |
| S5 组路由 | fp16 | (24,16,1,1,1) | 1×1×2×2 | 3 | 组路由/tiling key/尾组最小面 | 精度达 ops-precision 标准 |

约束：全部用例小 shape 保证单核 + B1 全载（绕开 K 分段/多核编址）；S5 的 enlarge/尾组完整覆盖留正式实施。

执行载体：
- H5：`test_extend_conv_transpose_tiling` / `test_conv3d_backprop_input_v2_arch35_tiling`（UT，先行）；
- H1–H4：examples aclnn 工程上板（或仿真器），golden 用 `case/ncdhw-fz.py` 新版生成数据 + numpy 参考实现。

## 7. 失败分支决策

### 7.1 H1 失败（转置后 L0B 序不符）
1. 复核 ifTranspose 转置方向理解：交换 load2dv2 的 mStep/kStep 语义重试（1 次成本）；
2. 仍失败 → MTE2 层方案：DataCopy 按 (n0 对) 32B 粒度块间重排 + `ifTranspose=0`（仅当新序可表述为等差跨步时可行，需推演）；
3. 均不可行 → 回退方案决策：Direct FZ 引入 AIV transdata（放弃直搬优势）或维持旧布局要求前置转置。

### 7.2 H2/H4 失败（偏移/flip 错）
固定输入 + DumpTensor（GM 输出）定位首个错位元素：错位呈 16×16 块内互换 → H1 问题回流；
块间/段间错位 → §5.1 偏移公式复核；仅 flip 区域错 → §5.2 flip 索引复核。

### 7.3 H3 失败（int8 不支持块转置）
A8W8 降级：保留旧布局契约（A8W8 继续要求数据侧转置）或 A8W8 走 AIV transdata；
A16W16 不受影响，按已验证路径先行合入。

### 7.4 H5 失败（UT）
纯 host 问题，按期望值 diff 修正，不阻塞 kernel 穿刺并行推进。

## 8. 通过标准与退出

- S1–S5 全部精度 PASS + H5 UT 全过 → 穿刺通过，进入正式实施
  （补齐 ValidateDirectFzB1Copy 完整枚举、K 分段、多核、尾组、A16W8 决策、性能）。
- H1 或 H3 失败且 §7 分支无法挽回 → 上报，回到方案层决策。
