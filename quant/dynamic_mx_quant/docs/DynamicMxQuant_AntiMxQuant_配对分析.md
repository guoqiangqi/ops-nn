# DynamicMxQuant 与 AntiMxQuant 配对关系分析

## 修订记录

| 版本 | 日期 | 修改人 | 修改内容 |
| ----- | ----- | ------- | --------- |
| 1.0 | 2026-11-25 | - | 基于当前 master 分支代码（commit b660b1ed3）创建正逆算子配对分析 |

> 本文交叉引用两份算子分析：[DynamicMxQuant_算子分析.md](./DynamicMxQuant_算子分析.md)、[AntiMxQuant_算子分析.md](../../anti_mx_quant/docs/AntiMxQuant_算子分析.md)。

---

## 1. 定位：一对正逆运算

DynamicMxQuant（量化）与 AntiMxQuant（反量化）构成 MX 动态量化的**正逆运算对**：

```
            DynamicMxQuant                              AntiMxQuant
x (FP16/BF16/FP32) ──┬─▶ y (FP4/FP8)  ──────────────────┬─▶ x' (FP16/BF16/FP32)
                     └─▶ mxscale (E8M0) ────────────────┘      ↑
                                        反量化输入，原样回传 ──┘
```

- **量化侧**：`P_i = cast(V_i / 2^(sf-127), round_mode)`，同时产出块尺度；
- **反量化侧**：`X_dq = X_q × 2^(sf-127)`，消费块尺度；
- 两者共享同一份数据契约（y 的位级布局 + mxscale 的形状/布局/dtype），AntiMxQuant 的接口说明明确限定输入为"`aclnnDynamicMxQuant/aclnnDynamicMxQuantV2` 量化得到的 Tensor"（`anti_mx_quant/docs/aclnnAntiMxQuant.md:26`，注意文档未提 V3）。

## 2. 数学关系与 round-trip 精度语义

### 2.1 公式互逆性

| 环节 | 公式 | 误差来源 |
| ---- | ---- | -------- |
| 量化（DMQ） | `P_i = cast(V_i / scale, round_mode)` | **一次舍入**到 FP4/FP8 网格（rint/round/floor） |
| 反量化（AMQ） | `X_dq = P_i × scale` | 乘法**精确**，仅输出 dtype 舍入（CAST_RINT） |

关键事实：反量化侧乘法在硬件中不引入附加误差——

- FP4（E2M1/E1M2）与 E8M0 尺度的乘积 ≤3 位有效尾数，在 BF16（8 位尾数）中**精确表示**，kernel 即按 BF16 乘（`anti_mx_quant_tail_axis.h:630-677`）；
- FP8（E4M3FN/E5M2）与 E8M0 尺度的乘积 ≤5 位有效尾数，在 FP32 中精确表示，kernel 按 FP32 乘（`:475-524`）；
- FP32 输出路径（FP8→FP32 直存、FP4 经 BF16→FP32 精确拓宽）**逐比特精确**还原 `X_q × 2^(sf-127)`。

因此 round-trip `x → quant → dequant → x'` 的全部误差 = **量化侧的一次舍入误差**，且 `x'` 与 `x` 在块内满足 `|x' - x| ≤ 0.5 ulp(FP4/FP8 目标格式) × scale`（rint 模式）。

### 2.2 特殊值传播契约

| E8M0 字节 | 语义（OCP MX 规范） | DMQ 侧行为 | AMQ 侧行为 |
| --------- | ------------------ | ---------- | ---------- |
| 0x00 | 2^-127（全 0 块） | 全 0 块输出 0x00，偶对齐 pad 也填 0x00 | E8M0→BF16 Cast 得极小值，乘 0 元素仍得 0，pad 块结果被 CopyOut 丢弃 |
| 0xFF | NaN 块 | shared_exp 超界时置 NaN（golden `share_exp>127 → NaN`） | 硬件 Cast 产生 NaN，`Mul` 使整块 32 元素全部变 NaN |

### 2.3 溢出/饱和的不对称性

- FP16/BF16 输出路径的 Cast 带 `SatMode::SAT`（`anti_mx_quant_common.h:103-126`）：原 FP32 输入量化后，若 `X_q × scale` 超出 FP16/BF16 范围会**饱和**而非报错——逆运算不保证恢复出界前的原值；
- FP32 输出在合法量化产物范围内不会溢出（原始值本身就是 FP32 可表示的）。

## 3. 数据契约（两算子的对接面）

### 3.1 dtype 镜像矩阵

两算子 binary 分别为 14 组（DMQ，含 2 组 NVFP4）与 15 组（AMQ，含 3 组 NVFP4），**互为转置**：DMQ 的输出 y dtype 集合 = AMQ 的输入 x dtype 集合，DMQ 的输入 dtype 集合 = AMQ 的输出 dtype 集合（`dst_type` 可选值）。round-trip 路径除 4×3×3 的 OCP 组合外，新增 E2M1 + E4M3FN scale 的 NVFP4 组合（FP16/BF16/FP32 输出）。

但两侧 `dst_type` 属性**同为 ge::DataType 枚举、指向却不同**，二次封装时必须区分：

| 算子 | dst_type 取值 | 含义 |
| ---- | ------------- | ---- |
| DynamicMxQuant | {35: E5M2, 36: E4M3FN, 40: E2M1, 41: E1M2} | **量化目标**类型（低精度） |
| AntiMxQuant | {0: FP32, 1: FP16, 27: BF16} | **输出精度**类型（高精度） |

### 3.2 mxscale 形状与布局契约

两算子的 mxscale 形状公式在 blocksize=32 时**完全一致**（互为镜像验证）：

- DMQ 侧（`dynamic_mx_quant_infershape.cpp:96-105`）：`ceil(ceil(dim/32)/2)`，append 2；
- AMQ 侧（`anti_mx_quant_tiling_arch35.cpp:206-218`）：`(ceil(dim/32)+1)/2`，append 2，全量比对。

布局语义按 axis 位置分化，**尾轴是两者唯一共享的布局**：

| 场景 | DMQ 输出布局 | AMQ 是否可读 |
| ---- | ------------ | ------------ |
| 尾轴 + block32 | 顺序成对（偶对齐 pad 0x00），不交织 | 可以（唯一支持场景，Compact 成对搬运） |
| 非尾轴 | 两两**交织**（interleave，见 golden `_interleave`），奇数块含 dummy | 不支持（host 强校验尾轴直接拒绝，无需解交织逻辑） |

FP4 的 y 打包契约一致：两元素共一字节、**偶下标占低 nibble**（DMQ 侧 `Reg::Pack`、golden NVFP4 注释；AMQ 侧 `DIST_UNPACK4_B8` 硬件解包按同布局）。

### 3.3 契约失配的失败行为（fail-loudly）

AMQ 对不满足契约的 DMQ 产物均**显式报错**而非误读：

| 失配 | AMQ 校验点 | 结果 |
| ---- | ---------- | ---- |
| blocksize ≠ 32 的产物 | mxscale 形状按 /32 推导比对 | 161002（形状不匹配） |
| 非尾轴产物 | `axis != dimNum-1` 拒绝 | tiling 报错 |
| NVFP4 产物（E4M3FN scale，block16） | 已支持：E2M1 x + E4M3FN mxscale | 其余 x dtype 与 E4M3FN scale 组合报错 |
| FP4 非连续 | aclnn 直接拒绝 | 161002 |

## 4. 能力覆盖矩阵：AMQ ⊂ DMQ

DMQ 产物空间 → AMQ 可反量化的子集：

| DMQ 能力维度 | 取值范围 | AMQ 覆盖 | 说明 |
| ----------- | -------- | -------- | ---- |
| axis | [-D, D-1] 任意轴 | **仅尾轴** | DMQ 专门为非尾轴准备了 optimize/主模板与 interleave 后处理，AMQ 完全未实现对应解交织 |
| blocksize | 32 的倍数，≤1024；NVFP4 固定 16 | 32（E8M0 scale）或 16（E4M3FN scale） | 由 mxscale dtype 决定 |
| scale_alg | 0/1/2（E8M0 scale）+ 3（NVFP4） | 0/1/2 的**尾轴+block32 子集** | scale_alg 只影响 scale 的计算方式，AMQ 消费最终 E8M0 字节，本身与算法无关 |
| x dtype | FP16/BF16/FP32 | 全覆盖（经 y dtype 镜像） | |
| round_mode | rint/round/floor | 无关（AMQ 不感知） | 舍入发生在量化侧，反量化无 round_mode 参数 |
| 输入连续性 | x 支持非连续 | FP8 可非连续（aclnn 转连续），FP4 不可 | 不对称点：FP4 打包字节流无法安全重排 |

版本演进上呈**单向滞后**：DMQ 已演进到 V3（dstTypeMax、maxLowBound、NVFP4），AMQ 仍是单版本；且 AMQ 未注册 DAV_9202（DMQ 已注册），架构覆盖也落后一档。新量化特性（尤其 NVFP4 的 E4M3FN scale）在反量化侧暂无落点，形成"只能量化、不能还原"的能力断层——对 NVFP4 权重量化场景影响有限（权重通常直接进 matmul），但对需要还原激活/校验精度的调试与评测流程是实际缺口。

## 5. 工程同构性

两算子虽能力复杂度悬殊（6 条 kernel 路径/32 个 tilingKey vs 1 条路径/1 个 key），但工程手法同源：

| 同构点 | 证据 |
| ------ | ---- |
| 尾轴 tiling 算法直接复用 | `FindSplitCombo`（因子枚举）与 delta 不均衡最小化 + 优先大切行的排序逻辑逐行相同（DMQ `:76-155` vs AMQ `:75-139`）；AMQ 是 DMQ 尾轴 tiling 的**简化移植**：去掉了 512/256 自适应切片、0.75 负载均衡阈值与 NVFP4 delta 重估，固定 SPLIT_N=512 |
| 浮点溢出模式守卫 | 双方 kernel 均以 `FLOAT_OVERFLOW_MODE_CTRL=60` 的 SPR 保存/恢复包裹主体 |
| dtype 与路径解耦 | dtype 均由 binary 的 DTYPE_X/DTYPE_Y 固化，tilingKey 只编码路径（DMQ 4 参数 vs AMQ 1 参数，同一套 `ASCENDC_TPL_*` 机制） |
| UB 双缓冲 + DataCopyPad 补齐 + 尾部跳写 | 双方 CopyIn 均补 32B 对齐，CopyOut 均用 stride 精确跳过补齐字节（DMQ 的 `tail_store_mask` ST 用例与 AMQ 的 `scaleIsNotOdd`/`anotherStride` 是同一问题的两面） |
| E8M0 pad 字节 0 = 2^-127 语义 | 双方及 golden `_pad_to_even` 对 pad 值的解释一致 |

差异属**复杂度分层**而非设计分歧：量化侧要"算 scale"（位运算求指数、ceil 进位、查表编码），反量化侧只"用 scale"（一次 Cast + 一次广播乘），因此 AMQ 无需 RegBase 高性能模板与 Post 交织，天然更简单。

## 6. 配对使用指引

```cpp
// 量化（尾轴、blocksize=32，产物可被 AntiMxQuant 消费）
aclnnDynamicMxQuantGetWorkspaceSize(x, axis=-1, "rint", dstType=36, blocksize=32, scaleAlg=0, yOut, mxscaleOut, ...);
aclnnDynamicMxQuant(...);
// 反量化：dstType 应取量化前 x 的 dtype（如 27=BF16），否则得到的是跨精度近似
aclnnAntiMxQuantGetWorkspaceSize(yOut, mxscaleOut, axis=-1, dstType=27, y, ...);
aclnnAntiMxQuant(...);
```

约束清单（任一不满足则配对失败）：

1. 量化时 `axis` 必须是尾轴（-1 或 D-1）且 `blocksize=32`；
2. `scale_alg` ∈ {0, 1, 2}（不可用 3/NVFP4）；
3. 反量化 `axis` 与量化 `axis` 一致；
4. FP4 产物保持连续；
5. 期望逐比特还原时输出选 FP32；选 FP16/BF16 需接受饱和与一次输出舍入。

## 7. 缺口清单与演进建议

| # | 缺口 | 影响 | 建议 |
| - | ---- | ---- | ---- |
| 1 | NVFP4（E4M3FN scale、block16）无反量化 | V3 产物不可还原 | AMQ 增加 scaleAlg/scale-dtype 维度，或独立 AntiNvfp4 算子（参照 `dynamic_mx_quant_tail_axis_nvfp4.h` 的成对 scale 布局） |
| 2 | 非尾轴产物无反量化 | 行量化（如 per-channel 权重按 axis=0）不可还原 | AMQ 补解交织 + 非尾轴模板（DMQ 的 Post 交织逻辑可逆用） |
| 3 | blocksize≠32 产物无反量化 | 64/128/… 大块量化不可还原 | mxscale 契约天然携带块数信息，可按块数反推 blocksize，扩展 CheckShape 即可 |
| 4 | AMQ 缺 ST/golden 精度基线 | 无逐比特验收手段 | 直接复用 DMQ golden 做 round-trip 基线：`dequant(quant(x))` 对 `x` 的块内相对误差 |
| 5 | 文档未显式声明"仅支持 DMQ 的哪个子集" | 接入方易误用 | 在双方 README 增加产物兼容性说明 |
| 6 | AMQ 未注册 DAV_9202 | 架构覆盖滞后 | 与 DMQ 对齐 def/kernel 宏守卫 |
| 7 | `dynamic_mx_quant_with_dual_axis`、`grouped_*` 等衍生量化均无配对反量化 | 衍生算子产物不可还原 | 按同样契约模式扩展 |

## 8. 结论

两算子是**同一数据契约上的正逆两面**：契约面（dtype 镜像、mxscale 形状、E8M0 语义、FP4 打包）设计严整、失配即显式报错，工程实现同源同构；但 AMQ 当前只兑现了契约的**尾轴+block32+E8M0 切面**，落后于 DMQ 已扩展出的 NVFP4、非尾轴与大 blocksize 能力，且缺少精度基线。配对演进时建议以第 7 节缺口清单为路线图，优先补齐 NVFP4 反量化与 ST 基线。
