# AdaptiveMaxPool2D 设计评审报告

## 修订记录

| 版本 | 修订内容 | 修订时间 | 修订人(gitId) |
|-----|---------|---------|-------|
| v1.0 | 初始评审 | 2026-05-16 | CANNBot |
| v2.0 | 第二轮评审：确认 v1.1 修订（DESIGN-API-2/2b DataCopyPad 修复），全条款重新核查 | 2026-05-16 | CANNBot |

---

**状态**: 通过

**条款总数**: 11 | 通过: 10 | 发现问题(HIGH): 0 | 需关注(MED): 1

---

## 上一轮问题闭环

| 条款 ID | 上轮严重度 | 修订措施（DESIGN v1.1） | 本轮判定 | 说明 |
|---------|----------|----------------------|---------|------|
| DESIGN-API-2 | HIGH | 尾批 CopyOut 改用 DataCopyPad，满批仍用 DataCopy（DESIGN 3.3.7 修订） | 已关闭 | DataCopyPad(UB->GM) 官方文档明确支持非对齐 blockLen，搬出时自动丢弃 dummy 字节；参数配置 `{1, outCount_*sizeof(T), 0, 0}` 与最佳实践一致 |
| DESIGN-API-2b | HIGH | 补充说明 DataCopyPad 方案无需额外 UB 对齐余量（DESIGN 3.3.12 修订） | 已关闭 | DataCopyPad 内部处理对齐，outBuf 大小不变；满批 1024 天然 32B 对齐的验算正确 |

---

## API 演练记录

| API | 文档路径 | 已读配图 | 关键参数推导 | 结论 |
|-----|----------|----------|--------------|------|
| DataCopy (NDDMA, dim=2) | `asc-devkit/docs/api/SIMD-API/基础API/Memory数据搬运/DataCopy/多维数据搬运（ISASI）.md` | 2D-Slice场景.png | loopSrcStride 单位=元素个数, uint64_t, 范围 [0, 2^40); loopDstStride 单位=元素个数, uint32_t, 范围 [0, 2^20); loopSize 单位=元素个数, uint32_t, 范围 [0, 2^20); 仅 Ascend 950PR/950DT 支持。DESIGN dim0: loopSize[0]=kW, stride=1,1 (W方向连续); dim1: loopSize[1]=kH, srcStride=wInDim, dstStride=kW (紧凑排列)。与 2D-Slice 场景图语义一致。 | 正确 |
| NdDmaDci | 同上 | - | 多核场景 NDDMA Cache (32KB) 刷新，DataCopy 前必须调用 | 正确。DESIGN 3.3.5 CopyIn 首行即 NdDmaDci() |
| DataCopy (基础, Level 2) | `asc-devkit/docs/api/SIMD-API/基础API/Memory数据搬运/DataCopy/基础数据搬运.md` | repeat-times.png | count*sizeof(T) 需 32B 对齐，不对齐时搬运量向下取整。DESIGN 中仅在满批(outCount_=1024)时使用，1024 * sizeof(T) 对所有 dtype 均 32B 对齐。 | 正确（满批场景限定使用） |
| DataCopyPad (UB->GM) | `asc-devkit/docs/api/SIMD-API/基础API/Memory数据搬运/DataCopyPad(ISASI).md` | datacopypad3.png (对齐场景), datacopypad4.png (非对齐场景) | [修订 v1.1 核心验证] UB->GM 原型: `DataCopyPad(GlobalTensor dst, LocalTensor src, DataCopyParams)`, 无需 padParams。DataCopyParams.blockLen 单位=字节, uint16_t。非对齐时框架在 UB 侧自动补 dummy 保证 32B 对齐，搬到 GM 时自动丢弃 dummy。datacopypad4.png 图示: blockLen=47 字节，UB 侧补 17B dummy，GM 侧仅写 47 字节。DESIGN 参数 `{1, outCount_*sizeof(T), 0, 0}` 中 blockCount=1, blockLen=有效字节数, srcStride=dstStride=0，与官方示例和 `api-datacopy.md` 最佳实践场景 3 一致。最大 blockLen = 1023*8 = 8184 字节，在 uint16_t 范围内。 | 正确 |
| Reg::LoadAlign | `ascendc-adaptive-pool-template/references/ascendc/regbase/03-load-store.md` | 无内嵌图片 | 模板参数 T, LoadDist dist; 支持 DIST_NORM / DIST_UNPACK_B16; 对齐到向量宽度边界 | 正确。fp16/fp32 用 DIST_NORM, bf16 用 DIST_UNPACK_B16 解包为 float |
| Reg::StoreAlign | 同上 | 无内嵌图片 | 需 MaskReg 谓词化; 支持 DIST_NORM 等 | 正确 |
| Reg::Compare | `ascendc-adaptive-pool-template/references/ascendc/regbase/06-reduce-compare-convert.md` | 无内嵌图片 | CMPMODE: EQ/NE/GT/GE/LT/LE; 输出 MaskReg; 需 mask 谓词 | 正确。NE 用于 NaN 自比较检测 (NaN != NaN = true), GT 用于大于比较, EQ 用于等值比较 |
| Reg::Select | 同上 | 无内嵌图片 | mask==1 选 src0, 否则选 src1 | 正确。条件更新最大值和索引寄存器 |
| Reg::Reduce | 同上 | 无内嵌图片 | ReduceType: SUM/MAX/MIN; 输出标量; 需 mask 谓词 | 正确。阶段 A 用 MAX 找最后 NaN 位置, 阶段 B 用 MAX 找最大值 + MIN 找第一个最大值索引 |
| Reg::Xor (MaskReg) | `ascendc-adaptive-pool-template/references/ascendc/regbase/05-mask-operations.md` | 无内嵌图片 | `void Xor(MaskReg& dst, MaskReg& src0, MaskReg& src1, MaskReg& mask)` | 正确。NaN 掩码与 GT 掩码异或，真值表四行逻辑无误 |
| Reg::Not (MaskReg) | 同上 | 无内嵌图片 | `void Not(MaskReg& dst, MaskReg& src, MaskReg& mask)` | 正确。阶段 B 反转 NaN 掩码过滤非 NaN 值 |
| Reg::Duplicate | `ascendc-adaptive-pool-template/references/ascendc/regbase/06-reduce-compare-convert.md` | 无内嵌图片 | 标量广播到所有 lane; 支持带掩码版本 | 正确。填充 -inf、初始化结果寄存器、广播标量 |
| Reg::Arange | 同上 | 无内嵌图片 | IndexOrder: INCREASE_ORDER / DECREASE_ORDER; 生成连续递增/递减序列 | 正确。INCREASE_ORDER 生成 0,1,...,VL-1 作为位置计数器 |
| Reg::Adds | `ascendc-adaptive-pool-template/references/ascendc/regbase/04-vector-computation.md` | 无内嵌图片 | 向量-标量加法; 需 mask 谓词 | 正确。计数器每轮递增 VL |
| Reg::Cast | `ascendc-adaptive-pool-template/references/ascendc/regbase/06-reduce-compare-convert.md` | 无内嵌图片 | CastTrait 控制布局、饱和、舍入、掩码合并模式 | 正确。bf16 场景 bf16<->float 转换 |
| Reg::UpdateMask | `ascendc-adaptive-pool-template/references/ascendc/regbase/05-mask-operations.md` | 无内嵌图片 | 根据剩余元素数生成尾部掩码; n >= oneRepeatSize 返回全掩码 | 正确。尾部不满向量长度的数据处理 |
| Reg::CreateMask | 同上 | 无内嵌图片 | MaskPattern::ALL 全掩码 | 正确 |
| Reg::LocalMemBar | `ascendc-adaptive-pool-template/references/ascendc/regbase/03-load-store.md` | 无内嵌图片 | MemType: VEC_STORE / VEC_LOAD / SCALAR_STORE / SCALAR_LOAD | 正确。StoreAlign 后 LoadAlign 前插入保证可见性 |

---

## 逐条款评审

### DESIGN-ALGO-1: 数学公式语义一致

**结论**: 通过

**证据**: DESIGN 1.3 节窗口边界计算公式 `startH = floor(oh * H_in / H_out)`, `endH = ceil((oh + 1) * H_in / H_out)` 与 REQUIREMENTS 4.1 节 PyTorch 标准公式完全一致。输出公式 `output = max(window)`, `indices = h* * W_in + w*` 与 REQUIREMENTS 一致。

### DESIGN-ALGO-2: 边界条件显式承接

**结论**: 通过

**证据**:
- 空 tensor (N=0 或 C=0): DESIGN 3.3.1 步骤 7 明确 "空 Tensor 检查（totalIdx == 0 时直接返回）"，对应 REQUIREMENTS 5.3 边界情况。
- 上采样场景 (H_out > H_in): DESIGN 3.3.8 分支覆盖表和 3.3.3 主循环 Step 5-7 均处理; DESIGN 5.3 条目 2 明确 "Host 侧 CalcWindow 使用 floor/ceil 公式保证 endH > startH"。
- NaN/Inf 处理: DESIGN 3.3.6 六步规约流程中阶段 A-C 完整处理 NaN 语义，全 -inf 回落索引为 0。
- 多最大值: DESIGN 3.3.6 阶段 B 使用 ReduceMin 取第一个最大值位置。
- 非连续 tensor: REQUIREMENTS 8.4 说明 "ACLNN 层通过 Contiguous 转换处理"，DESIGN 2.4 承接。
- 3D 输入: DESIGN 3.2 TilingData 中 `nDim` 注释 "3D 输入时为 1"。

### DESIGN-TIL-1: 多核切分均衡

**结论**: 通过

**证据**: DESIGN 3.3.1 分核策略: `blockFactor = totalIdx / coreNum`, `blockTail = totalIdx % coreNum`, 前 blockTail 核各多 1 点。DESIGN 3.3.4 核间偏移代码与 `ascendc-adaptive-pool-template` 中的标准模式一致。当输出点数不足核数时 `usedCoreNum = min(totalIdx, coreNum)` 防止空核。DESIGN 4.1 明确禁止写死核数，使用 `GetBlockDim()` 动态获取。

### DESIGN-TIL-2: UB 预算 <= 可用 UB 且显式列表

**结论**: 通过

**证据**: DESIGN 3.3.12 "UB 容量验证" 章节提供了三个场景的显式计算:

| 场景 | outBuf maxVal | outBuf maxIdx | inBuf | 总计 | <= 248KB |
|------|-------------|-------------|-------|------|---------|
| float32 + int64 | 4 KB | 8 KB | 236 KB | 248 KB | 是 |
| float16 + int32 | 2 KB | 4 KB | 242 KB | 248 KB | 是 |
| bfloat16 + int64 | 2 KB | 8 KB | 238 KB | 248 KB | 是 |

DAV_3510 可用 UB = 248KB，各场景 sum(buffers) <= 248KB。

**v1.1 修订验证**: DESIGN 3.3.12 末尾新增的 "尾批对齐余量说明" 正确论证了 DataCopyPad 方案无需额外 UB 余量（DataCopyPad 内部处理对齐，outBuf 大小不变），并逐 dtype 验证了满批 1024 的 32B 对齐性。结论正确。

**补充验证**: bfloat16 在 UB 中以 2 字节原始格式存储（NDDMA 搬入 bf16 数据），RegBase `LoadAlign<bfloat16_t, DIST_UNPACK_B16>` 在寄存器中解包为 float，因此 UB 中 inBuf 按 bf16 的 2 字节/元素计算占用是正确的。

### DESIGN-TIL-3: TilingKey 与分支一一对应

**结论**: 通过

**证据**: DESIGN 3.1 定义 TilingKey 参数 D_T_X (3 值) x IDX_TYPE (2 值) = 6 种组合，模板划分表覆盖全部 6 种。切分模式 (NO_SPLIT / SPLIT_H / SPLIT_W) 在 Kernel 内逐输出点动态判断 (DESIGN 3.3.8)，不作为 TilingKey 维度，这与 "逐输出点决定切分路径" 的设计原则一致。无遗漏、无重叠。

### DESIGN-API-1: NDDMA 参数演练

**结论**: 通过

**证据**: 根据官方文档 `多维数据搬运（ISASI）.md`:
- `loopSrcStride` 单位=元素个数, uint64_t, 范围 [0, 2^40)
- `loopDstStride` 单位=元素个数, uint32_t, 范围 [0, 2^20)
- `loopSize` 单位=元素个数, uint32_t, 范围 [0, 2^20)
- 仅 Ascend 950PR/950DT 支持 (DAV_3510)

DESIGN 3.3.5 参数配置:
- dim0: loopSize[0]=kW, loopSrcStride[0]=1, loopDstStride[0]=1 (W 方向连续搬运)
- dim1: loopSize[1]=kH, loopSrcStride[1]=wInDim (源行间距), loopDstStride[1]=kW (目的紧凑)

参数推导:
- loopSrcStride[1]=wInDim: 实际场景中 wInDim 远小于 2^40 限制。
- loopDstStride[1]=kW: 需确认 kW < 2^20 = 1048576。实际窗口宽度远小于此限制。
- loopSize: kH, kW 均为窗口大小，远小于 2^20。

配图佐证: 2D-Slice 场景图展示了从 src 中按 stride 跳读、到 dst 中紧凑排列的语义，与 DESIGN CopyIn 行为一致。NdDmaDci() 调用位置正确（每次 DataCopy 前）。

### DESIGN-API-2: CopyOut 数据搬出对齐处理 [修订 v1.1]

**结论**: 通过（上轮 HIGH 已修复）

**证据**:

1. **官方文档佐证**: DataCopyPad(ISASI).md 明确定义 UB->GM 原型:
   ```
   template<typename T>
   void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyParams& dataCopyParams)
   ```
   文档说明: "当每个连续传输数据块长度blockLen不满足32字节对齐，由于Unified Buffer要求32字节对齐，框架在搬出时会自动补充一些假数据来保证对齐，但在当搬到GM时会自动将填充的假数据丢弃掉。"

2. **配图佐证**: datacopypad4.png 展示了 blockLen=47 字节（非 32B 对齐）的 UB->GM 搬运：UB 侧自动补 17 字节 dummy 到 64 字节对齐边界，GM 侧仅写入实际的 47 字节数据。

3. **DESIGN 修订内容验证**: DESIGN 3.3.7 修订后的 CopyOut 逻辑:
   - 满批 (outCount_==1024): 使用 `DataCopy(GM, UB, outCount_)` -- 1024 * sizeof(T) 对所有 dtype 均 32B 对齐，满足 DataCopy 约束
   - 尾批 (outCount_<1024): 使用 `DataCopyPad(GM, UB, {1, outCount_*sizeof(T), 0, 0})` -- DataCopyPad 自动处理非对齐
   - output 和 indices 两路搬出均按此策略处理

4. **参数验证**:
   - `blockCount=1`: 单个连续数据块，范围 [1, 4095] 内
   - `blockLen=outCount_*sizeof(T)`: 有效数据字节数，最大 1023*8=8184，在 uint16_t 范围内
   - `srcStride=0, dstStride=0`: 单 block 无间隔，正确

5. **最佳实践交叉验证**: `ascendc-api-best-practices/api-datacopy.md` 场景 3 "非对齐 CopyOut" 给出完全一致的调用模式: `DataCopyPad(yGm, yLocal, {1, cols * sizeof(T), 0, 0})`

**结论**: v1.1 修订方案正确，DataCopyPad 自动处理非对齐搬出，无数据截断风险。

### DESIGN-API-2b: UB 预算尾批对齐余量 [修订 v1.1]

**结论**: 通过（上轮 HIGH 已修复）

**证据**: DESIGN 3.3.12 修订部分明确说明 "采用 DataCopyPad 方案后，尾批搬出无需对 outBuf 做向上对齐填充，DataCopyPad 内部自动处理非对齐字节。因此 outBuf 大小仍为 1024 * (sizeof(T_X) + sizeof(T_IDX))，无需预留额外对齐余量。"

这与 DataCopyPad 官方文档一致: UB 侧的 dummy 由框架在搬运时自动添加，不需要开发者在 buffer 分配时预留。UB 预算表不变，验证通过。

### DESIGN-API-3: RegBase API 平台支持验证

**结论**: 通过

**证据**: RegBase 编程模型在 `__NPU_ARCH__ == 3510` 上可用（参见 `ascendc-adaptive-pool-template/references/ascendc/regbase/01-overview.md`: "Regbase 在较新架构上可用：`__NPU_ARCH__ == 3003, 3113, 3510, 5102`"）。DESIGN 目标架构为 DAV_3510，所有 RegBase API（LoadAlign, StoreAlign, Compare, Select, Reduce, Arange, Duplicate, Adds, Cast, Xor, Not, UpdateMask, CreateMask, LocalMemBar）均在此架构上可用。API 签名与 RegBase 参考文档逐一对照无误。

### DESIGN-BRANCH-1: 分支场景覆盖表完备

**结论**: 通过

**证据**: DESIGN 3.3.8 定义三种切分模式:
- NO_SPLIT: CeilAlign(kH*kW) <= maxCount（整窗口一次搬入）
- SPLIT_H: CeilAlign(kW) <= maxCount 但整窗口 > maxCount（沿 H 轴分片）
- SPLIT_W: CeilAlign(kW) > maxCount（极端大窗口，逐行逐片）

三种模式覆盖了所有可能的窗口大小与 UB 容量的组合关系，判断条件互斥且完备，无遗漏。上采样场景(H_out > H_in)在 NO_SPLIT 路径中自然处理（窗口退化为 1x1）。

### DESIGN-REQ-1: 需求承接核查

**结论**: 通过

**证据**: 逐条核查 REQUIREMENTS 第 4 节规格:

| REQUIREMENTS 规格 | DESIGN 承接位置 | 状态 |
|------------------|---------------|------|
| 输入 shape: (N,C,H_in,W_in) 或 (C,H_in,W_in) | DESIGN 3.2 TilingData.nDim (3D 时为 1) + 3.3.4 DecodeIdx | 已承接 |
| 输入 dtype: fp16, bf16, fp32 | DESIGN 3.1 TilingKey D_T_X 三值 + 3.3.6 计算精度策略表 | 已承接 |
| output dtype 与 input 一致 | DESIGN 3.1 模板参数 T_X 同时用于输入和输出 | 已承接 |
| indices dtype: int32 或 int64 | DESIGN 3.1 TilingKey IDX_TYPE (0/1) + 3.2 TilingData | 已承接 |
| 精度: 浮点社区标准 MERE/MARE | DESIGN 5.2 精度风险 + 1.4 需求追溯 REQ-4.4-output | 已承接 |
| 精度: indices 二进制一致 | DESIGN 3.3.6 精确索引计算 + 1.4 需求追溯 REQ-4.4-indices | 已承接 |
| outputSize 为正整数 | DESIGN 3.3.1 Host 侧参数获取（由 ACLNN 层校验） | 已承接 |
| H_out/W_out 可大于/小于/等于 H_in/W_in | DESIGN 3.3.8 分支覆盖 + 5.3 上采样边界处理 | 已承接 |
| 空 tensor 处理 | DESIGN 3.3.1 步骤 7 空 Tensor 检查 | 已承接 |
| 32 字节对齐 | DESIGN 3.3.5 NDDMA 自动对齐 (CopyIn); 3.3.7 满批 DataCopy + 尾批 DataCopyPad (CopyOut) | 已承接 |
| 禁止写死核数 | DESIGN 4.1 使用 GetBlockDim() | 已承接 |
| 多最大值时任意索引合法 | DESIGN 3.3.6 阶段 B 取第一个最大值位置（确定性行为） | 已承接 |

v1.1 修订后，上轮 "32 字节对齐部分承接" 问题已完全解决。所有需求规格均被承接。

### DESIGN-PERF-1: 流水线拆分与优化论证

**结论**: 需关注 (MED)

**证据**: DESIGN 4.2 说明当前方案为 "单缓冲逐点处理"，批量搬出减少 MTE3 调用次数。DESIGN 4.3 描述了 RegBase VF 融合优化的收益。DESIGN 4.2 列出了后续优化方向（双缓冲、窗口预取）但未给出性能预估。

作为兜底模板（迭代一），单缓冲方案可接受。但 DESIGN 未量化说明为何选择 1024 作为批量搬出阈值（而非 512 或 2048），缺乏对搬出频率与 UB 占用之间 trade-off 的论证。

**评判**: 此项为建议性改进，不影响功能正确性和迭代一开发，保留 MED 级别供后续优化时参考。

---

## 修订引入新问题检查

| 检查项 | 结论 | 说明 |
|--------|------|------|
| DataCopyPad 参数类型一致性 | 无问题 | DESIGN 使用 DataCopyParams 类型，blockLen 为字节单位，最大 8184 字节在 uint16_t 范围内。代码中 `static_cast<uint32_t>` 会被隐式窄化，功能正确 |
| DataCopyPad 平台支持 | 无问题 | DataCopyPad(ISASI) 文档表 1 确认 Ascend 950PR/950DT 支持 VECIN/VECOUT->GM 通路 |
| DataCopyPad 数据类型支持 | 无问题 | 表 2 确认 Ascend 950PR/950DT 支持 half/bfloat16_t/float/int32_t/int64_t |
| 满批/尾批分支引入的代码复杂度 | 可接受 | 条件判断简单（outCount_ % ALIGN_FACTOR == 0），不影响主流程可读性 |
| UB 预算变化 | 无变化 | DataCopyPad 不需要额外 UB，预算表与 v1.0 一致 |

**结论**: v1.1 修订未引入新问题。

---

## 问题清单

| 条款 ID | 严重度 | 证据(DESIGN位置) | 文档依据 | 修复建议 |
|---------|--------|------------------|----------|----------|
| DESIGN-PERF-1 | MED | DESIGN 4.2 批量搬出阈值 1024 无量化论证 | 无 | 建议在 DESIGN 4.2 中补充说明 1024 阈值的选择依据（如：1024 * max(sizeof(T_X) + sizeof(T_IDX)) = 12KB，占 UB 的 ~5%，留足 inBuf 空间；或参考经验值）。此项不阻塞开发，可在迭代二优化时补充。 |
