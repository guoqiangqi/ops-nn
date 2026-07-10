# Quantize (ascend910b / DAV_2201) 详细设计

真值源：源仓 `quant/quantize` 的 arch35 实现（算法/数值）+ `op_api/` aclnn/L0（接口）。
近同构参考：`quant/ascend_quant_v2` 的 ascend910b legacy kernel（DAV_2201 标准编程模型）。

## 1. 接口层（复用，SoC 无关）

`op_api/{aclnn_quantize.{h,cpp}, quantize.{h,cpp}}` 逐字节复用源仓。要点：
- `aclnnQuantizeGetWorkspaceSize(x, scales, zeroPoints, dtype, axis, out, ...)`：参数校验 → Contiguous →
  **FP16 scales 预转 FP32** → 把 scales/zeroPoints reshape 成 rank(x)（仅 axis 维 = size）→ `l0op::Quantize` → ViewCopy。
- `l0op::Quantize` → `ADD_TO_LAUNCHER_LIST_AICORE(Quantize, OP_INPUT(x,scales,zeroPoints), OP_OUTPUT(out), OP_ATTR(dtypeStr, axis))`。
  dtypeStr = torch.qint8/quint8/qint32；axis = positiveAxis。
- dtype 门禁按 `GetSocSupportDtypeMap(DAV_2201)`：x/scales ∈ ALLF，zeroPoints ∈ {int8,uint8,int32,bf16}，out ∈ {int8,uint8,int32}。

因此 **kernel 侧看到的输入**：x∈{fp32,fp16,bf16}，scales∈{fp32,bf16}，zeroPoints∈{int8,uint8,int32,bf16,缺省}，y∈{int8,uint8,int32}。

## 2. Op 定义（op_host/quantize_def.cpp）

- OpType `Quantize`（勿改名；experimental 不构建顶层 quant/quantize，无冲突）。
- 30 组 (x,scales,zero_points,y) dtype 组合；`AddConfig("ascend910b", cfg)`；不设 `opFile.value`
  → kernel 文件名 = snake(OpType) = `quantize.cpp`。（源仓 arch35 用 `opFile.value=quantize_apt`。）
- Attr：dtype(REQUIRED string)、axis(OPTIONAL int=1)。

## 3. Infershape（op_host/quantize_infershape.cpp，复用）

`InferShape4Elewise` + `QuantizeInferDataType`（按 dtype 字符串映射输出 dtype）。逐字节复用源仓。

## 4. Tiling（op_host/quantize_tiling.{cpp,h} + kernel 侧 op_kernel/quantize_tiling_data.h）

**TilingData 结构**（`QuantizeTilingData`，host `BEGIN_TILING_DATA_DEF` + `REGISTER_TILING_DATA_CLASS(Quantize, QuantizeTilingData)`）：
```
uint32_t numCore;      int32_t blockAxis;   int32_t ubAxis;
int64_t dim0;          int64_t dim1;        int64_t dim2;     // 折叠后 [dim0, dim1, dim2] = [before, axis, after]
int64_t blockUnion;    int64_t blockFactor; int64_t blockTailFactor;
int64_t baseN;         int64_t baseLen;
int16_t hasZeroPoint;  int16_t reserved;
int64_t channelNum;                          // per-channel: = x.shape[axis]; per-tensor: = 1
```

**折叠规则**（axis 已由 aclnn 归一化为正）：
- `dimBefore = prod(x.shape[0:axis])`，`dimAxis = x.shape[axis]`，`dimAfter = prod(x.shape[axis+1:])`。
- **per-tensor**（scalesSize == 1）：mode = PER_TENSOR，channelNum = 1，折叠成 [1, total, 1]（total = 全部元素），scalar scale/offset。
- **per-channel**（scalesSize == dimAxis > 1）：mode = PER_CHANNEL，channelNum = dimAxis，
  折叠成 rows × cols = (dimBefore*dimAxis) × dimAfter；第 r 行（r∈[0,rows)）对应 channel = r % dimAxis，标量 scale[channel]。

**多核切分**：优先切 rows（per-channel）/ 切 total（per-tensor）到各 core；UB 内二次切 baseN(行) × baseLen(列)。
参考 `ascend_quant_v2` 的 `ParseCoreBlocks` / `GetXInCopyParams` / `GetOutCopyParams`（DataCopyPad 搬运，32B 对齐由 pad 处理）。

**TilingKey**（context SetTilingKey，仅编码 mode；dtype 走 DTYPE_* 宏）：
- `KEY_PER_CHANNEL = 0`，`KEY_PER_TENSOR = 1`。

## 5. Kernel（op_kernel/quantize.cpp + quantize.h 基类）

`extern "C" __global__ __aicore__ void quantize(GM_ADDR x, GM_ADDR scales, GM_ADDR zero_points, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)`。
`GET_TILING_DATA` → `TILING_KEY_IS(KEY_PER_TENSOR/KEY_PER_CHANNEL)` 分派。dtype 走编译期宏
`DTYPE_X / DTYPE_SCALES / DTYPE_ZERO_POINTS / DTYPE_Y`（每个 binary 一套），`if constexpr` 分派。

**统一 fp32 计算内核**（避免 dtype 笛卡尔爆炸）：
1. 搬入 x tile（DTYPE_X），Cast→fp32 buffer `xf`。
2. scale：per-tensor 用 `scaleGm.GetValue(0)`（标量，DTYPE_SCALES→float）；per-channel 搬入 scale 向量并 Cast→fp32，逐行取标量 scale[channel]。
3. `Muls(xf, xf, 1.0f/scale)` 或 `Div`（DivMode=DIV：先算倒数或用 Div）；固定 no-sqrt。
   —— 采用 `Div`/倒数标量乘皆可；为对齐 arch35 数值（x / scale）用逐元素/标量除。首版用 `Muls(xf, 1/scale)`（标量）+ per-channel 逐行；数值等价 round(x/scale+zp)。
4. zeroPoints：hasZeroPoint 时 Cast→fp32 后 `Adds`（per-tensor 标量）/`Add`（per-channel 逐行标量）。
5. **CastOut**（fp32→y，round-to-nearest + 饱和），参考 `ascend_quant_v2_base::CastOut`：
   - INT32：`Cast(int32, fp32, CAST_RINT)` 直接输出。
   - INT8：`Cast(fp32→int32, CAST_RINT)` →`Cast(int32→half, CAST_NONE)`→`Cast(half→int8, CAST_RINT)`（饱和）。
   - UINT8：同 INT8，末级 `Cast(half→uint8, CAST_RINT)`。

**每行标量 scale 取值**：per-channel 把长度 channelNum 的 scale/zp 向量整体搬入 UB（Cast→fp32 常驻），
行 r 用 `GetValue((rowStart + r) % channelNum)`；scalar↔vector 之间插 `HardEvent::V_S/S_V` 同步。

**空 tensor**：workspaceSize=0 由 aclnn 提前返回，kernel 不涉及。

## 6. Binary 配置

experimental 约定（对标 group_norm）：不签入 `config/ascend910b/*_binary.json`，由构建按 def+kernel 自动生成到 build 目录，
`DISABLE_IN_OPP TRUE`。（若构建实测要求签入，再补 `op_host/config/ascend910b/quantize_binary.json`。）

## 7. spec.yaml 一致性映射

见 `docs/spec.yaml`。dtype 矩阵/axis 约束/tolerance 与本设计、REQUIREMENTS、def 一致；冲突时以 spec 为 L0 真值。

## 8. 已知偏差与后续

- FP32 zero_points：910b 不启用（源仓 DAV_2201 支持表不含，复用 aclnn 真值）。→ 后续可随上游扩展。
- per-head / per-channel-nddma：arch35 专属优化布局，首版不做。
- per-channel 且 axis 为末维（dimAfter==1）时行长=1，搬运效率低但结果正确；性能为软目标，首版可接受，后续优化。
