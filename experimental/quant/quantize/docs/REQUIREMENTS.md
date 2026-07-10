# Quantize (ascend910b SoC 扩展) 需求分析

## 1. 背景

`quant/quantize`（源仓顶层）已是完整算子，但 `AICore().AddConfig` 仅覆盖 **ascend950**（arch35/regbase
路径）。ascend910b 无原生 kernel、无 tiling、无 AddConfig、无 binary 配置。本需求在 `experimental/quant/quantize/`
补齐 **ascend910b（DAV_2201 标准编程模型，非 regbase）** 的开源实现，复用源仓 SoC 无关的 aclnn/L0 接口层。

CANN 9.0.0 部署包中 Quantize 对所有 SoC 均未部署 builtin，故无运行期 OpType 注册冲突、无可运行 NPU 基线（基线 rung 4）。

## 2. 算子功能

计算公式：`out = round((x / scales) + zeroPoints)`，随后按 `dtype` 属性饱和转换为定点输出。
（RoundMode/DivMode/SqrtMode 固定为 aclnn L0 组合：divide + round-to-nearest(rint) + no-sqrt。）

## 3. 输入输出（ascend910b，格式统一 ND）

| 参数 | 角色 | dtype（算子实际所见） | 说明 |
|------|------|----------------------|------|
| x | 输入(必选) | FLOAT / FLOAT16 / BFLOAT16 | 待量化张量 |
| scales | 输入(必选) | FLOAT / BFLOAT16 | aclnn 已把 FP16 scales 预转 FP32；沿 axis 广播 |
| zero_points | 输入(可选) | INT8 / UINT8 / INT32 / BFLOAT16 / 缺省 | 同 scales 广播；缺省视为 0（NoOffset） |
| y | 输出(必选) | INT8 / UINT8 / INT32 | shape 同 x |

**属性**：`dtype`(REQUIRED string，输出定点类型；torch.qint8/torch.quint8/torch.qint32)；`axis`(OPTIONAL int，默认 1)。

**广播语义**（aclnn L0 已把 scales/zero_points reshape 成 rank(x)、仅 axis 维 = size 其余为 1）：
- per-tensor：scales 元素数 = 1（标量广播到全部元素）。
- per-channel：scales 元素数 = x.shape[axis]，scale[c] 作用于所有 axis 维索引为 c 的元素。

## 4. 范围裁剪（首版）

- 仅 **per-tensor + per-channel** 两种模式（对应公开 aclnn 契约 axis 语义）。
- **不做** arch35 专属的 per-head、per-channel-nddma 优化布局（记为后续扩展）。
- **排除** arch35/950 专属 fp8 输出（HIFLOAT8/FLOAT8_E5M2/FLOAT8_E4M3FN）——910b/DAV_2201 无 fp8。
- 仅 Tensor 版，不做 Scalar/Inplace。
- RoundMode/DivMode/SqrtMode 固定组合，不移植 950 全模板矩阵。

## 5. dtype 组合（def 声明 30 组，见 op_host/quantize_def.cpp）

复用源仓 aclnn 的 DAV_2201 支持表（`op_api/aclnn_quantize.cpp` GetSocSupportDtypeMap）作为契约真值源：
- x ∈ {FP32, FP16, BF16}；scales ∈ {FP32, BF16}（FP16 已预转 FP32）；
- zero_points ∈ {INT8, UINT8, INT32, BF16, none}；y ∈ {INT8, UINT8, INT32}。
- BF16 一致性：scales 或 zero_points 为 BF16 时，x/scales/zero_points 必须同为 BF16。

**偏差记录**：源仓 DAV_2201 支持表 **不含 FP32 zero_points**（仅 DAV_3510 支持）。本任务复用 aclnn 逐字节真值，
故 910b 首版 zero_points 排除 FP32（任务书候选列表中的 FP32 zp 在 910b 由 aclnn 契约拒绝）。已在 DESIGN/LOG 记录。

## 6. 验收约束

- **GT2（硬门禁）**：`aclnnQuantizeGetWorkspaceSize` / `aclnnQuantize` 两符号可解析、可调用；签入 op_api/aclnn_quantize.h。
- **GT6（硬门禁）**：无 lint/type/codecheck 抑制注释；修根因，不豁免（确需豁免写 GT6_WAIVERS.txt）。
- 精度：按参考算子默认门限（INT 输出 stand_quantize / 逐元素比对）。CPU/torch golden，无 NPU 相对基线。

## 7. 性能目标

软目标（非强制门禁）：ascend910b 上力争 kernel 端到端不明显劣化；无可运行 NPU 相对基线（rung 4），
仅上报绝对 us/op，标注"无基线"。未达标不阻断交付。比较测试（流水线步骤 4）预期为诚实 N/A。
