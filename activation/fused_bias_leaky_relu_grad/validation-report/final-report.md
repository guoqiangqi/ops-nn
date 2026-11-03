# 已有 ST 用例评审

算子：FusedBiasLeakyReluGrad

评审完成度：COMPLETE；设计覆盖：PARTIAL；设备执行：NOT_REQUESTED。

覆盖结论来自公开契约与 CSV 声明，不代表用例已执行或算子精度通过。

| 接口 | 检查项 | 结论 | 说明 |
| --- | --- | --- | --- |
| aclnn | ST.SCENARIO.RANK.0 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 0；aclnn L1 套件存在 rank 0 的具体张量用例，功能已包含；rank 0 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.1 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 1；aclnn L1 套件存在 rank 1 的具体张量用例，功能已包含；rank 1 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.2 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 2；aclnn L1 套件存在 rank 2 的具体张量用例，功能已包含；rank 2 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.3 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 3；aclnn L1 套件存在 rank 3 的具体张量用例，功能已包含；rank 3 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.4 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 4；aclnn L1 套件存在 rank 4 的具体张量用例，功能已包含；rank 4 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.5 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 5；aclnn L1 套件存在 rank 5 的具体张量用例，功能已包含；rank 5 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.6 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 6；aclnn L1 套件存在 rank 6 的具体张量用例，功能已包含；rank 6 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.7 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 7；aclnn L1 套件存在 rank 7 的具体张量用例，功能已包含；rank 7 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.8 | COVERED | 公开契约(spec.yaml inputs.y_grad/features rank_range=[0,8])支持 rank 8；aclnn L1 套件存在 rank 8 的具体张量用例，功能已包含；rank 8 属合法域，异常拒绝不适用。 |
| aclnn | ST.SCENARIO.RANK.HIGH | GAP | spec.yaml inputs rank_range=[0,8] 且 global_constraints rank(broadcast(y_grad,features))<=8，rank>8 超出公开契约；但 CaseSet 仅提供 L1、无 L2 异常用例，且未文档化 rank>8 的具体错误码，拒绝行为无法确认。 |
| aclnn | ST.SCENARIO.RANK.UNKNOWN | GAP | 动态/未知 rank：REQUIREMENTS 对动态 shape 支持自相矛盾（「调用方式」标注 GE 图模式-动态 shape 不支持，而「图模式 IR 定义」写 dynamicCompileStatic=true）；CSV 全为具体 shape，无动态 rank 用例，能力待确认。 |
| aclnn | ST.SCENARIO.SIZE.EMPTY | COVERED | REQUIREMENTS 声明空 Tensor 输出空 Tensor；aclnn L1 存在 6 条含 0 维度的空张量用例(如 L1_501 shape=(0,3))，功能已包含；空张量为合法输入，异常不适用。 |
| aclnn | ST.SCENARIO.SIZE.ONE | COVERED | 该 单元素 shape 区间存在具体用例(见 case_refs，numel 落在区间内)，功能已包含；公开契约未声明 size 上限，异常不适用。 |
| aclnn | ST.SCENARIO.SIZE.SMALL | COVERED | 该 小 shape 区间存在具体用例(见 case_refs，numel 落在区间内)，功能已包含；公开契约未声明 size 上限，异常不适用。 |
| aclnn | ST.SCENARIO.SIZE.MEDIUM | COVERED | 该 中 shape 区间存在具体用例(见 case_refs，numel 落在区间内)，功能已包含；公开契约未声明 size 上限，异常不适用。 |
| aclnn | ST.SCENARIO.SIZE.LARGE | COVERED | 该 大 shape 区间存在具体用例(见 case_refs，numel 落在区间内)，功能已包含；公开契约未声明 size 上限，异常不适用。 |
| aclnn | ST.SCENARIO.SIZE.HUGE | COVERED | 该 超大 shape 区间存在具体用例(见 case_refs，numel 落在区间内)，功能已包含；公开契约未声明 size 上限，异常不适用。 |
| aclnn | ST.SCENARIO.SIZE.DYNAMIC | GAP | 动态 size：REQUIREMENTS 动态 shape 支持声明自相矛盾（GE 图模式-动态 shape 不支持 vs dynamicCompileStatic=true），且 aclnn CSV 全为具体 shape，无动态 size 用例，能力待确认。 |
| aclnn | ST.SCENARIO.DTYPE.BFLOAT16 | GAP | bfloat16 支持状态存在文档冲突：spec.yaml 将其列入 dtype_set 与 supported_combinations，但 REQUIREMENTS §4.3 将 bfloat16 标为未支持、GEIR OpDef 未注册 bfloat16、aclnn §5.2 仅 FLOAT16/FLOAT；套件对 bfloat16 无功能也无异常用例，覆盖无法判定。 |
| aclnn | ST.SCENARIO.DTYPE.BOOL | NOT_APPLICABLE | bool 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.COMPLEX128 | NOT_APPLICABLE | complex128 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.COMPLEX64 | NOT_APPLICABLE | complex64 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.COMPLEX32 | NOT_APPLICABLE | complex32 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.FLOAT16 | COVERED | float16 是公开支持的 dtype，aclnn L1 套件含 304 条 float16 功能用例；异常侧对受支持 dtype 无拒绝义务。 |
| aclnn | ST.SCENARIO.DTYPE.FLOAT32 | COVERED | float32 是公开支持的 dtype，aclnn L1 套件含 302 条 float32 功能用例；异常侧对受支持 dtype 无拒绝义务。 |
| aclnn | ST.SCENARIO.DTYPE.FLOAT64 | GAP | float64 支持状态冲突：spec.yaml 列入 dtype_set/supported_combinations/numerical_tolerance，GEIR OpDef 注册 DT_DOUBLE，但 REQUIREMENTS §4.3/§8.4 明确 kernel 仅实现 float16/float32、DT_DOUBLE 仅接口兼容不实现，aclnn §5.2 仅 FLOAT16/FLOAT；套件对 float64 无功能也无异常用例。 |
| aclnn | ST.SCENARIO.DTYPE.INT16 | NOT_APPLICABLE | int16 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.INT32 | NOT_APPLICABLE | int32 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.INT64 | NOT_APPLICABLE | int64 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.INT8 | NOT_APPLICABLE | int8 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.UINT16 | NOT_APPLICABLE | uint16 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.UINT32 | NOT_APPLICABLE | uint32 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.UINT64 | NOT_APPLICABLE | uint64 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.UINT8 | NOT_APPLICABLE | uint8 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.INT4 | NOT_APPLICABLE | int4 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.UINT1 | NOT_APPLICABLE | uint1 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.HIFLOAT8 | NOT_APPLICABLE | hifloat8 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.FLOAT8_E4M3FN | NOT_APPLICABLE | float8_e4m3fn 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.FLOAT8_E5M2 | NOT_APPLICABLE | float8_e5m2 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.FLOAT8_E8M0 | NOT_APPLICABLE | float8_e8m0 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.FLOAT4_E2M1 | NOT_APPLICABLE | float4_e2m1 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.DTYPE.FLOAT4_E1M2 | NOT_APPLICABLE | float4_e1m2 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| aclnn | ST.SCENARIO.FORMAT.FRACTAL_NZ | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 FRACTAL_NZ；L1 套件 606 条 tensor_formats 全部为 ND，无 FRACTAL_NZ 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.FORMAT.FRACTAL_Z | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 FRACTAL_Z；L1 套件 606 条 tensor_formats 全部为 ND，无 FRACTAL_Z 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.FORMAT.HWCN | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 HWCN；L1 套件 606 条 tensor_formats 全部为 ND，无 HWCN 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.FORMAT.NC1HWC0 | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 NC1HWC0；L1 套件 606 条 tensor_formats 全部为 ND，无 NC1HWC0 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.FORMAT.NCDHW | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 NCDHW；L1 套件 606 条 tensor_formats 全部为 ND，无 NCDHW 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.FORMAT.NCHW | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 NCHW；L1 套件 606 条 tensor_formats 全部为 ND，无 NCHW 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.FORMAT.ND | COVERED | aclnn 公开契约只声明 ND 布局（spec.yaml 输入 layout: ND、输出 layout: ND；REQUIREMENTS copy.md §6 声明 Format: ND），交付 L1 套件 606 条用例 tensor_formats 全部为 ('ND','ND','ND')，ND 布局正向功能覆盖完整（dtype float16/float32、rank 0-8）。 |
| aclnn | ST.SCENARIO.FORMAT.NDC1HWC0 | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 NDC1HWC0；L1 套件 606 条 tensor_formats 全部为 ND，无 NDC1HWC0 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.FORMAT.NDHWC | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 NDHWC；L1 套件 606 条 tensor_formats 全部为 ND，无 NDHWC 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.FORMAT.NHWC | NOT_APPLICABLE | aclnn 公开契约仅声明 ND 布局（spec.yaml 输入/输出 layout: ND；REQUIREMENTS copy.md §6 Format: ND），未声明支持 NHWC；L1 套件 606 条 tensor_formats 全部为 ND，无 NHWC 候选。该格式不在算子受支持的输入域内，正向覆盖不适用；其「不支持格式应拒绝」的覆盖义务由 ST.SCENARIO.EXCEPTION.INVALID_FORMAT 承接。 |
| aclnn | ST.SCENARIO.VALUE.ZERO | COVERED | 精确零值已通过 input_data_ranges 的 (0,0) 固定声明覆盖（y_grad 零 36 行、features 零 23 行），满足 spec extreme_inputs 全零 y_grad/全零 features 及 features==0 归负半轴的要求。 |
| aclnn | ST.SCENARIO.VALUE.POSITIVE | COVERED | 正数范围已覆盖：y_grad 正区间 150 行、features 正区间 138 行；对应 spec B6 features 全正退化 x_grad=scale*y_grad 的场景有正区间声明。 |
| aclnn | ST.SCENARIO.VALUE.NEGATIVE | COVERED | 负数范围已覆盖：y_grad 负区间 128 行、features 负区间 147 行；对应 spec B7 features 全负退化场景有负区间声明。 |
| aclnn | ST.SCENARIO.VALUE.NAN | COVERED | NaN 已覆盖：y_grad 含 NaN 20 行、features 含 NaN 22 行，满足 spec extreme_inputs E1（y_grad 含 NaN）/E2（features 含 NaN）。 |
| aclnn | ST.SCENARIO.VALUE.INF | COVERED | Inf 已覆盖：+inf（y_grad 26 行、features 23 行）与 -inf（y_grad 18 行、features 15 行）均有固定声明，满足 spec E3（y_grad 含 +inf）。 |
| aclnn | ST.SCENARIO.VALUE.EXTREME | COVERED | 类型极值已覆盖：fp16 最大值 65504.0 与最小值 -65504.0、fp32 最大值 3.4028235e+38 与最小值 -3.4028235e+38 均以固定值声明（例如 _L1_028 features=65504.0、_L1_006 features=-3.4028235e+38）。 |
| aclnn | ST.SCENARIO.VALUE.SUBNORMAL | GAP | 次正规数未被显式声明：仅覆盖最小正规数边界 2^-14（fp16 6.103515625e-05）与 2^-126（fp32 1.1754943508e-38）固定值，以及跨零范围端点 2^-15；无指向 (0, 最小正规数) 区间内的次正规数固定值。spec 未强制要求，属待补充的覆盖建议（见 F4）。 |
| aclnn | ST.SCENARIO.VALUE.SIGNED_ZERO | GAP | 正零 +0.0 已覆盖（(0,0) 55 行），但负零 -0.0 未在任何 input_data_ranges 中声明。该检查要求同时引用 +0.0 与 -0.0 的精确零值用例，负零侧缺失（见 F2）。 |
| aclnn | ST.SCENARIO.VALUE.ROUNDING | COVERED | 存在精度/舍入敏感值：最小正规数 2^-14（fp16）与 2^-126（fp32）、以及 0.5、2^-7=0.0078125 等精确可表示值被声明，可覆盖下溢边界的舍入行为。鉴于无独立“舍入”场景标签，此为基于敏感值存在的语义判断。 |
| aclnn | ST.SCENARIO.VALUE.OVERFLOW | COVERED | 溢出边界已覆盖：fp16 最大可表示值 65504.0、fp32 最大 3.4028235e+38 以固定值声明，且 ±inf（溢出结果）亦有声明；对应 spec E6 fp16 上溢边界的值 60000.0 亦存在。下溢（次正规数侧）与 SUBNORMAL 缺口同源。 |
| aclnn | ST.SCENARIO.VALUE.SPECIAL_COMBINATIONS | COVERED | 特殊值与普通值组合已覆盖：如 NaN y_grad + 负区间 features（_L1_128/184）、+inf y_grad + 负区间 features（_L1_039）、零 y_grad + 负区间 features（_L1_001）、-inf features + 负 y_grad（_L1_003）。 |
| aclnn | ST.SCENARIO.STRUCT.ZERO_AXIS | COVERED | 空 Tensor（含零长度维度）为公开支持的正常输入（README 明确支持空 Tensor、spec 边界含空 Tensor+空 Tensor→空输出），aclnn L1 有 6 条零长度维度用例，功能已覆盖；空输入为受支持的正常值，无拒绝预期，异常不适用。 |
| aclnn | ST.SCENARIO.STRUCT.SINGLETON | COVERED | 含长度为1的维度是广播规则的组成部分（spec 边界 [1,N]+[M,N]），aclnn L1 含大量 singleton 维度用例，功能已覆盖；长度为1维度为正常值，异常不适用。 |
| aclnn | ST.SCENARIO.STRUCT.MULTIPLE_INPUTS | COVERED | 算子固定为双 Tensor 输入（yGrad、features），aclnn L1 全部 606 行均含 2 输入 + 1 输出，多输入功能已覆盖；无对应异常场景。 |
| aclnn | ST.SCENARIO.STRUCT.MIXED_RANK | COVERED | 输入 Rank 不一致（ndim 不同广播）是公开支持的能力（spec rank 0-8、边界含标量广播），aclnn L1 有 95 条 mixed rank 用例，功能已覆盖；合法广播无异常。 |
| aclnn | ST.SCENARIO.STRUCT.MIXED_SHAPE | DEFECT | 输入 Shape 不一致包含两类：广播兼容（正常）与广播不兼容（应报 shape_mismatch）。aclnn L1 覆盖了广播兼容功能用例（111 条），但广播不合法→shape_mismatch 拒绝（spec 边界 B5）无任何 L2 用例覆盖，异常侧缺失。 |
| aclnn | ST.SCENARIO.STRUCT.MIXED_DTYPE | DEFECT | y_grad 与 features dtype 必须相同（README 约束、spec 错误码 dtype_not_supported），dtype 不一致为不支持输入，应触发拒绝；功能侧不适用，但拒绝用例缺失（0 条 mixed dtype 用例，无 L2）。 |
| aclnn | ST.SCENARIO.STRUCT.OPTIONAL_ABSENT | DEFECT | y_grad/features 均为 REQUIRED 输入（OpDef ParamType REQUIRED），缺省/None 输入非合法功能；spec 错误码含 null_input，空指针拒绝应被验证，但无任何 L2 null_input 拒绝用例。 |
| aclnn | ST.SCENARIO.STRUCT.TENSORLIST | NOT_APPLICABLE | 算子接口无 TensorList 输入（仅 yGrad/features 两个 Tensor 与 negativeSlope/scale 两个标量属性），TensorList 场景不涉及。 |
| aclnn | ST.SCENARIO.STRUCT.SCALAR_TENSOR | COVERED | 0 维 Tensor（rank=0 标量）为公开支持输入（spec rank_range [0,8]、边界含 0D 标量广播），aclnn L1 有 87 条 rank=0 用例，功能已覆盖；0 维为正常值，异常不适用。 |
| aclnn | ST.SCENARIO.STRUCT.SCALAR | NOT_APPLICABLE | negativeSlope/scale 为 OpDef 属性（Attr FLOAT），非独立 host scalar 输入参数；CSV 中 scalar_dtypes/scalar_data_ranges 列为空，无 host scalar 参数场景，属性值域由 SCALAR_BOUNDS 项核对。 |
| aclnn | ST.SCENARIO.STRUCT.ATTRIBUTES | COVERED | negativeSlope/scale 为算子属性（OpDef OPTIONAL Attr），aclnn L1 全部 606 行均携带这两个属性，属性配置功能已覆盖；属性为正常配置，异常不适用。 |
| aclnn | ST.SCENARIO.PARAM.OPTIONAL_PRESENT | DEFECT | negativeSlope/scale 为 OPTIONAL 属性（默认 0.2 与 sqrt(2)）。可选参数显式存在的用例齐全，但省略参数走默认值、以及显式存在与默认值等价性未被验证（present 606/absent 0），等价性义务缺失。 |
| aclnn | ST.SCENARIO.PARAM.LIST_EMPTY | NOT_APPLICABLE | 算子无 TensorList 输入，空列表场景不涉及。 |
| aclnn | ST.SCENARIO.PARAM.LIST_LENGTH | NOT_APPLICABLE | 算子无 TensorList 输入，列表长度上下界场景不涉及。 |
| aclnn | ST.SCENARIO.PARAM.LIST_MEMBERS | NOT_APPLICABLE | 算子无 TensorList 输入，列表成员组合约束场景不涉及。 |
| aclnn | ST.SCENARIO.PARAM.SCALAR_BOUNDS | DEFECT | negativeSlope/scale 为浮点属性，spec 声明 machine_constraint float_in_range [-1e38,1e38]。aclnn 用例属性取值均为有限小值（max\|negativeSlope\|≈9.98、max\|scale\|≈99.65），未覆盖 ±1e38 声明边界，也未覆盖 +inf/-inf/nan 特殊值；特殊值预期行为资料未说明，保留证据缺口。 |
| aclnn | ST.SCENARIO.PARAM.ATTR_DEFAULT | DEFECT | negativeSlope 默认 0.2、scale 默认 1.414213562373。显式默认值用例存在（如 L1_011），但省略属性走默认的形态不存在（absent 0），默认值等价性（省略==显式默认）无法验证。 |
| aclnn | ST.SCENARIO.PARAM.ATTR_ENUM | NOT_APPLICABLE | negativeSlope/scale 为连续浮点属性，无枚举取值，枚举合法/非法值场景不涉及。 |
| aclnn | ST.SCENARIO.PARAM.ATTR_COMBINATIONS | COVERED | negativeSlope 与 scale 为两个独立浮点属性，无文档化互斥约束；aclnn L1 两属性独立取值组合（如 scale=0.0 退化、ns=0/1 退化），组合功能已覆盖；无互斥/非法组合，异常不适用。 |
| aclnn | ST.SCENARIO.PARAM.CROSS_PARAM | DEFECT | 跨参数约束为：y_grad/features dtype 相同、shape 广播兼容、x_grad 取广播结果与同 dtype。aclnn L1 覆盖了合法跨参数依赖（同 dtype + 广播），但约束冲突（dtype 不一致、广播不兼容）的拒绝未覆盖（无 L2）。 |
| aclnn | ST.SCENARIO.PARAM.VALUE_DEPEND | NOT_APPLICABLE | 输出形状仅由两输入 shape 广播决定，negativeSlope/scale 只影响数值不影响形状，无 ValueDepend/数值影响输出形状场景。 |
| aclnn | ST.SCENARIO.LAYOUT.CONTIGUOUS | COVERED | 公开契约(spec.yaml layout=ND、REQUIREMENTS Format=ND)仅支持连续 ND 布局；aclnn 606 条用例 tensor_formats 全为 ('ND','ND','ND')，功能已包含；连续为唯一公开布局，异常不适用。 |
| aclnn | ST.SCENARIO.LAYOUT.NONCONTIGUOUS | NOT_APPLICABLE | 非连续/转置：公开契约仅声明连续 ND 布局(spec.yaml layout=ND、REQUIREMENTS Format=ND)，未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 相关列，该项不涉及。 |
| aclnn | ST.SCENARIO.LAYOUT.STRIDES | NOT_APPLICABLE | 零/特殊 stride：公开契约仅声明连续 ND 布局(spec.yaml layout=ND、REQUIREMENTS Format=ND)，未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 相关列，该项不涉及。 |
| aclnn | ST.SCENARIO.LAYOUT.OFFSET | NOT_APPLICABLE | 非零 storage offset：公开契约仅声明连续 ND 布局(spec.yaml layout=ND、REQUIREMENTS Format=ND)，未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 相关列，该项不涉及。 |
| aclnn | ST.SCENARIO.LAYOUT.ALIGNMENT | NOT_APPLICABLE | 对齐/非对齐边界：公开契约仅声明连续 ND 布局(spec.yaml layout=ND、REQUIREMENTS Format=ND)，未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 相关列，该项不涉及。 |
| aclnn | ST.SCENARIO.LAYOUT.STORAGE_BOUNDS | NOT_APPLICABLE | 物理存储与逻辑 Shape 边界：公开契约仅声明连续 ND 布局(spec.yaml layout=ND、REQUIREMENTS Format=ND)，未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 相关列，该项不涉及。 |
| aclnn | ST.SCENARIO.OUTPUT.MULTIPLE | NOT_APPLICABLE | 该算子仅有一个输出 x_grad（spec.yaml outputs 仅列 x_grad，CSV output_tensor_indexes=(2,)），无多输出，多输出全部比较不适用。 |
| aclnn | ST.SCENARIO.OUTPUT.INPLACE | NOT_APPLICABLE | spec.yaml 声明 aliasing: none，输出 x_grad 为独立张量（CSV 中三个张量视图互相独立），无原地/别名语义，不适用。 |
| aclnn | ST.SCENARIO.OUTPUT.OPTIONAL | NOT_APPLICABLE | 输出 x_grad 为唯一且必选输出（spec.yaml outputs 无 optional 标记），无可选输出/TensorList，不适用。 |
| aclnn | ST.SCENARIO.OUTPUT.SHAPE_DTYPE | COVERED | 输出 shape/dtype 关系已验证：对全部 606 行按 numpy 广播计算，x_grad.shape=broadcast(y_grad,features) 与 x_grad.dtype=y_grad.dtype=features.dtype 均无 1 例失配。 |
| aclnn | ST.SCENARIO.OUTPUT.ORACLE | COVERED | golden 参数顺序与参考实现一致：cpu_golden 的 _fused_bias_leaky_relu_grad_golden(y_grad, features, **kwargs) 按位接收 y_grad、features 并取 negative_slope/scale，计算 coef=where(features>0,1,negative_slope)、tmp=y_grad*coef、dst=tmp*scale，与 spec math_semantics 公式一致（先向量乘再加标量 scale，fp16/bf16 先升 fp32）。 |
| aclnn | ST.SCENARIO.OUTPUT.TOLERANCE | DEFECT | aclnn 606 条 L1 行的 precision_tolerances 与 absolute_precision 列全为空，未声明逐例容差，而 spec numerical_tolerance.per_dtype 要求 float16 rtol/atol=1e-3、float32 rtol/atol=1e-5，kernel 套件已按该标准声明（见 F3）。 |
| aclnn | ST.SCENARIO.EXCEPTION.INVALID_RANK | GAP | spec.yaml 声明输入 rank_range=[0,8]（第27/35行），rank>8 或负 rank 应被拒绝；aclnn L1 套件（606 条，仅 L1）中 rank 落在 0-8（aclnn）/1-5（kernel），无 rank 越界拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.INVALID_SHAPE | GAP | spec.yaml boundary_conditions 声明「广播不合法→报错 shape_mismatch」（第131-133行），error_codes 含 shape_mismatch（第17行），REQUIREMENTS §5.3 约束 shape 须满足 numpy 广播；aclnn L1 套件（606 条，仅 L1）仅有正向广播，无 y_grad/features 广播冲突（如 [2,3] vs [2,4]）拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.INVALID_DTYPE | GAP | spec.yaml error_codes 含 dtype_not_supported（第16行），dtype_policy 只含同类 dtype 组合（第75-81行），REQUIREMENTS §4.3 声明仅 float16/float32（float64/bfloat16/int8 不支持）；aclnn L1 套件（606 条，仅 L1）无非法 dtype（int8/float64/bfloat16 或混合 dtype）拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.INVALID_FORMAT | GAP | TEST.md §5.1 规划 L2 异常用例含「不支持 format」（第177行），spec.yaml 仅声明 ND layout；aclnn L1 606 条 tensor_formats 全部为 ND，无非 ND format（如 FRACTAL_NZ/NDC1HWC0）拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.MISSING_REQUIRED | GAP | spec.yaml error_codes 含 null_input（第15行），空指针/缺失必选参数应被拒绝；aclnn L1 套件（606 条，仅 L1）无 y_grad 或 features 为 null/缺失的用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.INVALID_SCALAR_ATTR | GAP | spec.yaml 声明 negative_slope/scale machine_constraint float_in_range [-1.0e38, 1.0e38]（第40-56行）；aclnn L1 属性实测 negativeSlope∈[-9.984,9.972]、scale∈[-9.928,99.652]，未触及 ±1e38 边界，也无域外值拒绝用例；kernel L1 仅 4 组固定属性组合。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.RELATION_CONFLICT | GAP | REQUIREMENTS §5.3 类型约束声明 yGrad 与 features dtype 必须相同（第175-177行），shape 须满足 numpy 广播；aclnn L1 套件（606 条，仅 L1）无 dtype 不一致或广播不兼容等参数关系冲突拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.SINGLE_MUTATION | GAP | 异常用例应采用单因素变异并保留有效 baseline；aclnn L1 套件（606 条，仅 L1）仅含正向功能用例，无单因素非法变异 + 有效 baseline 对照的异常用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.EXPECTED_DIAGNOSTIC | GAP | spec.yaml 声明 error_codes null_input/dtype_not_supported/shape_mismatch，异常用例应包含预期诊断（错误码/日志）；aclnn L1 套件（606 条，仅 L1）无任何带预期诊断的用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.ERROR_MATCH | GAP | 异常用例应验证实际错误码/日志与预期匹配；aclnn L1 套件（606 条，仅 L1）无错误码或日志与预期匹配的用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.EXCEPTION.STAGE | GAP | 异常用例应区分应拒绝的阶段（框架/InferShape/算子内）及未进入算子的情形；aclnn L1 套件（606 条，仅 L1）无此类区分用例。 检索范围：runtime-evidence/st-design/interfaces/aclnn/L1.csv 全部 606 条，全为 ND、float16/float32、同 dtype、可广播 shape、属性在声明域内的正向用例，无任何拒绝用例。 |
| aclnn | ST.SCENARIO.LEVEL.L0 | DEFECT | TEST.md §5.1 规划 L0（22 条门槛用例），但本次仅交付 L1，L0 层级完全缺失。 |
| aclnn | ST.SCENARIO.LEVEL.L1 | COVERED | aclnn L1 已交付 606 行用例，覆盖功能组合多样性。 |
| aclnn | ST.SCENARIO.LEVEL.L2 | DEFECT | TEST.md §5.1 规划 L2（20 条异常用例），但本次仅交付 L1，L2 异常拒绝层级完全缺失。 |
| aclnn | ST.SCENARIO.COVERAGE.DECLARED | DEFECT | spec.yaml 声明的边界/极端/退化场景大部分在 L1 有映射（广播、空 Tensor、正负零、ns=0/1、scale=0、tensor 内 NaN/Inf），但广播不合法→shape_mismatch 拒绝（边界 B5）依赖 L2，映射不完整。 |
| aclnn | ST.SCENARIO.COVERAGE.LARGE | COVERED | aclnn L1 保留了 large/huge 大 case（shape 统计 large 59 条、huge 99 条，如 L1_088 单维 2102304319 元素），大 case 覆盖已保留；运行未执行，实行为未验证。 |
| aclnn | ST.SCENARIO.VALUE.POSITIVE_ZERO | COVERED | 正零 +0.0 已覆盖：input_data_ranges 中存在 (0,0) 固定声明 55 行（POSITIVE_ZERO_FIXED），如 _L1_001 y_grad=(0,0)。 |
| aclnn | ST.SCENARIO.VALUE.NEGATIVE_ZERO | GAP | 负零 -0.0 未覆盖：input_data_ranges 中无任何 -0.0 的固定值或显式边界声明（仅出现 -0.01、-0.001 等负区间端点），负零符号位语义缺失（见 F2）。 |
| aclnn | ST.SCENARIO.GEIR.UNKNOWN_DIM | GAP | 该检查要求覆盖 GEIR 动态 shape 的「-1 未知维度」（单输入某维以 -1 表示未知长度、编译期填充具体值）。现有 CaseSet 仅 aclnn/L1 一层：tensor_view_shapes 共 529 个不同取值、606 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.aclnn.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| aclnn | ST.SCENARIO.GEIR.UNKNOWN_RANK | GAP | 该检查要求覆盖 GEIR 动态 shape 的「[-2] 未知 Rank」（单输入 rank 未知、以 [-2] 占位）。现有 CaseSet 仅 aclnn/L1 一层：tensor_view_shapes 共 529 个不同取值、606 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.aclnn.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| aclnn | ST.SCENARIO.GEIR.PARTIAL_DIM | GAP | 该检查要求覆盖 GEIR 动态 shape 的「单输入已知维度 × -1」（部分维已知、部分维为 -1）。现有 CaseSet 仅 aclnn/L1 一层：tensor_view_shapes 共 529 个不同取值、606 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.aclnn.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| aclnn | ST.SCENARIO.GEIR.MIXED_INPUT_DIM | GAP | 该检查要求覆盖 GEIR 动态 shape 的「正常 shape 输入 × -1 shape 输入」（两输入一个为具体 shape、一个含 -1）。现有 CaseSet 仅 aclnn/L1 一层：tensor_view_shapes 共 529 个不同取值、606 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.aclnn.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| aclnn | ST.SCENARIO.GEIR.MIXED_INPUT_RANK | GAP | 该检查要求覆盖 GEIR 动态 shape 的「正常 shape 输入 × [-2] 输入」。现有 CaseSet 仅 aclnn/L1 一层：tensor_view_shapes 共 529 个不同取值、606 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.aclnn.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| aclnn | ST.SCENARIO.GEIR.MIXED_DYNAMIC | GAP | 该检查要求覆盖 GEIR 动态 shape 的「-1 输入 × [-2] 输入及正常 shape 组合」。现有 CaseSet 仅 aclnn/L1 一层：tensor_view_shapes 共 529 个不同取值、606 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.aclnn.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| aclnn | ST.IMPL.AXES | COVERED | aclnn 用例覆盖 rank 0-8 与广播、及同规模不同轴分布三条轴路径。rank 分布 0(4)/1(201)/2(102)/3(90)/4(103)/5(84)/6(6)/7(7)/8(9)，广播 111 例。实现 FindSplitAxis 自最内维扫描切分轴，ComputeStrides 对广播轴置 stride=0。同规模不同轴分布由大用例 1 维 2102304319 与多维(3,332,853459, shape-statistics)同时见证。rank 6/7/8 各 6/7/9 例覆盖高维轴。 |
| aclnn | ST.IMPL.CORE_COUNTS | GAP | 单核(小 shape,如 1-1024 元素)与多核(超大 1 维 2.1e9 元素)两侧输入均已声明，因此单核/多核质性覆盖成立。但实现 num_cores=min(total_tiles,coreNum)，total_tiles=outer_count*a_o 中 a_o 依赖 per_buf_elems=(ubSize/3 对齐32B)/4，coreNum 由 GetCoreNumAiv() 运行时获取；platform 参数 coreNum(GetCoreNumAiv) 与 ubSize(GetCoreMemSize UB) 均为运行时获取，冻结源码未给出 arch35(Ascend950) 数值，无法推导切分阈值两侧/核数切换阈值/尾块精确大小。故『核数切换阈值两侧』『少量多核』『达到可用核数』的精确见证无法确认，本项保留 GAP。 |
| aclnn | ST.IMPL.CORE_PARTITION | GAP | 核间均分(tiles_main=total_tiles/num_cores)与余数/尾核(cores_tail=total_tiles%num_cores)由 total_tiles 与 num_cores 共同决定；platform 参数 coreNum(GetCoreNumAiv) 与 ubSize(GetCoreMemSize UB) 均为运行时获取，冻结源码未给出 arch35(Ascend950) 数值，无法推导切分阈值两侧/核数切换阈值/尾块精确大小。用例含多样 shape，可令 total_tiles 变化，但具体哪个用例产生 cores_tail>0 的普通核/尾核工作量差异无法在不猜核数前提下确认，本项保留 GAP。 |
| aclnn | ST.IMPL.CORE_LOOPS | GAP | 核内循环按 GetCoreRange(start,end) 展开，循环次数由每核 tile 数决定(尾核 tiles_main+1，其余 tiles_main)。小 shape 为不足/恰好一轮，超大 shape 为多轮；但『多轮整除 vs 多轮加尾轮』『普通核与尾核分别的循环边界』依赖 tile 分配，platform 参数 coreNum(GetCoreNumAiv) 与 ubSize(GetCoreMemSize UB) 均为运行时获取，冻结源码未给出 arch35(Ascend950) 数值，无法推导切分阈值两侧/核数切换阈值/尾块精确大小，本项保留 GAP。 |
| aclnn | ST.IMPL.TAILS | GAP | 尾块长度 a_i_tail=(max_bro_shape[split.axis]%a_i>0 ? rem : a_i)，a_i=per_buf_elems/inner 依赖 ubSize；GetUBSplitRange 在 a_o_off==a_o-1 处取 a_i_tail。大 shape 会触发切分与可能有尾块，但精确『最小尾块/接近整块尾块/无尾块(rem==0)』见证依赖 ubSize，platform 参数 coreNum(GetCoreNumAiv) 与 ubSize(GetCoreMemSize UB) 均为运行时获取，冻结源码未给出 arch35(Ascend950) 数值，无法推导切分阈值两侧/核数切换阈值/尾块精确大小，本项保留 GAP。 |
| aclnn | ST.IMPL.DISPATCH | COVERED | 可达 TilingKey 为 RANK_4(rank<=4)与 RANK_8(rank>4)，dtype 分派 float32 直接计算 vs float16 Cast 路径，另有空 tensor HandleEmptyTensor 分支。aclnn rank<=4 有 500 例、rank>4 有 106 例(含 rank6/7/8 各 6/7/9 例)；float16 304 例、float32 302 例；空 tensor 6 例。三条分派两侧均有见证。 |
| aclnn | ST.IMPL.INTERACTIONS | GAP | 跨路径交叉中，dtype×rank(fp16 rank8、fp32 大 shape)、广播×dtype 等组合已有声明见证；但『多核×尾轮』『尾核×尾轮』等需已知 tile 分配，platform 参数 coreNum(GetCoreNumAiv) 与 ubSize(GetCoreMemSize UB) 均为运行时获取，冻结源码未给出 arch35(Ascend950) 数值，无法推导切分阈值两侧/核数切换阈值/尾块精确大小，无法确认具体交叉组合被声明情形，本项保留 GAP。 |
| aclnn | ST.SCENARIO.SHAPE.DISTRIBUTION | COVERED | shape-statistics.json 统计完整可解析：aclnn 输入/输出各 606 条 complete，无 unknown/invalid/absent/disabled；空=6、one=24、small=216、medium=202、large=59、huge=99，逐参数(tensor[0/1/2])分布均已核对。 |
| aclnn | ST.SCENARIO.SHAPE.INT32 | GAP | int32 索引容量边界(2147483646/2147483647/2147483648)：公开契约未声明该上限；shape-statistics 见证单维最大 2102304319(<2^31-1)、逻辑字节存在 >2^31 值(如 2944323388)，但无 T-1/T/T+1 精确边界用例，公开容量上限无法确认。 |
| aclnn | ST.SCENARIO.SHAPE.FOUR_G_ELEMENTS | GAP | 4G 元素边界(4294967295/4294967296/4294967297)：公开契约未声明该上限；最大 numel 约 2.1e9(2102304319)<2^32，无 4G 边界用例，公开容量上限无法确认。 |
| aclnn | ST.SCENARIO.SHAPE.FOUR_G_BYTES | GAP | 4GiB 字节边界(4294967296 字节)：公开契约未声明该上限；float16 最大逻辑字节约 4.2e9(下侧)、float32 有 >4GiB 用例，但无精确 4GiB T-1/T/T+1 边界，公开容量上限无法确认。 |
| aclnn | ST.SCENARIO.FORMAT.NCL | NOT_APPLICABLE | 本算子为通用逐元素广播梯度算子（任意 N-D shape，rank 0-8），公开契约（spec.yaml 输入/输出、REQUIREMENTS copy.md §4.2）不含 N/C/L（batch/channel/length）逻辑布局语义，无 N/C/L 维度约束或拒绝预期，NCL 布局语义不涉及。 |
| aclnn | ST.SCENARIO.GEIR.CAST_CHAIN | GAP | 该检查要求核对图通路中 Cast→FusedBiasLeakyReluGrad 链路的声明与用例。交付资料：torchair 为自动生成的 GE raw op（torchair snippet 直接 CopyFrom 输入 desc，无专用 converter）；req_analysis.md §6.7/§6.8 明确无融合 PASS、无独立框架注册文件、无专用 converter。既无 Cast 链路插件声明，也无对应用例；源 dtype（spec.yaml dtype_set 含 float64/bfloat16）经 Cast 转换到算子实际支持 dtype（float16/float32）的场景缺少公开支持声明与覆盖。缺 Cast 插件/能力资料，保留 GAP。 |
| kernel | ST.SCENARIO.RANK.0 | GAP | 算子公开 rank_range=[0,8] 支持 rank 0，但 kernel L1(100 条)仅覆盖 rank 1–5，缺少 rank 0 用例，覆盖缺失（能力支持但未验证）。 |
| kernel | ST.SCENARIO.RANK.1 | COVERED | 公开 rank_range=[0,8]；kernel L1 存在 rank 1 用例(见 case_refs)，功能已包含；rank 1 合法，异常不适用。 |
| kernel | ST.SCENARIO.RANK.2 | COVERED | 公开 rank_range=[0,8]；kernel L1 存在 rank 2 用例(见 case_refs)，功能已包含；rank 2 合法，异常不适用。 |
| kernel | ST.SCENARIO.RANK.3 | COVERED | 公开 rank_range=[0,8]；kernel L1 存在 rank 3 用例(见 case_refs)，功能已包含；rank 3 合法，异常不适用。 |
| kernel | ST.SCENARIO.RANK.4 | COVERED | 公开 rank_range=[0,8]；kernel L1 存在 rank 4 用例(见 case_refs)，功能已包含；rank 4 合法，异常不适用。 |
| kernel | ST.SCENARIO.RANK.5 | COVERED | 公开 rank_range=[0,8]；kernel L1 存在 rank 5 用例(见 case_refs)，功能已包含；rank 5 合法，异常不适用。 |
| kernel | ST.SCENARIO.RANK.6 | GAP | 算子公开 rank_range=[0,8] 支持 rank 6，但 kernel L1(100 条)仅覆盖 rank 1–5，缺少 rank 6 用例，覆盖缺失（能力支持但未验证）。 |
| kernel | ST.SCENARIO.RANK.7 | GAP | 算子公开 rank_range=[0,8] 支持 rank 7，但 kernel L1(100 条)仅覆盖 rank 1–5，缺少 rank 7 用例，覆盖缺失（能力支持但未验证）。 |
| kernel | ST.SCENARIO.RANK.8 | GAP | 算子公开 rank_range=[0,8] 支持 rank 8，但 kernel L1(100 条)仅覆盖 rank 1–5，缺少 rank 8 用例，覆盖缺失（能力支持但未验证）。 |
| kernel | ST.SCENARIO.RANK.HIGH | GAP | spec.yaml rank(broadcast(y_grad,features))<=8，rank>8 越界；kernel CaseSet 无 L2 异常用例，拒绝路径未覆盖，能力标记为不支持。 |
| kernel | ST.SCENARIO.RANK.UNKNOWN | GAP | 动态/未知 rank：REQUIREMENTS 对动态 shape 支持自相矛盾（「调用方式」标注 GE 图模式-动态 shape 不支持，而「图模式 IR 定义」写 dynamicCompileStatic=true）；CSV 全为具体 shape，无动态 rank 用例，能力待确认。 |
| kernel | ST.SCENARIO.SIZE.EMPTY | GAP | REQUIREMENTS 声明空 Tensor 输出空 Tensor，但 kernel L1(100 条) 无任何 0 维度空张量用例，空张量边界在 kernel 接口未覆盖。 |
| kernel | ST.SCENARIO.SIZE.ONE | COVERED | kernel L1 存在 numel=1 用例(fblrg_float16_s1d_018 shape=(1,))，功能已包含。 |
| kernel | ST.SCENARIO.SIZE.SMALL | COVERED | kernel L1 存在 94 条 small 区间用例(如 fblrg_float16_s2d_001 numel=32)，功能已包含。 |
| kernel | ST.SCENARIO.SIZE.MEDIUM | COVERED | kernel L1 存在 4 条 medium 用例(如 fblrg_float16_s2d_005 numel=4096)，功能已包含。 |
| kernel | ST.SCENARIO.SIZE.LARGE | GAP | kernel L1(100 条) 最大 numel=16384(512 单维)，无 大 shape(1048577-16777216) 用例；公开契约未声明 size 上限，大 shape(1048577-16777216) 覆盖缺失。 |
| kernel | ST.SCENARIO.SIZE.HUGE | GAP | kernel L1(100 条) 最大 numel=16384(512 单维)，无 超大 shape(>16777216) 用例；公开契约未声明 size 上限，超大 shape(>16777216) 覆盖缺失。 |
| kernel | ST.SCENARIO.SIZE.DYNAMIC | GAP | 动态 size：REQUIREMENTS 动态 shape 支持声明自相矛盾，kernel CSV 全为具体 shape，无动态 size 用例，能力待确认。 |
| kernel | ST.SCENARIO.DTYPE.BFLOAT16 | GAP | bfloat16 支持状态存在文档冲突：spec.yaml 将其列入 dtype_set 与 supported_combinations，但 REQUIREMENTS §4.3 将 bfloat16 标为未支持、GEIR OpDef 未注册 bfloat16、aclnn §5.2 仅 FLOAT16/FLOAT；套件对 bfloat16 无功能也无异常用例，覆盖无法判定。 |
| kernel | ST.SCENARIO.DTYPE.BOOL | NOT_APPLICABLE | bool 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.COMPLEX128 | NOT_APPLICABLE | complex128 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.COMPLEX64 | NOT_APPLICABLE | complex64 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.COMPLEX32 | NOT_APPLICABLE | complex32 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.FLOAT16 | COVERED | float16 是公开支持的 dtype，kernel L1 套件含 24 条 float16 功能用例；异常侧对受支持 dtype 无拒绝义务。 |
| kernel | ST.SCENARIO.DTYPE.FLOAT32 | COVERED | float32 是公开支持的 dtype，kernel L1 套件含 76 条 float32 功能用例；异常侧对受支持 dtype 无拒绝义务。 |
| kernel | ST.SCENARIO.DTYPE.FLOAT64 | GAP | float64 支持状态冲突：spec.yaml 列入 dtype_set/supported_combinations/numerical_tolerance，GEIR OpDef 注册 DT_DOUBLE，但 REQUIREMENTS §4.3/§8.4 明确 kernel 仅实现 float16/float32、DT_DOUBLE 仅接口兼容不实现，aclnn §5.2 仅 FLOAT16/FLOAT；套件对 float64 无功能也无异常用例。 |
| kernel | ST.SCENARIO.DTYPE.INT16 | NOT_APPLICABLE | int16 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.INT32 | NOT_APPLICABLE | int32 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.INT64 | NOT_APPLICABLE | int64 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.INT8 | NOT_APPLICABLE | int8 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.UINT16 | NOT_APPLICABLE | uint16 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.UINT32 | NOT_APPLICABLE | uint32 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.UINT64 | NOT_APPLICABLE | uint64 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.UINT8 | NOT_APPLICABLE | uint8 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.INT4 | NOT_APPLICABLE | int4 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.UINT1 | NOT_APPLICABLE | uint1 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.HIFLOAT8 | NOT_APPLICABLE | hifloat8 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.FLOAT8_E4M3FN | NOT_APPLICABLE | float8_e4m3fn 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.FLOAT8_E5M2 | NOT_APPLICABLE | float8_e5m2 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.FLOAT8_E8M0 | NOT_APPLICABLE | float8_e8m0 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.FLOAT4_E2M1 | NOT_APPLICABLE | float4_e2m1 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.DTYPE.FLOAT4_E1M2 | NOT_APPLICABLE | float4_e1m2 未列入任何公开支持声明，本算子不支持该 dtype，功能覆盖不适用；套件仅提供 L1，未见该 dtype 的 L2 拒绝用例。 |
| kernel | ST.SCENARIO.FORMAT.FRACTAL_NZ | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 FRACTAL_NZ 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.FORMAT.FRACTAL_Z | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 FRACTAL_Z 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.FORMAT.HWCN | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 HWCN 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.FORMAT.NC1HWC0 | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 NC1HWC0 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.FORMAT.NCDHW | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 NCDHW 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.FORMAT.NCHW | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 NCHW 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.FORMAT.ND | COVERED | kernel 公开契约为位置化 OpDef + 连续张量（REQUIREMENTS copy.md §6 声明 Format: ND），交付 L1 套件 100 条用例 input_formats/output_formats 全部为 ND；Kernel ST 约定仅连续 layout，不要求 stride/offset 用例。 |
| kernel | ST.SCENARIO.FORMAT.NDC1HWC0 | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 NDC1HWC0 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.FORMAT.NDHWC | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 NDHWC 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.FORMAT.NHWC | NOT_APPLICABLE | kernel ST 约定仅连续 ND 张量（REQUIREMENTS copy.md §6 Format: ND），不支持 NHWC 等非连续存储格式；L1 套件 100 条 input_formats/output_formats 全部为 ND。Kernel ST 不要求 stride/offset 与非连续格式用例，其缺失不构成 kernel 缺陷。 |
| kernel | ST.SCENARIO.VALUE.ZERO | DEFECT | kernel 无精确零值用例：全部 100 条 L1 行 input_data_ranges 均为 ((-1,1),(-10,10)) 跨零范围，未声明 (0,0) 固定零，spec E4/E5 全零 y_grad/features 与 B8 features 含零（features==0 归负半轴）的必要边界在 kernel 侧未单独覆盖（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.POSITIVE | DEFECT | kernel 无全正范围用例：全部 100 行均为跨零范围，未声明 y_grad 或 features 的全正区间，spec B6 features 全正（退化 x_grad=scale*y_grad）在 kernel 侧缺确定性覆盖（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.NEGATIVE | DEFECT | kernel 无全负范围用例：全部 100 行均为跨零范围，未声明全负区间，spec B7 features 全负（退化 x_grad=scale*negative_slope*y_grad）缺确定性覆盖（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.NAN | DEFECT | kernel 无 NaN 用例：全部 100 行为跨零随机范围，未声明 NaN，spec E1/E2 NaN 传播在 kernel 侧未覆盖（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.INF | DEFECT | kernel 无 Inf 用例：全部 100 行为跨零随机范围，未声明 ±Inf，spec E3 y_grad 含 +inf 在 kernel 侧未覆盖（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.EXTREME | GAP | kernel 无类型极值用例，全部 100 行为跨零随机范围。spec 未将类型最小/最大值列为强制边界（E6 使用 60000.0），故为待确认的覆盖缺口而非明确契约违反，归入 kernel 数值覆盖缺口（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.SUBNORMAL | GAP | kernel 无次正规数用例，全部 100 行为跨零随机范围；spec 未强制要求次正规数覆盖，属待补充建议（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.SIGNED_ZERO | GAP | kernel 无 ±0.0 符号位用例，全部 100 行为跨零随机范围，无法证明 +0.0/-0.0 符号位语义；spec 未强制要求，保留 GAP（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.ROUNDING | GAP | kernel 无精度/舍入敏感值用例，全部 100 行为跨零随机范围；spec 未定义明确舍入场景，保留 GAP（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.OVERFLOW | DEFECT | kernel 无上溢/下溢边界用例，全部 100 行为跨零随机范围；spec E6 fp16 上溢边界（y_grad=60000.0）未在 kernel 侧覆盖，且无 ±inf 溢出结果用例（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.SPECIAL_COMBINATIONS | GAP | kernel 无特殊值与普通值组合用例（无 NaN/Inf/零等特殊值声明），全部 100 行为跨零随机范围，故组合覆盖随之缺失（见 F1）。 |
| kernel | ST.SCENARIO.STRUCT.ZERO_AXIS | DEFECT | 空 Tensor（零长度维度）为公开支持的正常输入（README 支持空 Tensor），但 kernel L1 无任何空 Tensor/零长度维度用例，kernel 通路空 Tensor 能力未覆盖。 |
| kernel | ST.SCENARIO.STRUCT.SINGLETON | COVERED | 含长度为1的维度是广播规则组成部分，kernel L1 含 (1,) 形状的 singleton 用例，功能已覆盖。 |
| kernel | ST.SCENARIO.STRUCT.MULTIPLE_INPUTS | COVERED | 算子为双 Tensor 输入，kernel L1 全部 100 行含两输入一输出，多输入功能已覆盖。 |
| kernel | ST.SCENARIO.STRUCT.MIXED_RANK | DEFECT | 输入 Rank 不一致（ndim 不同广播）为公开支持能力（spec rank 0-8），但 kernel L1 全部用例两输入 rank 恒等，无 mixed rank 广播用例，kernel 通路广播能力未覆盖。 |
| kernel | ST.SCENARIO.STRUCT.MIXED_SHAPE | DEFECT | 输入 Shape 不一致包含广播兼容（正常）与广播不兼容（应报错）。kernel L1 全部用例两输入形状恒等，广播功能用例缺失；广播不合法→shape_mismatch 拒绝也无 L2 覆盖，两侧均缺失。 |
| kernel | ST.SCENARIO.STRUCT.MIXED_DTYPE | DEFECT | y_grad 与 features dtype 必须相同（README 约束），dtype 不一致为不支持输入应触发拒绝；功能侧不适用，但 kernel 无 mixed dtype 拒绝用例（0 条，无 L2）。 |
| kernel | ST.SCENARIO.STRUCT.OPTIONAL_ABSENT | DEFECT | 两输入均为 REQUIRED，缺省/None 非合法功能；spec 错误码含 null_input，空指针拒绝应被验证，但无 L2 null_input 拒绝用例。 |
| kernel | ST.SCENARIO.STRUCT.TENSORLIST | NOT_APPLICABLE | 算子无 TensorList 输入，场景不涉及。 |
| kernel | ST.SCENARIO.STRUCT.SCALAR_TENSOR | DEFECT | 0 维 Tensor（rank=0）为公开支持输入（spec rank_range [0,8]），但 kernel L1 无 rank=0 用例，0 维标量 Tensor 能力在 kernel 通路未覆盖。 |
| kernel | ST.SCENARIO.STRUCT.SCALAR | NOT_APPLICABLE | negative_slope/scale 为 OpDef 属性（Attr FLOAT），非独立 host scalar 输入参数；kernel CSV 无 scalar 列，属性值域由 SCALAR_BOUNDS 项核对。 |
| kernel | ST.SCENARIO.STRUCT.ATTRIBUTES | COVERED | negative_slope/scale 为算子属性，kernel L1 全部 100 行均携带这两个属性，属性配置功能已覆盖。 |
| kernel | ST.SCENARIO.PARAM.OPTIONAL_PRESENT | DEFECT | negative_slope/scale 为 OPTIONAL 属性。显式存在的用例齐全，但省略参数走默认值、以及显式存在与默认值等价性未验证（present 100/absent 0），等价性义务缺失。 |
| kernel | ST.SCENARIO.PARAM.LIST_EMPTY | NOT_APPLICABLE | 算子无 TensorList 输入，空列表场景不涉及。 |
| kernel | ST.SCENARIO.PARAM.LIST_LENGTH | NOT_APPLICABLE | 算子无 TensorList 输入，列表长度上下界场景不涉及。 |
| kernel | ST.SCENARIO.PARAM.LIST_MEMBERS | NOT_APPLICABLE | 算子无 TensorList 输入，列表成员组合约束场景不涉及。 |
| kernel | ST.SCENARIO.PARAM.SCALAR_BOUNDS | DEFECT | negative_slope/scale 为浮点属性，spec 声明 machine_constraint [-1e38,1e38]。kernel 属性取值仅为 negative_slope∈{0,0.01,0.2,1.0}、scale∈{0.5,1,1.414,2}，未覆盖 ±1e38 声明边界，也未覆盖 +inf/-inf/nan 特殊值；特殊值预期行为资料未说明，保留证据缺口。 |
| kernel | ST.SCENARIO.PARAM.ATTR_DEFAULT | DEFECT | negative_slope 默认 0.2、scale 默认 1.414213562373。显式默认值用例存在（fblrg_float16_s2d_001），但省略属性走默认的形态不存在，默认值等价性无法验证。 |
| kernel | ST.SCENARIO.PARAM.ATTR_ENUM | NOT_APPLICABLE | negative_slope/scale 为连续浮点属性，无枚举取值，枚举场景不涉及。 |
| kernel | ST.SCENARIO.PARAM.ATTR_COMBINATIONS | COVERED | negative_slope 与 scale 为独立浮点属性，无互斥约束；kernel L1 覆盖 ns∈{0,0.01,0.2,1}×scale∈{0.5,1,1.414,2} 的组合（含退化组合），组合功能已覆盖。 |
| kernel | ST.SCENARIO.PARAM.CROSS_PARAM | DEFECT | 跨参数约束为同 dtype + 广播兼容。kernel L1 覆盖同 dtype（两输入 dtype 恒同）但仅同 shape（广播平凡情形），约束冲突（dtype 不一致、广播不兼容）拒绝无 L2 覆盖。 |
| kernel | ST.SCENARIO.PARAM.VALUE_DEPEND | NOT_APPLICABLE | 输出形状仅由两输入 shape 广播决定，无数值影响输出形状场景。 |
| kernel | ST.SCENARIO.LAYOUT.CONTIGUOUS | COVERED | 公开契约 Format=ND(连续)；kernel 100 条用例 input_formats/output_formats 全为 ND，功能已包含；kernel ST 连续专用，异常不适用。 |
| kernel | ST.SCENARIO.LAYOUT.NONCONTIGUOUS | NOT_APPLICABLE | 非连续/转置：kernel 为连续专用(REQUIREMENTS Format=ND)，公开契约未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 列，该项不涉及。 |
| kernel | ST.SCENARIO.LAYOUT.STRIDES | NOT_APPLICABLE | 零/特殊 stride：kernel 为连续专用(REQUIREMENTS Format=ND)，公开契约未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 列，该项不涉及。 |
| kernel | ST.SCENARIO.LAYOUT.OFFSET | NOT_APPLICABLE | 非零 storage offset：kernel 为连续专用(REQUIREMENTS Format=ND)，公开契约未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 列，该项不涉及。 |
| kernel | ST.SCENARIO.LAYOUT.ALIGNMENT | NOT_APPLICABLE | 对齐/非对齐边界：kernel 为连续专用(REQUIREMENTS Format=ND)，公开契约未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 列，该项不涉及。 |
| kernel | ST.SCENARIO.LAYOUT.STORAGE_BOUNDS | NOT_APPLICABLE | 物理存储与逻辑 Shape 边界：kernel 为连续专用(REQUIREMENTS Format=ND)，公开契约未声明非连续/stride/offset/对齐/物理存储边界；CSV 无 stride/offset/storage 列，该项不涉及。 |
| kernel | ST.SCENARIO.OUTPUT.MULTIPLE | NOT_APPLICABLE | kernel 算子仅输出单一张量（output_shapes 单元素），无多输出，不适用。 |
| kernel | ST.SCENARIO.OUTPUT.INPLACE | NOT_APPLICABLE | kernel 输入与输出为分别声明的连续张量，无原地/别名语义（spec aliasing: none），不适用。 |
| kernel | ST.SCENARIO.OUTPUT.OPTIONAL | NOT_APPLICABLE | kernel 输出为唯一且必选，无可选/TensorList 输出，不适用。 |
| kernel | ST.SCENARIO.OUTPUT.SHAPE_DTYPE | COVERED | 输出 shape/dtype 关系已验证：对全部 100 行按 numpy 广播计算，output_shapes=broadcast(input_shapes[0],input_shapes[1]) 且 output_dtypes=input_dtypes[0]=input_dtypes[1] 无 1 例失配（格式均为 ND）。 |
| kernel | ST.SCENARIO.OUTPUT.ORACLE | COVERED | kernel golden 已注册且公式一致：cpu_golden.__golden__ 注册 fused_bias_leaky_relu_grad，按 (y_grad, features) 位接收并取 negative_slope/scale，coef=where(features>0,1,negative_slope)、dst=y_grad*coef*scale，与 spec math_semantics 一致。 |
| kernel | ST.SCENARIO.OUTPUT.TOLERANCE | COVERED | kernel 容差已声明：float16 使用 precision_tolerances=(0.001,0.001)、float32 使用 (1e-5,1e-5)，absolute_precision=1e-8，与 spec numerical_tolerance.per_dtype（fp16 1e-3、fp32 1e-5）一致。 |
| kernel | ST.SCENARIO.EXCEPTION.INVALID_RANK | GAP | spec.yaml 声明输入 rank_range=[0,8]（第27/35行），rank>8 或负 rank 应被拒绝；kernel L1 套件（100 条，仅 L1）中 rank 落在 0-8（aclnn）/1-5（kernel），无 rank 越界拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.INVALID_SHAPE | GAP | spec.yaml boundary_conditions 声明「广播不合法→报错 shape_mismatch」（第131-133行），error_codes 含 shape_mismatch（第17行），REQUIREMENTS §5.3 约束 shape 须满足 numpy 广播；kernel L1 套件（100 条，仅 L1）仅有正向广播，无 y_grad/features 广播冲突（如 [2,3] vs [2,4]）拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.INVALID_DTYPE | GAP | spec.yaml error_codes 含 dtype_not_supported（第16行），dtype_policy 只含同类 dtype 组合（第75-81行），REQUIREMENTS §4.3 声明仅 float16/float32（float64/bfloat16/int8 不支持）；kernel L1 套件（100 条，仅 L1）无非法 dtype（int8/float64/bfloat16 或混合 dtype）拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.INVALID_FORMAT | NOT_APPLICABLE | kernel 公开契约为位置化 OpDef + 连续张量，Kernel ST 约定仅连续 ND（角色规则：不得为 Kernel 要求 ACLNN 的 stride/offset 或非连续 layout 用例）。非连续/非法格式的拒绝发生在 aclnn/GEIR/宿主层，不属于连续 kernel 的职责；本检查对 kernel 不涉及。 |
| kernel | ST.SCENARIO.EXCEPTION.MISSING_REQUIRED | GAP | spec.yaml error_codes 含 null_input（第15行），空指针/缺失必选参数应被拒绝；kernel L1 套件（100 条，仅 L1）无 y_grad 或 features 为 null/缺失的用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.INVALID_SCALAR_ATTR | GAP | spec.yaml 声明 negative_slope/scale machine_constraint float_in_range [-1.0e38, 1.0e38]（第40-56行）；aclnn L1 属性实测 negativeSlope∈[-9.984,9.972]、scale∈[-9.928,99.652]，未触及 ±1e38 边界，也无域外值拒绝用例；kernel L1 仅 4 组固定属性组合。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.RELATION_CONFLICT | GAP | REQUIREMENTS §5.3 类型约束声明 yGrad 与 features dtype 必须相同（第175-177行），shape 须满足 numpy 广播；kernel L1 套件（100 条，仅 L1）无 dtype 不一致或广播不兼容等参数关系冲突拒绝用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.SINGLE_MUTATION | GAP | 异常用例应采用单因素变异并保留有效 baseline；kernel L1 套件（100 条，仅 L1）仅含正向功能用例，无单因素非法变异 + 有效 baseline 对照的异常用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.EXPECTED_DIAGNOSTIC | GAP | spec.yaml 声明 error_codes null_input/dtype_not_supported/shape_mismatch，异常用例应包含预期诊断（错误码/日志）；kernel L1 套件（100 条，仅 L1）无任何带预期诊断的用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.ERROR_MATCH | GAP | 异常用例应验证实际错误码/日志与预期匹配；kernel L1 套件（100 条，仅 L1）无错误码或日志与预期匹配的用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.EXCEPTION.STAGE | GAP | 异常用例应区分应拒绝的阶段（框架/InferShape/算子内）及未进入算子的情形；kernel L1 套件（100 条，仅 L1）无此类区分用例。 检索范围：runtime-evidence/st-design/interfaces/kernel/L1.csv 全部 100 条，is_enabled 全部为 True，无任何拒绝/负向用例。 |
| kernel | ST.SCENARIO.LEVEL.L0 | DEFECT | TEST.md §5.1 规划 L0（22 条门槛用例），本次仅交付 L1，L0 层级完全缺失。 |
| kernel | ST.SCENARIO.LEVEL.L1 | COVERED | kernel L1 已交付 100 行用例。 |
| kernel | ST.SCENARIO.LEVEL.L2 | DEFECT | TEST.md §5.1 规划 L2（20 条异常用例），本次仅交付 L1，L2 异常拒绝层级完全缺失。 |
| kernel | ST.SCENARIO.COVERAGE.DECLARED | DEFECT | spec.yaml 声明的广播、空 Tensor、0 维标量、正负零等场景在 kernel L1 基本无映射（仅同 shape 同 dtype、跨零取值），L2 异常场景也无映射，公开声明场景在 kernel 通路映射不完整。 |
| kernel | ST.SCENARIO.COVERAGE.LARGE | GAP | kernel L1 最大形状为 (128,128)（16384 元素），无 large/huge 大 case；公开资料未说明 kernel 通路是否需要大 case 覆盖，该项保留 GAP。 |
| kernel | ST.SCENARIO.VALUE.POSITIVE_ZERO | GAP | kernel 无 +0.0 精确声明，全部 100 行为跨零随机范围；spec E4/E5 全零未在 kernel 侧作为 +0.0 固定值覆盖（见 F1）。 |
| kernel | ST.SCENARIO.VALUE.NEGATIVE_ZERO | GAP | kernel 无 -0.0 精确声明，全部 100 行为跨零随机范围，负零符号位语义缺失；spec 未强制要求，保留 GAP（见 F1）。 |
| kernel | ST.SCENARIO.GEIR.UNKNOWN_DIM | GAP | 该检查要求覆盖 GEIR 动态 shape 的「-1 未知维度」（单输入某维以 -1 表示未知长度、编译期填充具体值）。现有 CaseSet 仅 kernel/L1 一层：input_shapes 共 24 个不同取值、100 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.kernel.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| kernel | ST.SCENARIO.GEIR.UNKNOWN_RANK | GAP | 该检查要求覆盖 GEIR 动态 shape 的「[-2] 未知 Rank」（单输入 rank 未知、以 [-2] 占位）。现有 CaseSet 仅 kernel/L1 一层：input_shapes 共 24 个不同取值、100 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.kernel.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| kernel | ST.SCENARIO.GEIR.PARTIAL_DIM | GAP | 该检查要求覆盖 GEIR 动态 shape 的「单输入已知维度 × -1」（部分维已知、部分维为 -1）。现有 CaseSet 仅 kernel/L1 一层：input_shapes 共 24 个不同取值、100 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.kernel.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| kernel | ST.SCENARIO.GEIR.MIXED_INPUT_DIM | GAP | 该检查要求覆盖 GEIR 动态 shape 的「正常 shape 输入 × -1 shape 输入」（两输入一个为具体 shape、一个含 -1）。现有 CaseSet 仅 kernel/L1 一层：input_shapes 共 24 个不同取值、100 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.kernel.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| kernel | ST.SCENARIO.GEIR.MIXED_INPUT_RANK | GAP | 该检查要求覆盖 GEIR 动态 shape 的「正常 shape 输入 × [-2] 输入」。现有 CaseSet 仅 kernel/L1 一层：input_shapes 共 24 个不同取值、100 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.kernel.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| kernel | ST.SCENARIO.GEIR.MIXED_DYNAMIC | GAP | 该检查要求覆盖 GEIR 动态 shape 的「-1 输入 × [-2] 输入及正常 shape 组合」。现有 CaseSet 仅 kernel/L1 一层：input_shapes 共 24 个不同取值、100 行全部为具体数值 shape（无任何 -1/-2），清单 interfaces.kernel.geir_companions=[] 且 geir_levels={}，GEIR 伴随件（dyn_input_shapes/mapping_path）未提供。公开资料：spec.yaml 用 symbolic 描述 shape 但未声明 -1/[-2] 支持；req_analysis.md §6.4 dynamicCompileStatic=true、§6.5 动态广播 shape、§8.3 图模式调用仅体现设计层动态能力，未给出 -1/[-2] 的公开支持语义。故该场景应覆盖（图模式为声明调用路径）但实际无用例，且无法据此确认是设计缺陷还是能力未知，保留 GAP，需 GEIR 伴随件与 -1/[-2] 用例后复核。 |
| kernel | ST.IMPL.AXES | DEFECT | kernel 用例覆盖 rank 1-5(各轴边界如 s1d 512、s2d 128x128、s5d 2x3x4x5x6)，但 100 条用例 input[0]==input[1] 同 shape，无任何广播轴(stride=0)用例，且无 rank 6-8 高维用例。广播与高维轴路径(ComputeStrides stride=0、NDDMA ND=5 后 nddmaOuterIters 逐段搬运)未被验证，属于具体设计遗漏(F3)。 |
| kernel | ST.IMPL.CORE_COUNTS | DEFECT | kernel 用例最大 16384 元素(128x128)，均不触发切分，total_tiles=1，MultiCoreSplit 返回单核；仅覆盖 num_cores=1 单核路径。多核/核数切换路径无任何用例覆盖(F1)。单核路径已包含。 |
| kernel | ST.IMPL.CORE_PARTITION | DEFECT | kernel 用例全为单 tile(total_tiles=1)，MultiCoreSplit 均分/余数/尾核(cores_tail)分支从不进入；CORE_PARTITION 的均分、非均分、普通核与尾核工作量差异没有任何见证(F1)。 |
| kernel | ST.IMPL.CORE_LOOPS | DEFECT | kernel 用例每核 start..end 为一轮(tiles_main=0 的 GetCoreRange 路径)，覆盖单轮；多轮整轮/尾轮及普通核 vs 尾核的循环边界分支无任何用例(F2)。 |
| kernel | ST.IMPL.TAILS | DEFECT | kernel 用例均不足 per_buf_elems，FindSplitAxis 运行至 k==0 返回 a_o=1、a_i_tail=整个 shape，GetUBSplitRange/尾块搬运分支从不进入；最小尾块/接近整块/无尾块(rem==0)三类边界均无见证(F2)。 |
| kernel | ST.IMPL.DISPATCH | DEFECT | kernel 覆盖 RANK_4(rank 1-4)与 RANK_8(rank 5, s5d 用例)及 float16/float32 两种 dtype 分派；但 rank 6-8 无用例且空 tensor 分支(HandleEmptyTensor)无用例覆盖(F3/F4)。 |
| kernel | ST.IMPL.INTERACTIONS | DEFECT | kernel 覆盖 dtype×rank(rank5 float16/float32)交叉；但多核×尾轮、尾核×尾轮、广播×dtype 交叉因无多核/无广播/无尾块而全部缺失(F1/F2/F3)。 |
| kernel | ST.SCENARIO.SHAPE.DISTRIBUTION | COVERED | shape-statistics.json：kernel 输入/输出各 100 条 complete，无 unknown/invalid/absent/disabled；one=2、small=94、medium=4，逐参数(input[0]/input[1]/output[0])分布已核对。 |
| kernel | ST.SCENARIO.SHAPE.INT32 | GAP | int32 索引容量边界(2147483646/2147483647/2147483648)：公开契约未声明该上限；kernel 套件最大 numel=16384，无 T-1/T/T+1 精确边界见证，公开容量上限无法确认。 |
| kernel | ST.SCENARIO.SHAPE.FOUR_G_ELEMENTS | GAP | 4G 元素边界(4294967295/4294967296/4294967297)：公开契约未声明该上限；kernel 无相应用例，公开容量上限无法确认。 |
| kernel | ST.SCENARIO.SHAPE.FOUR_G_BYTES | GAP | 4GiB 字节边界(4294967296 字节)：公开契约未声明该上限；kernel 无相应用例，公开容量上限无法确认。 |
| kernel | ST.SCENARIO.FORMAT.NCL | NOT_APPLICABLE | 本算子为通用逐元素广播梯度算子（任意 N-D shape，rank 0-8），公开契约（spec.yaml 输入/输出、REQUIREMENTS copy.md §4.2）不含 N/C/L（batch/channel/length）逻辑布局语义，无 N/C/L 维度约束或拒绝预期，NCL 布局语义不涉及。 |
| kernel | ST.SCENARIO.GEIR.CAST_CHAIN | GAP | 该检查要求核对图通路中 Cast→FusedBiasLeakyReluGrad 链路的声明与用例。交付资料：torchair 为自动生成的 GE raw op（torchair snippet 直接 CopyFrom 输入 desc，无专用 converter）；req_analysis.md §6.7/§6.8 明确无融合 PASS、无独立框架注册文件、无专用 converter。既无 Cast 链路插件声明，也无对应用例；源 dtype（spec.yaml dtype_set 含 float64/bfloat16）经 Cast 转换到算子实际支持 dtype（float16/float32）的场景缺少公开支持声明与覆盖。缺 Cast 插件/能力资料，保留 GAP。 |

原始发现、逐项证据与用例引用见 [JSON 报告](final-report.json)。

## Shape 大小占比与容量边界

证据目录：.。

声明统计，不代表语义覆盖或执行通过。每用例取最大输入元素数；未知、非法、缺省及禁用用例保留在分母。GEIR 单列，L0+L1 累加数量后计算。

空=0，单元素=1，小=2–1024，中=1025–1048576，大=1048577–16777216，超大>16777216。

| 接口/路由/Level | 用例数 | empty | one | small | medium | large | huge | unknown | invalid | absent |
|---|---:|---|---|---|---|---|---|---|---|---|
| aclnn/aclnn/L0+L1 | 606 | 6 (0.99%) | 24 (3.96%) | 216 (35.64%) | 202 (33.33%) | 59 (9.74%) | 99 (16.34%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| aclnn/aclnn/L1 | 606 | 6 (0.99%) | 24 (3.96%) | 216 (35.64%) | 202 (33.33%) | 59 (9.74%) | 99 (16.34%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| kernel/kernel/L0+L1 | 100 | 0 (0.00%) | 2 (2.00%) | 94 (94.00%) | 4 (4.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| kernel/kernel/L1 | 100 | 0 (0.00%) | 2 (2.00%) | 94 (94.00%) | 4 (4.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

### 输入/输出完整性与逐参数分布

complete 只表示可解析；TensorList/符号尺寸未解出时保留 unknown。参数别名未确认时不合计总容量。

- aclnn/aclnn/L0+L1：输入 {'complete': 606}；输出 {'complete': 606}；禁用 0；启用未知 0
  - tensor[0]：empty=6 (0.99%)；one=26 (4.29%)；small=214 (35.31%)；medium=202 (33.33%)；large=59 (9.74%)；huge=99 (16.34%)
  - tensor[1]：empty=6 (0.99%)；one=105 (17.33%)；small=197 (32.51%)；medium=167 (27.56%)；large=48 (7.92%)；huge=83 (13.70%)
  - tensor[2]：empty=6 (0.99%)；one=24 (3.96%)；small=216 (35.64%)；medium=202 (33.33%)；large=59 (9.74%)；huge=99 (16.34%)
- aclnn/aclnn/L1：输入 {'complete': 606}；输出 {'complete': 606}；禁用 0；启用未知 0
  - tensor[0]：empty=6 (0.99%)；one=26 (4.29%)；small=214 (35.31%)；medium=202 (33.33%)；large=59 (9.74%)；huge=99 (16.34%)
  - tensor[1]：empty=6 (0.99%)；one=105 (17.33%)；small=197 (32.51%)；medium=167 (27.56%)；large=48 (7.92%)；huge=83 (13.70%)
  - tensor[2]：empty=6 (0.99%)；one=24 (3.96%)；small=216 (35.64%)；medium=202 (33.33%)；large=59 (9.74%)；huge=99 (16.34%)
- kernel/kernel/L0+L1：输入 {'complete': 100}；输出 {'complete': 100}；禁用 0；启用未知 0
  - input[0]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
  - input[1]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
  - output[0]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
- kernel/kernel/L1：输入 {'complete': 100}；输出 {'complete': 100}；禁用 0；启用未知 0
  - input[0]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
  - input[1]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)
  - output[0]：one=2 (2.00%)；small=94 (94.00%)；medium=4 (4.00%)

### int32 / 4G 元素 / 4GiB 字节见证

int32_max=2147483647；four_g=4294967296。dimension/numel 单位为元素，bytes 为字节；输入 dtype=int32 不等于索引宽度。
分别检查 T−1/T/T+1 及更大值；字节边界需结合 dtype 位宽、布局和对齐选择最近合法点。uint1 逻辑位宽为 1，TTK 物理载体为 8 位。物理容量仅在明确 ND storage shape 时计算，不代表峰值内存。
最近观测不是最近合法边界；缺见证不能自动判不支持。公开能力未知为 GAP，设备执行未由统计验证。

| 接口/路由/Level | 参数/dtype | 指标/阈值 | 下/等/上/未知/缺省 | T−1/T/T+1 观测数 | dtype 字节候选 | 最近下侧 | 等值 | 最近上侧 |
|---|---|---|---|---|---|---|---|---|
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | dimension/4294967296 | 836/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | dimension/2147483647 | 836/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | logical_bytes/2147483647 | 298/0/6/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | dimension/4294967296 | 828/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | dimension/2147483647 | 828/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | logical_bytes/4294967296 | 293/0/9/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | logical_bytes/2147483647 | 288/0/14/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[0]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | dimension/4294967296 | 775/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | dimension/2147483647 | 775/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | logical_bytes/2147483647 | 299/0/5/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | dimension/4294967296 | 780/0/0/0/0 | 0/0/0 | — | 1404255795；aclnnFusedBiasLeakyReluGrad_L1_309 shape=(1404255795,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 310 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | dimension/2147483647 | 780/0/0/0/0 | 0/0/0 | — | 1404255795；aclnnFusedBiasLeakyReluGrad_L1_309 shape=(1404255795,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 310 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | logical_bytes/4294967296 | 296/0/6/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | logical_bytes/2147483647 | 291/0/11/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[1]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | dimension/4294967296 | 840/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | dimension/2147483647 | 840/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | logical_bytes/2147483647 | 298/0/6/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | dimension/4294967296 | 834/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | dimension/2147483647 | 834/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | logical_bytes/4294967296 | 293/0/9/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | logical_bytes/2147483647 | 288/0/14/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L0+L1 | tensor[2]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | dimension/4294967296 | 836/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | dimension/2147483647 | 836/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | logical_bytes/2147483647 | 298/0/6/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L1 | tensor[0]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | dimension/4294967296 | 828/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | dimension/2147483647 | 828/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | logical_bytes/4294967296 | 293/0/9/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L1 | tensor[0]/float32 | logical_bytes/2147483647 | 288/0/14/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L1 | tensor[0]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[0]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | dimension/4294967296 | 775/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | dimension/2147483647 | 775/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | logical_bytes/2147483647 | 299/0/5/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L1 | tensor[1]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | dimension/4294967296 | 780/0/0/0/0 | 0/0/0 | — | 1404255795；aclnnFusedBiasLeakyReluGrad_L1_309 shape=(1404255795,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 310 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | dimension/2147483647 | 780/0/0/0/0 | 0/0/0 | — | 1404255795；aclnnFusedBiasLeakyReluGrad_L1_309 shape=(1404255795,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 310 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | logical_bytes/4294967296 | 296/0/6/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L1 | tensor[1]/float32 | logical_bytes/2147483647 | 291/0/11/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L1 | tensor[1]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[1]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | declared_storage_bytes/4294967296 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | declared_storage_bytes/2147483647 | 0/0/0/304/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | dimension/4294967296 | 840/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | dimension/2147483647 | 840/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | logical_bytes/4294967296 | 304/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 4204608638；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | logical_bytes/2147483647 | 298/0/6/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 1700090328；aclnnFusedBiasLeakyReluGrad_L1_186 shape=(3, 332, 853459) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 187 轴 None) | 无见证 | 2944323388；aclnnFusedBiasLeakyReluGrad_L1_454 shape=(1472161694,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 455 轴 None) |
| aclnn/aclnn/L1 | tensor[2]/float16 | numel/4294967296 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float16 | numel/2147483647 | 304/0/0/0/0 | 0/0/0 | — | 2102304319；aclnnFusedBiasLeakyReluGrad_L1_088 shape=(2102304319,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 89 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | declared_storage_bytes/4294967296 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | declared_storage_bytes/2147483647 | 0/0/0/302/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | dimension/4294967296 | 834/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | dimension/2147483647 | 834/0/0/0/0 | 0/0/0 | — | 1621557732；aclnnFusedBiasLeakyReluGrad_L1_471 shape=(1621557732,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 472 轴 0) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | logical_bytes/4294967296 | 293/0/9/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 2906636040；aclnnFusedBiasLeakyReluGrad_L1_275 shape=(46, 32571, 485) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 276 轴 None) | 无见证 | 4591048140；aclnnFusedBiasLeakyReluGrad_L1_370 shape=(17705, 21, 441, 7) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 371 轴 None) |
| aclnn/aclnn/L1 | tensor[2]/float32 | logical_bytes/2147483647 | 288/0/14/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 1782570304；aclnnFusedBiasLeakyReluGrad_L1_379 shape=(445642576,) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 380 轴 None) | 无见证 | 2264639580；aclnnFusedBiasLeakyReluGrad_L1_061 shape=(57449, 15, 3, 219) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 62 轴 None) |
| aclnn/aclnn/L1 | tensor[2]/float32 | numel/4294967296 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| aclnn/aclnn/L1 | tensor[2]/float32 | numel/2147483647 | 302/0/0/0/0 | 0/0/0 | — | 1760960388；aclnnFusedBiasLeakyReluGrad_L1_403 shape=(149196, 11803) (runtime-evidence/st-design/interfaces/aclnn/L1.csv 记录 404 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[0]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | input[1]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L0+L1 | output[0]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[0]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | input[1]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | declared_storage_bytes/4294967296 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | declared_storage_bytes/2147483647 | 0/0/0/24/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | dimension/4294967296 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | dimension/2147483647 | 47/0/0/0/0 | 0/0/0 | — | 512；fblrg_float16_s1d_014 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 15 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | logical_bytes/4294967296 | 24/0/0/0/0 | 0/0/0 | {'below': 4294967294, 'equal': 4294967296, 'above': 4294967298} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | logical_bytes/2147483647 | 24/0/0/0/0 | 0/0/0 | {'below': 2147483646, 'equal': None, 'above': 2147483648} | 32768；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | numel/4294967296 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float16 | numel/2147483647 | 24/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float16_s2d_006 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 7 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | declared_storage_bytes/4294967296 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | declared_storage_bytes/2147483647 | 0/0/0/76/0 | 0/0/0 | — | 无见证 | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | dimension/4294967296 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | dimension/2147483647 | 151/0/0/0/0 | 0/0/0 | — | 512；fblrg_float32_s1d_038 shape=(512,) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 39 轴 0) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | logical_bytes/4294967296 | 76/0/0/0/0 | 0/0/0 | {'below': 4294967292, 'equal': 4294967296, 'above': 4294967300} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | logical_bytes/2147483647 | 76/0/0/0/0 | 0/0/0 | {'below': 2147483644, 'equal': None, 'above': 2147483648} | 65536；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | numel/4294967296 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
| kernel/kernel/L1 | output[0]/float32 | numel/2147483647 | 76/0/0/0/0 | 0/0/0 | — | 16384；fblrg_float32_s2d_030 shape=(128, 128) (runtime-evidence/st-design/interfaces/kernel/L1.csv 记录 31 轴 None) | 无见证 | 无见证 |
