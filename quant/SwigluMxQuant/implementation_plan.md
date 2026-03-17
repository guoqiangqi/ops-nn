# SwigluMxQuant 实施计划

> 由 plan_writer 基于 design.md 和 spec.json 自动生成
> implementer 必须按 Task 顺序逐步执行，每个 Task 完成后编译验证

**目标平台**: ascend950 (regbase/arch35)
**编程范式**: regbase (MicroAPI)
**设计文档**: output/SwigluMxQuant/design.md
**规格文档**: output/SwigluMxQuant/spec.json
**骨架已生成**:
- `ops-nn/quant/SwigluMxQuant/CMakeLists.txt`（根目录，子目录遍历）
- `ops-nn/quant/SwigluMxQuant/op_host/CMakeLists.txt`（add_modules_sources 已配置）
- `ops-nn/quant/SwigluMxQuant/op_host/SwigluMxQuant_def.cpp`（需修正 dtype 注册）
- `ops-nn/quant/SwigluMxQuant/op_host/SwigluMxQuant_infershape.cpp`（需重写为自定义 InferShape）
- `ops-nn/quant/SwigluMxQuant/op_host/config/ascend950/SwigluMxQuant_binary.json`（需修正 dtype 与 bin_filename）
- `ops-nn/quant/SwigluMxQuant/op_host/config/ascend950/SwigluMxQuant_simplified_key.ini`
**编译命令**: `bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16`

---

## Phase 1: Host + Kernel 骨架

### Task 1.1: TilingData 结构体 + TilingKey 常量定义

**Files:**
- Create: `ops-nn/quant/SwigluMxQuant/op_kernel/SwigluMxQuant_struct.h`

**实现要点:**
- 定义命名空间 `SwigluMxQuantNs`，内含 `SwigluMxQuantTilingData` plain C struct
- 字段参照 design.md §TilingData 结构体章节，全部使用 `int64_t` 类型（最后一个 `float maxDtypeValue` 除外）
- 完整字段列表（32 个）：totalCoreNum, usedCoreNum, blockFactor, tailBlockFactor, basicBlockRows, basicBlockCols, numBasicBlocksRow, numBasicBlocksCol, ubFactorRow, ubFactorCol, tailUbFactorRow, tailUbFactorCol, activateDim, axis, dstType, roundMode, scaleAlg, blockSize, inputHalfDim, inputFullDim, preAxisSize, postAxisSize, blockSizeNumInAxis, isPad, tailBlockSize, tailBasicBlockRows, tailBasicBlockCols, mxScaleSize, tilingKey, isSplitDim1, cutNumberForDim1, dim1EachCoreForSplitDim1, maxDtypeValue
- 在同文件尾部定义 TilingKey 常量（`#define`），参照 dynamic_mx_quant.cpp 的编码模式：千位=输入dtype(1=fp16,2=bf16)，百位=输出dtype(0=E2M1,1=E1M2,2=E4M3,3=E5M2)，十位=策略(0=actdim-1+axis-1,1=actdim-1+axis-2,2=actdim-2+axis-1,3=actdim-2+axis-2)，个位=路径(0=标准,1=odd-scale,4=full-load,5=full-load+odd)
- 首批需定义的 TilingKey：1000/1001/1004/1100/1104/1200/1204/1300/1304/2000/2001/2004/2100/2200/2300 等
- 参考: `docs/knowledge/950/op_structure_guide.md` §2.5（plain struct 模式）
- 参考算子: `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_common.h` 的常量定义模式

**已知 Pitfall:**
- 使用 plain C struct（非 BEGIN_TILING_DATA_DEF 宏），ops-nn regbase 模式下 kernel 和 host 共享同一 struct 头文件
- struct 字段顺序必须与 host tiling 写入顺序严格一致（memcpy 传递，无序列化）

**验证:**
```bash
# struct.h 仅是头文件，本 Task 无法独立编译。与 Task 1.4 合并验证。
# 验证方式：检查文件存在且语法正确
ls ops-nn/quant/SwigluMxQuant/op_kernel/SwigluMxQuant_struct.h
```

**TDD 检查点:** 文件创建成功，namespace 和 struct 声明完整，所有字段与 design.md 一致

**依赖:** 无

---

### Task 1.2: 修正 _def.cpp 的 dtype 注册 + 重写 InferShape

**Files:**
- Modify: `ops-nn/quant/SwigluMxQuant/op_host/SwigluMxQuant_def.cpp`
- Modify: `ops-nn/quant/SwigluMxQuant/op_host/SwigluMxQuant_infershape.cpp`
- Modify: `ops-nn/quant/SwigluMxQuant/op_host/config/ascend950/SwigluMxQuant_binary.json`

**实现要点:**

**_def.cpp 修正：**
- 输入 x：DataType 改为 `{ge::DT_FLOAT16, ge::DT_BF16}`（移除 INT32/INT64 占位）
- 输入 group_index (OPTIONAL)：DataType 改为 `{ge::DT_INT32, ge::DT_INT64}`（独立 dtype 组，因为是 OPTIONAL 预留参数）
- 输出 y：DataType 改为 `{ge::DT_INT4, ge::DT_INT8}`（FP4/FP8 在 GE 中用 INT4/INT8 表示，具体枚举需参照 dynamic_mx_quant_def.cpp）
- 输出 mxscale：DataType 改为 `{ge::DT_UINT8}`（fp8_e8m0 在 GE 中用 UINT8 表示）
- 每种 (input_dtype, output_dtype) 组合单独注册为一个 kernel binary（8 种组合），通过 binary.json 定义
- 参考: `dynamic_mx_quant/op_host/dynamic_mx_quant_def.cpp` 的 dtype 注册模式

**_infershape.cpp 重写：**
- 不能使用 `InferShape4Elewise`（输出 shape 与输入不同）
- 实现自定义 `InferShapeForSwigluMxQuant(gert::InferShapeContext* context)`
- y 的 shape：输入 x shape 的 activate_dim 维度减半
- mxscale 的 shape：按 IR 原型公式计算（见 design.md §mxscale Shape 计算详解）
  1. act_shape = SwiGLU 后形状（activate_dim 维减半）
  2. mxscale.shape[axis_idx] = ceil(act_shape[axis_idx] / 32)
  3. mxscale.shape[-1] = (mxscale.shape[-1] + 1) // 2
  4. 追加维度 [2]
- 需要读取属性 activate_dim（位置 1）和 axis（位置 7）
- 参考: `docs/knowledge/950/api_reference_host.md`（gert::Shape API）
- 参考算子: `dynamic_mx_quant/op_host/dynamic_mx_quant_infershape.cpp`

**binary.json 修正：**
- 当前 skeleton 生成的 binary.json 中 dtype 不正确（int32/int64 占位），需改为实际 8 种 kernel 组合
- 每个 op_list entry 对应一个 (input_dtype, output_dtype) 组合
- bin_filename 命名如 `SwigluMxQuant_fp16_fp4e2m1_1000`
- 参照 `dynamic_mx_quant/op_host/config/ascend950/dynamic_mx_quant_binary.json` 格式

**已知 Pitfall:**
- InferShape 中 `context->GetInputShape(i)` 返回 `const gert::StorageShape*`，需调用 `->GetStorageShape()` 获取 `gert::Shape&`
- 属性位置索引从 0 开始，按 _def.cpp 声明顺序：activate_left=0, activate_dim=1, ..., axis=7, dst_type=8
- mxscale shape 最后追加的维度 [2] 需通过 `shape.AppendDim(2)` 实现
- 参考: `docs/knowledge/950/regbase/pitfalls_api.md` §4.3（属性传递一致性）

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: host 侧文件编译通过（kernel 侧文件尚不存在，可能报链接警告但不阻塞 host 编译）
```

**TDD 检查点:** _def.cpp 中 DataType 列表正确，InferShape 逻辑覆盖 activate_dim=-1/-2 + axis=-1/-2 四种组合

**依赖:** 无

---

### Task 1.3: Tiling 类声明 + TilingPrepare + Tiling 策略实现

**Files:**
- Create: `ops-nn/quant/SwigluMxQuant/op_host/arch35/SwigluMxQuant_tiling_arch35.h`
- Create: `ops-nn/quant/SwigluMxQuant/op_host/arch35/SwigluMxQuant_tiling_arch35.cpp`

**实现要点:**

**tiling_arch35.h：**
- `#include "../../op_kernel/SwigluMxQuant_struct.h"` 引用 TilingData 结构
- 定义 `SwigluMxQuantCompileInfo { uint64_t coreNum; uint64_t ubSize; }`
- 定义 `SwigluMxQuantTiling` 类：
  - 构造函数接收 `gert::TilingContext*`
  - `RunTiling()` 主入口
  - 私有方法：CalcBasicBlockParams(), CalcUbFactor(), CalcMultiCoreParams(), CalcTilingKey(), SetTilingData()
- 参考: `docs/knowledge/950/op_structure_guide.md` §2.3

**tiling_arch35.cpp：**
- 手写 custom tiling（不使用 ElewiseBaseTiling），基于基本块（basic block）切分
- TilingPrepare：通过 `platform.GetCoreNumAiv()` 获取核数，`GetCoreMemSize(UB)` 获取 UB 大小
- RunTiling 核心逻辑：
  1. 读取输入 shape 和属性（activate_dim, axis, dst_type, round_mode, scale_alg, max_dtype_value）
  2. 计算 SwiGLU 后形状（activate_dim 维度减半）
  3. 根据 axis 确定基本块尺寸：axis=-1 → 1x256, axis=-2 → 64x128
  4. 计算 numBasicBlocksRow/Col
  5. 计算 UB 容量（考虑双 VF 架构所需 buffer：输入 + swigluBuffer(BF16) + 输出 + scale + 工作 buffer）
  6. 计算 ubFactorRow/Col（UB 能容纳的基本块批次数）
  7. 多核切分：按行方向均分 usedCoreNum
  8. 确定 TilingKey 编码（千位+百位+十位+个位）
  9. Full-load 判定
  10. 奇数 scale 判定
  11. SetBlockDim, SetTilingKey, SetWorkspace(16MB)
- 填充所有 TilingData 字段
- 注册 `IMPL_OP_OPTILING(SwigluMxQuant).Tiling(TilingForSwigluMxQuant).TilingParse<SwigluMxQuantCompileInfo>(TilingPrepareForSwigluMxQuant)`
- 参考: `docs/knowledge/950/tiling_strategies.md` §1-§5
- 参考算子: `dynamic_mx_quant/op_host/arch35/dynamic_mx_quant_tiling_arch35.cpp` 的 custom tiling 模式

**已知 Pitfall:**
- UB 预算计算必须包含 swigluBuffer（BF16 中间结果）的空间，这是双 VF 架构新增的内存开销
- GetWorkspaceSizes(1) 中参数 1 表示申请 1 块 workspace
- round_mode 属性是 String 类型（"rint"/"floor"/"round"），需转为 int64_t 枚举值存入 TilingData
- ascend950 的 coreNum 通过 GetCoreNumAiv() 获取，不要硬编码
- 参考: `docs/knowledge/950/regbase/pitfalls_api.md` §4.1（TilingKey 不匹配）

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: host 侧完整编译通过（tiling 代码无语法错误）
```

**TDD 检查点:** host 编译无错误，tiling 类已注册

**依赖:** Task 1.1（需要 _struct.h）, Task 1.2（需要修正后的 _def.cpp）

---

### Task 1.4: Kernel 入口 (_apt.cpp) + Kernel 骨架 (_regbase.h) + VF Stub 文件

**Files:**
- Create: `ops-nn/quant/SwigluMxQuant/op_kernel/SwigluMxQuant_apt.cpp`
- Create: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_regbase.h`
- Create: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_common.h`（常量定义）
- Create: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_swiglu_vf.h`（VF1 stub）
- Create: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_mxquant_vf.h`（VF2 stub）
- Create: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_fp8.h`（FP8 路径 stub）
- Create: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_post.h`（post 处理 stub）

**实现要点:**

**SwigluMxQuant_apt.cpp：**
- 函数签名：`extern "C" __global__ __aicore__ void swiglu_mx_quant(GM_ADDR x, GM_ADDR group_index, GM_ADDR y, GM_ADDR mxscale, GM_ADDR workspace, GM_ADDR tiling)`
- `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0)`（参考 dynamic_mx_quant，不是 AIV_ONLY）
- `GET_TILING_DATA_WITH_STRUCT(SwigluMxQuantTilingData, tilingData, tiling)`
- `SetCtrlSpr<60, 60>(0)` 设置 overflow mode
- 使用 `TILING_KEY_IS()` 分派到不同模板实例化的 `SwigluMxQuantRegbase<T, U>` 类
- 每个 TilingKey 对应一组 `<T=half/bfloat16_t, U=int4b_t/int8_t>` 模板参数
- group_index GM_ADDR 参数在签名中保留但不传入 kernel 类（RESERVED）
- 参考: `docs/knowledge/950/op_structure_guide.md` §2.7
- 参考: `docs/knowledge/950/regbase/api_reference.md` §SPR（SetCtrlSpr 用法）

**SwigluMxQuant_common.h：**
- 包含 MX 量化通用常量（从 dynamic_mx_quant_common.h 提取相关常量）
- DB_BUFFER=2, BF16 指数掩码(0x7f80), NAN 值(0x7f81), 各 dst_type 的 MAX_EXP 常量, BF16_EXP_BIAS(0x7f00), SPECIAL_EXP_THRESHOLD(0x0040), SHR_NUM_FOR_BF16=7 等
- IsSame 类型 trait（用于模板分支判断）
- 参考算子: `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_common.h`

**SwigluMxQuant_regbase.h（骨架，Stub-Forward 原则）：**
- 模板类 `SwigluMxQuantRegbase<T, U>`
- 声明所有成员变量（pipeline 对象 TPipe/TQue/TBuf、GM tensor、tiling 参数）如 design.md §1.2 Kernel 骨架
- 实现 `Init()`: 解析 TilingData + SetGlobalBuffer + InitBuffer（inQueue_, outQueue_, mxScaleQueue_, swigluBuffer_, maxExpBuffer_, halfScaleBuffer_, outBuffer_）
- 实现 `Process()`: 外层循环框架（双重循环 rowBatch/colBatch），调用 CopyIn → Compute → CopyOut
- CopyIn/CopyOut/Compute：**提供空方法体 stub**（方法声明完整，内部为空），确保编译通过
- `#include "SwigluMxQuant_common.h"`
- `#include "SwigluMxQuant_swiglu_vf.h"`
- `#include "SwigluMxQuant_mxquant_vf.h"`

**VF1 stub (SwigluMxQuant_swiglu_vf.h)：**
- 声明 `SwigluVF` 函数模板签名（如 design.md §VF1）
- 函数体为空（Phase 2 Task 2.1 将填充实现）

**VF2 stub (SwigluMxQuant_mxquant_vf.h)：**
- 声明 `MxQuantVF` 函数模板签名（如 design.md §VF2）
- 函数体为空（Phase 2 Task 2.2/2.3 将填充实现）

**FP8 stub (SwigluMxQuant_fp8.h)：**
- FP8 量化专用路径函数声明 + 空体

**Post stub (SwigluMxQuant_post.h)：**
- 奇数 scale post 处理函数声明 + 空体

**已知 Pitfall:**
- _apt.cpp 中 `#include "arch35/SwigluMxQuant_regbase.h"`（路径相对于 op_kernel/）
- KERNEL_TYPE_MIX_AIV_1_0 不是 KERNEL_TYPE_AIV_ONLY（参考 dynamic_mx_quant）
- TQue/TBuf 在 ops-nn arch35 算子中使用是合法的（参考 dequant_swiglu_quant 的 arch35 kernel 文件）
- 参考: `docs/knowledge/950/regbase/pitfalls_api.md` §4.2（DTYPE_X constexpr 检查）

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: 完整 Phase 1 编译通过（host + kernel 全部编译无错误）
```

**TDD 检查点:** 编译产出 `SwigluMxQuant_apt.o`，无编译错误

**依赖:** Task 1.1, Task 1.2, Task 1.3

---

## Phase 2: Kernel 计算逻辑

### Task 2.1: VF1 — SwiGLU 向量函数实现

**Files:**
- Modify: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_swiglu_vf.h`

**实现要点:**
- 填充 `SwigluVF` 函数体（替换 stub），在独立 `__VEC_SCOPE__` 内完成
- 模板参数 `<typename T, bool IsFloat16, bool IsBfloat16>` 控制输入类型分支
- 每次处理 sizePerRepeat = VecLen / sizeof(float) = 64 个 FP32 元素
- 计算循环（design.md §VF1 详细步骤）：
  1. `DataCopy<T, DIST_UNPACK_B16>` 加载 gate/up 到 RegTensor
  2. `Cast<float, T, CAST_BF16_FP16_TO_FP32>` 提升到 FP32（CastTrait: RegLayout::ZERO, SAT::UNKNOWN, ZEROING）
  3. `Muls(negGate, gateFp32, -1.0f)` — 取负（Neg 不在白名单）
  4. `Exp(expNeg, negGate)` — e^(-gate)
  5. `Adds(denom, expNeg, 1.0f)` — 1 + e^(-gate)
  6. `Div(siluGate, gateFp32, denom)` — SiLU(gate) = gate / (1+e^(-gate))
  7. `Mul(swigluFp32, siluGate, upFp32)` — SwiGLU = SiLU(gate) * up
  8. `Cast<bfloat16_t, float, CAST_TRUNC>` — FP32 -> BF16 截断（CastTrait: RegLayout::ZERO, NO_SAT, ZEROING, CAST_TRUNC）
  9. `Pack` — 32-bit 寄存器 -> 16-bit 紧凑排列
  10. `DataCopy<bfloat16_t, DIST_PACK_B32>` — 写回 UB（swigluBuffer）
- 尾块处理：最后一次迭代使用 tailMask（CreateMask + UpdateMask）
- RegTensor 约 10 个：vregGate, vregUp, gateFp32, upFp32, negGate, expNeg, denom, siluGate, swigluFp32, swigluBf16
- 参考: `docs/knowledge/950/regbase/api_reference.md` §1（VEC_SCOPE/RegTensor）, §2（MicroAPI 计算指令）, §4（CastTrait）
- 参考: `docs/knowledge/950/regbase/api_whitelist.md` §A（Muls, Exp, Adds, Div, Mul, Cast, Pack, DataCopy 均在白名单）
- 参考算子: `dequant_swiglu_quant/op_kernel/arch35/dequant_swiglu_quant_dynamic_not_full_vf.h` 的 SwiGLU VF 实现模式

**已知 Pitfall:**
- `Neg()` 不在 API 白名单中，必须用 `Muls(dst, src, -1.0f)` 替代（见 api_whitelist.md §H）
- Cast 时 dst/src 必须是不同的 RegTensor（regbase Cast 不支持原地操作）
- Exp 在 fp16 精度下容易溢出，必须在 FP32 域执行
- DIST_UNPACK_B16 用于 16-bit -> 32-bit 寄存器解包加载，DIST_PACK_B32 用于 32-bit -> 16-bit 紧凑存储
- 参考: `docs/knowledge/950/regbase/pitfalls_api.md` §4（Kernel 陷阱）

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: exit 0（VF1 实现编译通过，VF2 仍为 stub）
```

**TDD 检查点:** 编译通过 + SwigluVF 函数体非空，包含完整 SwiGLU 计算链

**依赖:** Task 1.4

---

### Task 2.2: VF2 — MxQuant 向量函数：ComputeMaxExp + ComputeScale

**Files:**
- Modify: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_mxquant_vf.h`

**实现要点:**
- 填充 `MxQuantVF` 函数体的前两个子步骤（ComputeMaxExp 和 ComputeScale），ComputeData 部分仍为 stub
- 在独立 `__VEC_SCOPE__` 内完成

**ComputeMaxExp（步骤 2a）：**
- 每 32 个 BF16 元素为一个 MX block
- `DataCopy<uint16_t, DIST_DINTLV_B16>` 加载 BF16 到奇/偶寄存器（vdExp0, vdExp1）
- `And(vdExp0, vdExp0, 0x7f80)` 提取 BF16 指数域
- `And(vdExp1, vdExp1, 0x7f80)` 提取 BF16 指数域
- `Max(vdMaxExp, vdExp0, vdExp1)` 取奇偶最大
- `ReduceMaxWithDataBlock` -> 归约到 block 级最大指数
- 写入 maxExpBuffer

**ComputeScale（步骤 2b）：**
- `Compare(maxExp != 0x7f80)` -> cmpResult（非 INF/NAN 标志）
- `Compare(maxExp != 0)` -> zeroMask
- Clamp maxExp：`Select` 确保 maxExp >= dstTypeMaxExp
- `Sub(sharedExp, maxExp, dstTypeMaxExp)` — 减去目标类型最大指数
- `ShiftRight(scaleValue, sharedExp, 7)` — 右移得到 e8m0 编码
- INF/NAN 的 scale = 0xFF，零输入 scale = 0（Select）
- `Sub(halfScale, BF16_EXP_BIAS, sharedExp)` — halfScale = 0x7F00 - sharedExp
- sharedExp == BF16_EXP_BIAS 时 halfScale = SPECIAL_EXP_THRESHOLD(0x0040)
- 写入 mxScaleQueue + halfScaleBuffer

- 参考: `docs/knowledge/950/regbase/api_whitelist.md` §A（And, Max, Compare, Select, Sub, ShiftRight, ReduceMax 均在白名单）
- 参考算子: `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis.h`（ComputeMaxExp/ComputeScale 实现模式）

**已知 Pitfall:**
- ReduceMaxWithDataBlock 是 block 级归约（每 32 元素），不是全局归约，不需要 for 循环 + GetValue() 标量方式
- Compare 使用 CMPMODE::NE（不是 CMP_MODE::NE），参考 api_whitelist.md §E
- dstTypeMaxExp 根据 dst_type 不同取不同值：FP4_E2M1->0x0100, FP4_E1M2->0x0000, FP8_E4M3->0x0400, FP8_E5M2->0x0780
- 参考: `docs/knowledge/950/regbase/pitfalls_api.md` §4.4（归约对小尺寸输入的零次迭代问题）

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: exit 0（MaxExp+Scale 逻辑编译通过，ComputeData 仍为 stub）
```

**TDD 检查点:** 编译通过 + maxExpBuffer 和 halfScaleBuffer 写入逻辑完整

**依赖:** Task 2.1

---

### Task 2.3: VF2 — MxQuant 向量函数：ComputeData（FP4 路径）

**Files:**
- Modify: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_mxquant_vf.h`

**实现要点:**
- 填充 ComputeData 子步骤，FP4 量化路径（dst_type=40/41，即 FP4_E2M1 和 FP4_E1M2）
- FP8 路径放到 Task 2.4

**FP4 ComputeData 步骤：**
1. `DataCopy<uint16_t, DIST_DINTLV_B16>` 加载 BF16 数据，分奇偶
2. `DataCopy<uint16_t, DIST_E2B_B16>` 加载 halfScale（每 block 一个值，广播到所有元素）
3. `Mul` 数据与 halfScale（实现缩放）
4. `Interleave` 恢复原始顺序
5. `Cast<int4b_t, bfloat16_t, castTrait>` — BF16 -> FP4（castTrait 含 round_mode）
6. `Pack(DIST_PACK4_B32)` — 4-bit 打包存储
7. `DataCopy` 写入 outQueue

- CastTrait 需要根据 round_mode 模板参数设置 RoundMode（rint/floor/round）
- 参考: `docs/knowledge/950/regbase/api_reference.md` §4（CastTrait 定义）
- 参考算子: `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis.h`（ComputeData FP4 实现）

**已知 Pitfall:**
- DIST_PACK4_B32 用于 4-bit 数据打包（每 8 个 4-bit 值打包为 1 个 32-bit 字）
- E2B_B16 是 Element-to-Broadcast 加载模式，将单个元素广播到整个 RegTensor
- Interleave 用于将奇偶分离的数据恢复为交替排列
- FP4_E1M2 的 dstTypeMaxExp = 0x0000（特殊值），需确保 ComputeScale 中的 Clamp 逻辑正确处理

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: exit 0（FP4 路径完整，FP8 路径仍为 stub 或条件分支跳过）
```

**TDD 检查点:** 编译通过 + FP4 路径从数据加载到打包输出完整

**依赖:** Task 2.2

---

### Task 2.4: VF2 — FP8 量化路径实现

**Files:**
- Modify: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_fp8.h`
- Modify: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_mxquant_vf.h`（添加 FP8 分支调用）

**实现要点:**
- FP8 路径与 FP4 路径的关键差异：需要额外 Cast 到 FP32 再乘 invScale
- 步骤：
  1. 加载 BF16 数据（与 FP4 相同的 DIST_DINTLV_B16 + E2B_B16 halfScale 模式）
  2. `Cast<float, bfloat16_t>` — BF16 -> FP32
  3. `Mul(data_fp32, data_fp32, invScale_fp32)` — FP32 域乘 invScale
  4. `Cast<int8_t, float, castTrait>` — FP32 -> FP8（E4M3 或 E5M2）
  5. `Pack(DIST_PACK_B16)` — 8-bit 打包存储
  6. `DataCopy` 写入 outQueue
- 在 MxQuantVF 中添加 dstType 条件分支：FP4 路径 vs FP8 路径
- 参考算子: `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_not_tail_axis_base_fp8.h`
- 参考算子: `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis_fp8.h`

**已知 Pitfall:**
- FP8 Cast 需要从 FP32 输入（不是从 BF16 直接 Cast 到 FP8）
- DIST_PACK_B16 用于 8-bit 数据打包（每 2 个 8-bit 值打包为 1 个 16-bit 字）
- FP8_E4M3FN 最大值为 448，FP8_E5M2 最大值为 57344 -- 溢出处理需 SAT 模式
- 参考: `docs/knowledge/950/regbase/api_reference.md` §SPR（SetCtrlSpr 与 FP8 相关的 overflow 控制）

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: exit 0（FP4 + FP8 路径均编译通过）
```

**TDD 检查点:** 编译通过 + FP8 路径中包含 FP32 中间 Cast 步骤

**依赖:** Task 2.3

---

### Task 2.5: _regbase.h 完整调度逻辑（CopyIn -> VF1 -> VF2 -> CopyOut）

**Files:**
- Modify: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_regbase.h`

**实现要点:**
- 将 Phase 1 的 CopyIn/Compute/CopyOut stub 替换为完整实现

**Init()（已有骨架，补充细节）：**
- ParseTilingData：从 TilingData 解析所有参数到成员变量
- InitBuffer：分配 inQueue_(2, inputSize), outQueue_(2, outputSize), mxScaleQueue_(2, scaleSize), swigluBuffer_(swigluSize), maxExpBuffer_(workSize), halfScaleBuffer_(workSize), outBuffer_(padWorkSize)
- SetGlobalBuffer：xGm_, yGm_, mxScaleGm_, workspaceGm_

**Process()：**
- `if (GetBlockIdx() >= usedCoreNum_) return;` — 空闲核直接返回
- 双重循环：
  ```
  for (rowBatch: 0 -> blockFactor, step = ubFactorRow)
      for (colBatch: 0 -> numBasicBlocksCol, step = ubFactorCol)
          isPad = (最后一个基本块且数据不满)
          CopyIn(rowBatch, colBatch, actualRows, actualCols, isPad)
          Compute<toBf16Mode, roundMode>(actualRows, actualCols, isPad)
          CopyOut(rowBatch, colBatch, actualRows, actualCols, isPad)
  ```
- 尾核处理：最后一核使用 tailBlockFactor

**CopyIn()：**
- 使用 DataCopyPad 从 GM 搬入 UB（inQueue_）
- activate_dim=-1：加载整行（2H 列），gate 和 up 通过 offset 分离
- activate_dim=-2：需两次 DataCopy（gate 行和 up 行间隔 M*K 元素）
- PaddingMode::Compact 用于非对齐场景

**Compute()：**
- DeQue inQueue_ -> inLocal
- AllocTensor outQueue_ -> outLocal, mxScaleQueue_ -> mxScaleLocal
- 计算 gate/up 地址偏移
- 调用 `SwigluVF<T, IsFloat16, IsBfloat16>(gateAddr, upAddr, swigluLocal, count)`
- 调用 `MxQuantVF<U, toBf16Mode, roundMode>(swigluLocal, outLocal, mxScaleLocal, maxExpLocal, halfScaleLocal, count, f4Emax_, dstType_)`
- EnQue outLocal, mxScaleLocal
- FreeTensor inLocal

**CopyOut()：**
- DeQue outQueue_ -> outLocal, mxScaleQueue_ -> mxScaleLocal
- DataCopyPad 搬出到 GM(y) 和 GM(mxscale)/workspace
- FreeTensor

- 参考算子: `dequant_swiglu_quant/op_kernel/dequant_swiglu_quant_apt.cpp` 的 pipeline 调度模式
- 参考算子: `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis.h` 的 CopyIn/CopyOut 模式

**已知 Pitfall:**
- inQueue_ 使用 double buffer (depth=2)，CopyIn 和 Compute 之间需要正确的 EnQue/DeQue 配对
- DataCopyPad 的 pad 参数计算：padLeft=0, padRight=padCols（基本块尺寸-实际列数），padMode=Compact
- activate_dim=-2 的 gate/up 地址偏移计算复杂：upOffset = M * K * sizeof(T)
- mxscale 的 CopyOut 在奇数 scale 场景需要写入 workspace 而非直接写 GM

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: exit 0（完整 kernel 编译通过）
```

**TDD 检查点:** 编译通过 + Process 中包含完整 CopyIn -> VF1 -> VF2 -> CopyOut 调度链

**依赖:** Task 2.1, Task 2.2, Task 2.3, Task 2.4

---

### Task 2.6: 奇数 Scale Post 处理

**Files:**
- Modify: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_post.h`
- Modify: `ops-nn/quant/SwigluMxQuant/op_kernel/arch35/SwigluMxQuant_regbase.h`（Process 中添加 post 调用）

**实现要点:**
- 当 ceil(axis_dim / blockSize) 为奇数时（TilingKey 个位 = 1 或 5），主计算完成后需要 post 处理
- Post 逻辑：将 workspace 中临时存储的 scale 数据搬运到 mxscale GM 的正确位置
- 在 _regbase.h 的 Process() 末尾，根据 TilingKey 判断是否需要调用 post
- 参考算子: `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_post.h`

**已知 Pitfall:**
- Post 处理涉及跨核同步（多核写入 workspace 后需 barrier）
- workspace 大小 16MB，已在 tiling 中设置
- 奇数 scale 的判定：blockSizeNumInAxis（= ceil(axis_dim/32)）为奇数时触发

**验证:**
```bash
bash build.sh --pkg --soc=ascend950 --ops=SwigluMxQuant -j16
# 预期: exit 0（含 post 处理路径编译通过）
```

**TDD 检查点:** 编译通过 + post 处理函数被 Process() 条件调用

**依赖:** Task 2.5

---

## 附录：关键知识引用

| 知识文件 | 相关章节 | 对应 Task |
|---------|---------|----------|
| `docs/knowledge/950/op_structure_guide.md` | §2.5 plain struct, §2.7 _apt.cpp 模板 | Task 1.1, 1.4 |
| `docs/knowledge/950/tiling_strategies.md` | §1-§5 tiling 概述与框架 | Task 1.3 |
| `docs/knowledge/950/regbase/api_reference.md` | §1 VEC_SCOPE/RegTensor, §2 MicroAPI, §4 CastTrait, §SPR SetCtrlSpr | Task 2.1, 2.2, 2.3, 2.4 |
| `docs/knowledge/950/regbase/api_whitelist.md` | §A 基础计算 API, §E 枚举, §H 不存在 API | Task 2.1, 2.2, 2.3, 2.4 |
| `docs/knowledge/950/regbase/pitfalls_api.md` | §4.0 C 数学函数, §4.1 TilingKey, §4.2 DTYPE_X, §4.4 归约零次迭代 | Task 1.4, 2.2 |
| `docs/knowledge/950/api_reference_host.md` | gert::Shape API, TilingContext API | Task 1.2, 1.3 |
| `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_common.h` | MX 量化常量定义 | Task 1.4 |
| `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis.h` | ComputeMaxExp/Scale/Data FP4 模式 | Task 2.2, 2.3 |
| `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_tail_axis_fp8.h` | FP8 量化路径 | Task 2.4 |
| `dynamic_mx_quant/op_kernel/arch35/dynamic_mx_quant_post.h` | 奇数 scale post 处理 | Task 2.6 |
| `dequant_swiglu_quant/op_kernel/arch35/dequant_swiglu_quant_dynamic_not_full_vf.h` | SwiGLU VF 实现模式 | Task 2.1 |
