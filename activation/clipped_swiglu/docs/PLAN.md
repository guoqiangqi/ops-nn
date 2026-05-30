# Clipped SwiGLU 实现计划 (Ascend 950 / DAV_3510)

## 文件清单 (A5)

```
op_kernel/
├── clipped_swiglu.cpp              ← A3 入口 (extern "C", TILING_KEY_IS)
├── clipped_swiglu_apt.cpp          ← A5 入口 (template<uint64_t...>, TYPE_X)
├── clipped_swiglu.hpp              ← A3 内核类 (ClippedSwigluBase<T>)
└── arch35/
    ├── clipped_swiglu_tiling_key.h   ← TPL arg 声明 (isInterleaved, isGroup)
    ├── clipped_swiglu_tiling_data.h  ← ClippedSwigluArch35TilingData
    └── clipped_swiglu_kernel.h       ← ClippedSwigluKernel<T, bool, bool>

op_host/
├── clipped_swiglu_tiling.cpp       ← A3 tiling (TilingRegistry dispatch)
├── clipped_swiglu_tiling.h         ← A3 tiling class + Arch35 函数声明
├── clipped_swiglu_tiling_arch35.cpp ← A5 tiling (ClippedSwigluArch35Tiling)
├── clipped_swiglu_def.cpp          ← OpDef (A3+ascend950 双配置)
├── clipped_swiglu_infershape.cpp   ← 共享 infer shape
└── config/
    ├── ascend910b/clipped_swiglu_binary.json
    ├── ascend910_93/clipped_swiglu_binary.json
    └── ascend950/clipped_swiglu_binary.json

docs/
├── DESIGN.md
└── PLAN.md
```

## 核心实现要点

### 1. TilingKey (TPL 变量化)
- `GET_TPL_TILING_KEY(isInterleavedKey, isGroupKey)` 生成 key
- `isInterleaved` (LSB): `TPL_INTERLEAVED_FALSE(0)` / `TPL_INTERLEAVED_TRUE(1)`
- `isGroup` (bit1): `TPL_NO_GROUP_INDEX(0)` / `TPL_GROUP_INDEX(1)`

### 2. UB 2D 分块 (CountUbFactor)
- `ubFactor = floorDiv((ubSize - groupBuf) / sizeof(dtype) / 7, oneBlockNum) * oneBlockNum`
- `ubHFactor = ubFactor, ubBFactor = 1` (默认)
- 左右模式 + H小: `ubHFactor = floorDiv(dimH, oneBlockNum) * oneBlockNum; ubBFactor = ubFactor / ubHFactor`
- 分母 7 = inputUb(4) + outputUb(2) + vectorUb(1)

### 3. 多核切分 (ComputeCoreSplit)
- 奇偶: `hBlockFactor = ceilDiv(pairTotal, coreNumAll); realCoreNum = ceilDiv(pairTotal, hBlockFactor)`
- 左右: B优先 → bCore; 剩余核给H → hCore; realCoreNum = bCore * hCore

### 4. VF 计算 (ComputeVfSwiglu)
- 输入: actAddr/gateAddr (分离), 输出: swigluUbAddr
- half/bf16: DIST_UNPACK_B16 → Cast(float) → DeInterleave → Sig(act)+Clamp(gate) → Mul → Cast(dtype)+DIST_PACK_B32
- float: DataCopy → DeInterleave → Sig+Clamp → Mul → DataCopy
- 尾块: UpdateMask(tail)

### 5. A3/A5 分发
- `TilingForClippedSwiglu` (A3 tiling.cpp): `if (IsRegbaseSocVersion(context)) return Tiling4ClippedSwigluArch35(context)`
- `IsRegbaseSocVersion`: 检测 `NpuArch::DAV_3510` / `DAV_5102`

## 编译流程

1. ASCENDC_TPL_ARGS_DECL 声明参数
2. ASCENDC_TPL_SEL 声明 3*dtype × 4 组合的模板实例
3. ASCENDC_TPL_SEL_SET 映射到 kernel function template
4. `clipped_swiglu_apt.cpp` 使用 `TYPE_X` + 模板参数实例化
5. `ExtendCfgInfo("opFile.value", "clipped_swiglu_apt")` 指向 A5 核文件
