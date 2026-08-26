# API 预研报告

## 芯片代际
- 分析代际: ascend950 (arch35, DAV_3510)
- 判定依据:
  - 目录结构: kernel 源码位于 `op_kernel/arch35/` 子目录，入口文件命名为 `*_arch35.cpp`
  - RegBase 头文件包含链: `reg_load.h` / `reg_store.h` / `reg_convert.h` / `reg_vector.h` 均 `#include "impl/c_api/instr_impl/npu_arch_3510/vector_datamove_impl.h"`，明确指向 npu_arch_3510（即 DAV_3510 / ascend950）
  - 代码使用 `asc_vf_call` + `AscendC::Reg::*` VF 寄存器级 API，这是 ascend950 RegBase 路线的标志性编程模型
  - tiling_key.h 使用 `ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_SEL` 模板编程（ascend950 RegBase 编译期特化机制）
- 代际特有能力: RegBase 路线（VF 寄存器级 API），包括 `asc_vf_call`、`Reg::LoadAlign`、`Reg::StoreAlign`、`Reg::Cast`、`Reg::Muls/Add/Sub`、`Reg::UpdateMask` 等

---

## 数据搬运

### DataCopyPad
- **文档**: `docs/api/context/DataCopyPad(ISASI).md`（Atlas A3 训练/推理系列产品均支持 √）
- **函数签名**:
  - GM→Local: `template <typename T> void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyExtParams& dataCopyParams, const DataCopyPadExtParams<T>& padParams)`
  - Local→GM: `template <typename T> void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyExtParams& dataCopyParams)`
- **对齐要求**:
  - LocalTensor 起始地址需 32 字节对齐
  - GlobalTensor 起始地址无对齐约束
  - leftPadding/rightPadding 字节数均不能超过 32 字节
- **参数限制**:
  - DataCopyExtParams: `blockCount`∈[1,4095] (uint16_t), `blockLen`∈[1,2097151] (uint32_t, 单位字节), `srcStride`/`dstStride` 单位因逻辑位置而异（VECIN/VECOUT 为 dataBlock=32B，GM 为字节）
  - DataCopyPadExtParams<T>: `isPad`(bool), `leftPadding`(元素数), `rightPadding`(元素数), `padValue`(T 类型)
- **代码使用方式**:
  - 标量搬入 (`LoadScalars`): `DataCopyExtParams{1, sizeof(InT), 0, 0, 0}` + `DataCopyPadExtParams<InT>{false, 0, 0, 0}`，单元素 GM→UB
  - 张量搬入 (`CopyIn`): `DataCopyExtParams{1, currentNum*sizeof(T), 0, 0, 0}` + `DataCopyPadExtParams{false, 0, 0, 0}`，非对齐元素数 GM→UB
  - 张量搬出 (`CopyOut`): 仅 `DataCopyExtParams{1, currentNum*sizeof(T), 0, 0, 0}`，UB→GM
- **同步要求**: DataCopyPad 属于 MTE2（GM→UB）或 MTE3（UB→GM）流水，与 S 流水（GetValue）之间需 SetFlag/WaitFlag 同步

### DataCopyExtParams
- **结构体定义**: `{uint16_t blockCount, uint32_t blockLen, uint32_t srcStride, uint32_t dstStride, uint32_t rsv}`
- **代码使用**: 每次搬运 blockCount=1（单连续块），blockLen=元素数×sizeof(T)（字节），stride 均为 0

### DataCopyPadExtParams<T>
- **结构体定义**: `{bool isPad, uint8_t leftPadding, uint8_t rightPadding, T padValue}`
- **代码使用**: `isPad=false, leftPadding=0, rightPadding=0, padValue=0`（不填充，由框架默认处理尾部对齐）

---

## 内存管理

### InitBuffer
- **文档**: `docs/api/context/InitBuffer.md`（Atlas A3 √）
- **函数签名**:
  - TQue: `template <class T> bool InitBuffer(T& que, uint8_t num, uint32_t len)`
  - TBuf: `template <TPosition bufPos> bool InitBuffer(TBuf<bufPos>& buf, uint32_t len)`
- **对齐要求**: len 不满足 32 字节对齐时，API 内部自动向上补齐至 32 字节
- **参数限制**:
  - `num`: 内存块个数（1=不开启 double buffer，2=开启 double buffer）
  - `len`: 每块内存大小（字节）
  - 一个 kernel 中所有 Buffer 数量之和不能超过 64
- **代码使用**:
  - 7 个 TQue: `InitBuffer(que, 1, ubFormer_ * sizeof(T))`（num=1，不开 double buffer）
  - 1 个 TBuf: `InitBuffer(scalarBuf_, SCALAR_COUNT * SCALAR_SLOT_BYTES)` = 3×32=96 字节
- **内存释放**: TPipe 析构时自动释放，无需手动释放

### AllocTensor
- **文档**: `docs/api/context/AllocTensor.md`（Atlas A3 √）
- **函数签名**: `template <typename T> LocalTensor<T> AllocTensor()`
- **约束**: 同一 TPosition 上所有 Queue 连续 AllocTensor 的 Tensor 数量不超过 8（Atlas A3）
- **代码使用**: `varInQue_.template AllocTensor<float>()` 等，7 个输入/输出队列各自 Alloc
- **配对要求**: 必须与 FreeTensor 配对使用

### FreeTensor
- **文档**: `docs/api/context/FreeTensor.md`（Atlas A3 √）
- **函数签名**: `template <typename T> void FreeTensor(LocalTensor<T>& tensor)`
- **代码使用**: 在 Compute 末尾释放输入 Tensor，在 CopyOut 末尾释放输出 Tensor
- **配对要求**: 与 AllocTensor 一一配对

### EnQue
- **文档**: `docs/api/context/EnQue.md`（Atlas A3 √）
- **函数签名**: `template <typename T> bool EnQue(const LocalTensor<T>& tensor)`
- **代码使用**: CopyIn 中输入 Tensor 入队（VECIN），Compute 中输出 Tensor 入队（VECOUT）
- **返回值**: true=入队成功, false=队列已满

### DeQue
- **文档**: `docs/api/context/DeQue.md`（Atlas A3 √）
- **函数签名**: `template <typename T> LocalTensor<T> DeQue()`
- **约束**: 对空队列 DeQue 是异常行为（CPU 调测时报错）
- **代码使用**: Compute 中输入 Tensor 出队，CopyOut 中输出 Tensor 出队

### Get (TBuf)
- **功能**: 从 TBuf 获取 LocalTensor
- **代码使用**: `scalarBuf_.Get<InT>()` 获取标量缓冲区 LocalTensor

---

## 同步

### SetFlag / WaitFlag
- **文档**: `docs/api/context/SetFlag-WaitFlag.md` + `SetFlag-WaitFlag(ISASI).md`（Atlas A3 √）
- **函数签名**: `template <HardEvent event> void SetFlag(int32_t eventID)` / `void WaitFlag(int32_t eventID)`
- **同步类型**: `HardEvent::MTE2_S`（MTE2 流水→S 流水同步）
- **eventID 范围**: Atlas A3 为 0-7
- **配对要求**: SetFlag/WaitFlag 必须成对出现
- **代码使用**: `LoadScalars` 中 DataCopyPad（MTE2）完成后需 GetValue（S），插入 MTE2_S 同步:
  ```
  event_t evt = pipe_.FetchEventID(HardEvent::MTE2_S);
  SetFlag<HardEvent::MTE2_S>(evt);
  WaitFlag<HardEvent::MTE2_S>(evt);
  ```

### FetchEventID
- **文档**: `docs/api/context/FetchEventID.md`（Atlas A3 √）
- **函数签名**: `template <HardEvent evt> TEventID FetchEventID()`
- **功能**: 根据 HardEvent 获取可用 TEventID（不占用 ID，适用于临时使用场景）
- **约束**: 相同流水连续调用若两次 FetchEventID 获取相同 ID，可能导致卡死；复杂场景推荐 AllocEventID
- **代码使用**: `pipe_.FetchEventID(HardEvent::MTE2_S)` 获取 MTE2→S 同步事件 ID

---

## RegBase 专属 API

### asc_vf_call
- **定义文件**: `include/simt_api/common_functions.h`
- **函数签名**: `template <auto funcPtr, typename... Args> void asc_vf_call(dim3 threadNums, Args&&... args)`
- **功能**: 以 SIMT 线程组方式异步调用 VF 计算函数（`__simd_vf__` 标注的函数）
- **参数**:
  - `funcPtr`: VF 函数指针（模板非类型参数，编译期确定）
  - `threadNums`: dim3 线程数（通常为 1，单线程 VF 调度）
  - `args...`: 透传给 VF 函数的参数
- **约束**:
  - 被调函数必须标注 `__simd_vf__`
  - `__simd_vf__` 函数内调用的辅助函数必须标注 `__simd_callee__`
  - 传入的 UB 地址需通过 `(__ubuf__ T*)localTensor.GetPhyAddr()` 转换
  - dav-3510 RegBase 计算必须走此接口；禁止高层 LocalTensor Muls/Add/Sub（编译过但 NPU 静默失效）
- **代码使用**: `asc_vf_call<FusedMulApplyMomentumExternVF<InT, VarCopyT, USE_NESTEROV>>(__ubuf__ addrs..., lr_, momentum_, x2_, count, oneRepeatSize, repeatTimes)`

### Reg::LoadAlign
- **定义文件**: `include/c_api/reg_compute/reg_load.h`（底层 `asc_loadalign`）
- **函数签名**:
  - 基本型: `void LoadAlign(RegTensor<T>& dst, __ubuf__ T* src)`
  - 带偏移: `void LoadAlign(RegTensor<T>& dst, __ubuf__ T* src, int32_t offset)`
  - 带 LoadDist: `template <typename T, LoadDist dist> void LoadAlign(RegTensor<T>& dst, __ubuf__ T* src)`（如 `DIST_UNPACK_B16`）
- **功能**: 从 UB 对齐地址加载一个 VF 寄存器宽度的数据到 RegTensor
- **对齐要求**: src 必须 32 字节对齐（datablock 对齐）
- **代码使用**:
  - FP32 直载: `Reg::LoadAlign(varReg, varAddr + off)`
  - B16 unpack 升精度: `Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(low, src + off)`（half→RegTensor<half>，再 Cast 升 float）
- **约束**: 仅可在 `__simd_callee__` / `__simd_vf__` 函数内调用

### Reg::StoreAlign
- **定义文件**: `include/c_api/reg_compute/reg_store.h`（底层 `asc_storealign`）
- **函数签名**:
  - 基本型: `void StoreAlign(__ubuf__ T* dst, RegTensor<T>& src, MaskReg mask)`
  - 带 StoreDist: `template <typename T, StoreDist dist> void StoreAlign(__ubuf__ T* dst, RegTensor<T>& src, MaskReg mask)`（如 `DIST_PACK_B32`）
- **功能**: 将 RegTensor 数据存储到 UB 对齐地址，支持 mask 控制有效元素
- **对齐要求**: dst 必须 32 字节对齐
- **代码使用**:
  - FP32 直存: `Reg::StoreAlign(varOutAddr + off, varOutReg, mask)`
  - B32 pack 降精度: `Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(dst + off, low, mask)`（Cast 降 half 后 pack 存储）
- **约束**: 仅可在 `__simd_callee__` / `__simd_vf__` 函数内调用

### Reg::Cast
- **定义文件**: `include/c_api/reg_compute/reg_convert.h`（底层 `asc_*2*` 系列）
- **函数签名**: `template <typename DstT, typename SrcT, CastTrait trait> void Cast(RegTensor<DstT>& dst, RegTensor<SrcT>& src, MaskReg mask)`
- **功能**: 寄存器级类型转换（如 half→float 升精度、float→half 降精度）
- **CastTrait 结构体**: `{RegLayout layout, SatMode satMode, MaskMergeMode maskMergeMode, RoundMode roundMode}`
- **代码使用**:
  - B16→B32 升精度: `Reg::Cast<float, T, g_castTraitB16ToB32>(dst, low, mask)`，trait=`{ZERO, UNKNOWN, ZEROING, UNKNOWN}`（加宽转换，RoundMode 无关）
  - B32→B16 降精度: `Reg::Cast<T, float, g_castTraitB32ToB16>(low, src, mask)`，trait=`{ZERO, NO_SAT, ZEROING, CAST_RINT}`（就近舍入）
- **精度约束**: 降精度时 RoundMode 必须显式指定（CAST_RINT=就近舍入）；升精度时 RoundMode 可为 UNKNOWN

### Reg::Muls / Reg::Add / Reg::Sub
- **定义文件**: `include/c_api/reg_compute/reg_vector.h`（底层 `asc_muls` / `asc_add` / `asc_sub`）
- **函数签名**:
  - Muls: `void Muls(RegTensor<float>& dst, RegTensor<float>& src, float value, MaskReg mask)`（标量乘）
  - Add: `void Add(RegTensor<float>& dst, RegTensor<float>& src0, RegTensor<float>& src1, MaskReg mask)`（向量加）
  - Sub: `void Sub(RegTensor<float>& dst, RegTensor<float>& src0, RegTensor<float>& src1, MaskReg mask)`（向量减）
- **支持类型**: float/half/bfloat16_t/int32_t/uint32_t/int16_t/uint16_t/int8_t/uint8_t（代码中仅使用 float）
- **代码使用**:
  - `Muls(gradReg, x1F32, x2, mask)` — grad = x1 × x2
  - `Add(accumTReg, accumTReg, gradReg, mask)` — accum' = accum×μ + grad
  - `Sub(varOutReg, varReg, deltaReg, mask)` — var_out = var - Δv
- **约束**: 仅可在 `__simd_vf__` 函数内调用；输入输出 RegTensor 类型必须一致（计算域恒 float）

### Reg::UpdateMask
- **定义文件**: `include/c_api/reg_compute/reg_vector.h`（底层 `asc_update_mask_b32`）
- **函数签名**: `MaskReg UpdateMask<T>(uint32_t& scalar)`（模板参数 T 决定 mask 位宽：b8/b16/b32）
- **功能**: 根据剩余元素数 scalar 生成 mask 寄存器，用于尾部非满 repeat 的元素控制
- **代码使用**: `mask = Reg::UpdateMask<float>(sreg)`，每轮 repeat 前更新 mask，sreg 递减 oneRepeatSize
- **约束**: scalar 为引用传递，UpdateMask 内部可能修改其值；仅可在 `__simd_vf__` 函数内调用

### Reg::RegTensor<T>
- **类型定义**: VF 寄存器级 Tensor 类型，对应底层 `vector_float` / `vector_half` 等
- **代码使用**: `Reg::RegTensor<float> varReg, accumF32, ...` 声明 VF 寄存器变量
- **约束**: 仅可在 `__simd_callee__` / `__simd_vf__` 函数内声明和使用

### Reg::MaskReg
- **类型定义**: mask 寄存器类型，对应底层 `vector_bool`
- **代码使用**: `Reg::MaskReg mask` 声明 mask 变量，由 `UpdateMask` 赋值
- **约束**: 传给 Reg::StoreAlign / Reg::Cast / Reg::Add / Reg::Muls / Reg::Sub 控制 active 元素

### Reg::CastTrait
- **结构体定义**: `{RegLayout layout, SatMode satMode, MaskMergeMode maskMergeMode, RoundMode roundMode}`
- **枚举值**:
  - RegLayout: `ZERO`（零扩展布局）
  - SatMode: `UNKNOWN`（未知/不关心）、`NO_SAT`（不饱和）
  - MaskMergeMode: `ZEROING`（清零合并模式）
  - RoundMode: `UNKNOWN`（加宽转换时无关）、`CAST_RINT`（就近舍入）
- **代码使用**: 定义两个 constexpr CastTrait 常量 `g_castTraitB16ToB32` 和 `g_castTraitB32ToB16`

### Reg::LoadDist / Reg::StoreDist
- **LoadDist**: `DIST_UNPACK_B16` — B16 数据 unpack 加载（half/bfloat16 从 UB 加载到 RegTensor<half> 时使用，将 16-bit 数据 unpack 到寄存器）
- **StoreDist**: `DIST_PACK_B32` — B32 数据 pack 存储（RegTensor<float> Cast 降为 RegTensor<half> 后，将 16-bit 数据 pack 存储到 UB）

### __simd_callee__ / __simd_vf__ / __ubuf__ / __gm__
- **__simd_vf__**: VF 计算函数属性，标注的函数作为 asc_vf_call 的被调函数
- **__simd_callee__**: VF 辅助函数属性，标注的函数可被 __simd_vf__ 函数内调用（传 RegTensor 引用）
- **__ubuf__**: UB（Unified Buffer）地址空间限定符，用于函数参数中 UB 指针
- **__gm__**: GM（Global Memory）地址空间限定符，用于 SetGlobalBuffer 参数中 GM 指针

---

## 其他 API

### GetVecLen
- **定义**: 返回 VF 向量长度（VL），单位为字节
- **代码使用**: `AscendC::GetVecLen() / sizeof(float)` 计算 oneRepeatSize（FP32 每轮 repeat 元素数 = VL/4 = 64）
- **约束**: 编译期常量，arch35 VL=256 字节

### CeilDivision
- **定义文件**: `impl/basic_api/utils/kernel_utils_ceil_oom_que.h`
- **函数签名**: `int32_t CeilDivision(int32_t num1, int32_t num2)` — 返回 ceil(num1/num2)
- **代码使用**: `CeilDivision(currentNum, oneRepeatSize)` 计算 repeat 次数
- **约束**: num2=0 时返回 0

### GetBlockIdx
- **文档**: `docs/api/context/GetBlockIdx.md`（Atlas A3 √）
- **函数签名**: `int64_t GetBlockIdx()`
- **功能**: 获取当前核 index，用于多核偏移量计算
- **代码使用**: `blockFormer * AscendC::GetBlockIdx()` 计算本核数据偏移

### GetPhyAddr (LocalTensor)
- **文档**: `docs/api/context/GetPhyAddr.md`（Atlas A3 √）
- **函数签名**: `uint64_t GetPhyAddr() const`
- **功能**: 返回 LocalTensor 的物理地址
- **代码使用**: `(__ubuf__ float*)varLocal.GetPhyAddr()` 将 LocalTensor 地址转为 __ubuf__ 指针传给 asc_vf_call

### GetValue (LocalTensor)
- **文档**: `docs/api/context/GetValue.md`（Atlas A3 √）
- **函数签名**: `PrimType GetValue(const uint32_t index) const`
- **功能**: 获取 LocalTensor 指定索引的数值（S 流水操作）
- **约束**: 仅 TPosition 为 VECIN/VECCALC/VECOUT 时支持；使用前需确保数据已搬入（MTE2→S 同步）
- **代码使用**: `scalarLocal.GetValue(OFF_LR)` 读取标量值

### SetGlobalBuffer (GlobalTensor)
- **文档**: `docs/api/context/SetGlobalBuffer.md`（Atlas A3 √）
- **函数签名**: `void SetGlobalBuffer(__gm__ PrimType* buffer, uint64_t bufferSize)`
- **功能**: 传入 GM 地址初始化 GlobalTensor
- **代码使用**: `varGm_.SetGlobalBuffer((__gm__ float*)var + blockOffset, blockLength_)`

---

## Tiling 宏 / 模板编程

### GET_TILING_DATA_WITH_STRUCT
- **功能**: 从 tiling GM 地址解析 TilingData 结构体
- **代码使用**: `GET_TILING_DATA_WITH_STRUCT(FusedMulApplyMomentumExternTilingData, tilingData, tiling)`

### REGISTER_TILING_DEFAULT
- **功能**: 注册默认 TilingData 类型（NPU 编译期模板路径）
- **代码使用**: `REGISTER_TILING_DEFAULT(FusedMulApplyMomentumExternTilingData)`

### ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_SEL
- **定义文件**: `ascendc/host_api/tiling/template_argument.h`
- **功能**: RegBase 模板参数声明与选择，实现编译期 TilingKey 特化
- **代码使用**: `ASCENDC_TPL_ARGS_DECL(FusedMulApplyMomentumExtern, ASCENDC_TPL_UINT_DECL(USE_NESTEROV, 8, ASCENDC_TPL_UI_LIST, 0, 1))` 声明 USE_NESTEROV 参数（取值 0 或 1）

### TILING_KEY_IS
- **功能**: CPU UT 路径中根据 TilingKey 分派模板变体
- **代码使用**: `if (TILING_KEY_IS(1))` 分派 Nesterov 模式（仅 `__CCE_KT_TEST__` 路径）

---

## 日落 API
- **比对结果**: 代码中使用的所有 kernel 侧 API（DataCopyPad、InitBuffer、AllocTensor、FreeTensor、EnQue、DeQue、SetFlag、WaitFlag、FetchEventID、asc_vf_call、Reg::LoadAlign/StoreAlign/Cast/Muls/Add/Sub/UpdateMask、GetVecLen、CeilDivision、GetBlockIdx、GetValue、SetGlobalBuffer、GetPhyAddr）均 **未出现在日落 API 清单**中
- **日落清单范围**: 当前日落清单（CANN 920beta1 / 9.2.0-beta.1）仅涉及 Runtime API(C/Python) 和算子库 aclnn* 接口，不涉及 kernel 侧 AscendC API
- **结论**: 无日落 API 风险
