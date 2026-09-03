# API 预研报告

> 对象：l2_normalize Kernel 侧（op_kernel/l2_normalize.cpp + arch35/ 全部头文件）
> 文档源：本地 asc-devkit 文档库（/workspace/asc-devkit/docs/zh/api/）+ CANN 9.2.0 SDK 头文件
> （ASCEND_HOME_PATH=/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0，x86_64-linux/asc/include）
> 检索方式：npu-arch 核对代际 → SDK 头文件定位签名 → asc-devkit 官方文档提约束

## 芯片代际

- 分析代际: **DAV_3510（Ascend 950PR/950DT，arch35，`__NPU_ARCH__==3510`，编译宏 `__CCE_AICORE__==310` / `__DAV_C310__`）**
- 判定依据:
  1. 目录结构 `op_kernel/arch35/`（archXX 取 DAV 编号前两位，DAV_3510 → arch35）；
  2. CMakeLists.txt `COMPUTE_UNITS ascend950`；
  3. 代码使用 RegBase 路线 API（RegTensor/MaskReg/__VEC_SCOPE__/AscendC::Reg::Cast）——SDK 头文件中该路线仅 3510/5102/3003/3113 启用；
  4. `l2_normalize_regbase_common.h:42` 的 `#if __CCE_AICORE__ == 310` 分支取 `AscendC::VECTOR_REG_WIDTH`（DAV_3510 云侧核 C310 专属）；
  5. adv_api/reduce/reduce.h 的 3510 impl 分支（reduce_sum_3510_impl.h）。
- 代际特有能力: SIMD-Regbase（本算子主用路线）、SIMT（--enable-simt，与本算子互斥——reduce.h/reg_compute 头文件均 `#error` 禁止同时启用）、FP8/MXFP8/MXFP4/HiF8 Cube、NDDMA、CCU 通算融合、BufferID 同步机制；UB 248KB（DAV_2201 为 192KB）、L0C 256KB、BT 4KB。

---

## 数据搬运

### DataCopyPad（GM↔UB 非对齐搬运，本算子 GM↔UB 主搬运）
- 代际差异: **有**。① 950 新增 `PaddingMode` 模板参数（Normal 默认 / Compact 紧凑模式——所有 block 合并后在末块右侧统一补齐，Compact 下 dstStride/leftPadding/rightPadding 无效），其他代际无此参数；② 950 的 DataCopyExtParams 中 srcStride/dstStride 为 **int64_t**（其他代际 uint32_t），且 srcStride 支持**负值** `[-blockLen, 2^40-1]`（= -blockLen 表示重复搬运同一块），dstStride 范围 [0, 65535]；③ 950 支持 GM→VECCALC 通路；④ GM→UB 走 MTE2 pipe、UB→GM 走 MTE3 pipe（各代一致）。
- 函数签名（950 版）:
  ```cpp
  template <typename T, PaddingMode mode = PaddingMode::Normal>
  __aicore__ inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                                     const DataCopyExtParams& dataCopyParams, const DataCopyPadExtParams<T>& padParams);  // GM->UB, MTE2
  template <typename T, PaddingMode mode = PaddingMode::Normal>
  __aicore__ inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                                     const DataCopyExtParams& dataCopyParams);                                            // UB->GM, MTE3
  ```
- 对齐要求: **UB 侧地址必须 32B 对齐；GM 侧地址 1B 对齐**。GM→UB 方向：dstStride 单位为 dataBlock（32B）；UB→GM 方向：srcStride 单位为 dataBlock（32B），dstStride 单位为字节。
- 参数限制（DataCopyExtParams）:
  - blockCount: uint16_t, [0, 4095]（默认 1）
  - blockLen: uint32_t, [0, 2097151]，**单位 1B（字节）**，必须是 sizeof(T) 整数倍，不可超 UB 空间
  - srcStride/dstStride: 950 为 int64_t（见代际差异）
  - **blockCount 或 blockLen 为 0 时整条指令视为 NOP**
- 参数限制（DataCopyPadExtParams）: isPad（true=用 paddingValue 填充）、leftPadding/rightPadding（元素个数，**各占字节数 ≤ 32B**）、paddingValue（b64 时只能 0）。isPad=false 且未调 SetPadValue 时硬件自动在块右侧填 dummy 至 32B。
- 同步机制: 配合 TQue EnQue/DeQue 使用（MTE2/MTE3 与 V 流水同步由队列框架承担）。
- 精度约束: 无（纯搬运）；UB→GM 非 32B 对齐时框架自动补 dummy 再丢弃，落 GM 的只有 blockLen 有效字节。
- 代码中的使用位置:
  - GM→UB: ar_full_load.h:189、elewise.h:124、ar_split_d.h:224、ara_strided.h:283、multi_seg.h:261（均 `{true,0,0,0}` rightPadding 补零至 32B）
  - UB→GM: ar_full_load.h:203、elewise.h:174、ar_split_d.h:239、ara_strided.h:298、multi_seg.h:542
  - 跨 A0 stride 用法（srcStride 字节 / dstStride 字节）: ara_strided.h:280/296、multi_seg.h:257/540

### DataCopy（RegBase 寄存器搬运重载，UB↔RegTensor）
- 代际差异: **专属路线**——仅 3510/5102/3003/3113（`AscendC::Reg` 命名空间，`__simd_callee__`）。等价于 LoadAlign/StoreAlign（vld/vst 指令）。
- 函数签名:
  ```cpp
  template <typename T = DefaultType, LoadDist dist = LoadDist::DIST_NORM, typename U>
  __simd_callee__ inline void DataCopy(U& dstReg, __ubuf__ T* srcAddr);                  // UB -> RegTensor (vld)
  template <typename T = DefaultType, StoreDist dist = StoreDist::DIST_NORM, typename U>
  __simd_callee__ inline void DataCopy(__ubuf__ T* dstAddr, U& srcReg, MaskReg& mask);   // RegTensor -> UB (vst)
  ```
- 对齐要求（按 dist 取值，**地址 = 基址 + 偏移后整体满足**）:
  - Load: DIST_NORM 32B；**DIST_BRC_B32（标量广播到所有 lane）4B**；**DIST_UNPACK_B16（b16 加载 VL/2 unpack 至 VL）min(32, VL/2)**
  - Store: DIST_NORM_B32 32B；**DIST_PACK_B32（b32 低半 bit 压缩存储）min(32, VL/2)**；DIST_NORM（自动按 T 选 B8/B16/B32）32B
- 参数限制: 单次搬运一个向量寄存器宽度 VL（950: VECTOR_REG_WIDTH=256B → fp32 64 lanes / fp16 128 lanes）；Store 需 MaskReg 控制有效 lane。
- 配对/同步: 须在 `__VEC_SCOPE__` 内使用；与 UB 队列数据交互时需保证 MTE 写→VF 读的可见性（TQue DeQue 已含同步）。
- 代码中的使用位置: common.h:92/95（LoadAndCast：fp32 DIST_NORM 直载 / fp16 DIST_UNPACK_B16 解压载）、common.h:105/109（StoreY：fp32 带_mask / fp16 DIST_PACK_B32 压缩存）、ar_full_load.h:138/158、ar_split_d.h:148/194、ara_strided.h:171/197-200/221-224/255、multi_seg.h:303/324-327/371/392-395/417-420/468/514（含 DIST_BRC_B32 行标量广播，4B 对齐例外即 multi_seg issue item 5）。

---

## 内存管理

### InitBuffer
- 代际差异: 代际无关（TPipe-TQue 框架 API）；但 UB 总容量代际相关（950 为 248KB，DAV_2201 为 192KB），预算须运行时 `GetCoreMemSize` 获取，禁硬编码。
- 函数签名:
  ```cpp
  template <class T> __aicore__ inline bool InitBuffer(T& que, uint8_t num, uint32_t len);   // TQue, num=2 开双缓冲
  template <TPosition bufPos> __aicore__ inline bool InitBuffer(TBuf<bufPos>& buf, uint32_t len);
  ```
- 对齐要求: len 单位字节；**非 32B 对齐时 API 内部自动向上补齐至 32B**（后续搬运涉及非对齐处理，预算计算须计入）。
- 参数限制: num 为每队列 buffer 个数（1=单缓冲，2=double buffer）；所有 InitBuffer 之和 ≤ UB 可用容量。
- 代码中的使用位置: ar_full_load.h:85-90（5 块）、elewise.h:84-85（2 块）、ar_split_d.h:91-96（6 块）、ara_strided.h:100-105（5 块）、multi_seg.h:153-169（8 块）；队列实例含 VREG_SLACK_BYTES=256B（一个完整向量寄存器）冗余，供尾 repeat 全寄存器 vlds 不越界。

### AllocTensor / EnQue / DeQue / FreeTensor
- 代际差异: 代际无关。
- 函数签名: `LocalTensor<T> AllocTensor<T>()`、`void EnQue(const LocalTensor<T>&)`、`LocalTensor<T> DeQue<T>()`、`void FreeTensor(const LocalTensor<T>&)`。
- 配对要求: **AllocTensor→EnQue（生产端）、DeQue→FreeTensor（消费端）严格配对**，泄漏/重复释放会导致队列死锁或 UB 越界。Tensor 大小 = InitBuffer 的 len。
- 生命周期: Alloc 后 EnQue 前仅生产侧可写；DeQue 后 FreeTensor 前仅消费侧可读写；TBuf（VECCALC）用 `Get<T>()` 取整块，无队列配对约束。
- 代码中的使用位置: 全部 5 个计算模板的 CopyIn/CopyOut/Compute（ar_full_load.h:112/150/173/179/190/195/204、elewise.h:116/125/131/132/159/160/166/175、ar_split_d.h:129/151/159/180/181/208/216/225/231/240、ara_strided.h:155/208/238/243/265/275/284/291/299、multi_seg.h:253/262/271/331/339/399/453-454/485-486/496-497/528-529/535/543）。特殊形态：ara_strided.h:205-208/234-238 的 xKeep（numBatches==1 时跨 Pass A/B 复用同一 DeQue tensor，Pass B 结束才 Free——Alloc/Free 仍配对，但生命周期跨多个计算段）。

---

## 向量计算（Reg 路线，均在 `__VEC_SCOPE__` 内、MaskReg 控制）

### Add / Mul / Div（二元）
- 代际差异: Reg 重载专属 3510/5102/3003/3113（LocalTensor 经典重载为代际无关，本代码未用）。
- 函数签名: `template <typename T, MaskMergeMode mode = MaskMergeMode::ZEROING> void Add/Mul/Div(U& dst, U& src0, U& src1, MaskReg& mask)`。
- 参数限制: 操作数均为同 dtype RegTensor；单条指令一个 VL；dst 可别名 src（in-place 允许，如 ar_split_d.h:196 `Sqrt(denReg, denReg, mask)`）。
- 精度约束: fp32 全程（fp16 已在装载时上转，见 Cast）；MaskMergeMode::ZEROING（默认）= mask 外 lane 置零。
- 代码中的使用位置: Mul（平方）ar_full_load.h:137、elewise.h:151、ar_split_d.h:147、ara_strided.h:170、multi_seg.h:302/370；Div（归一化）ar_full_load.h:166、elewise.h:154、ar_split_d.h:203、ara_strided.h:258、multi_seg.h:476/519；Add（分批部分和合并）ara_strided.h:199、multi_seg.h:326/394。

### Cast（Reg 路线 + CastTrait）
- 代际差异: 专属 3510/5102/3003/3113。
- 函数签名: `template <typename T /*dst*/, typename U /*src*/, const CastTrait& trait> void Cast(S& dstReg, V& srcReg, MaskReg& mask)`；CastTrait = {RegLayout, SatMode, MaskMergeMode, RoundMode}。
- 参数限制 / RoundMode:
  - b16→b32 上转（castTraitB162B32, common.h:65-70）: RegLayout::ZERO + MaskMergeMode::ZEROING（mask 外与无效位补 0）、RoundMode::UNKNOWN；
  - b32→b16 收窄（castTraitB322B16, common.h:73-78）: **RoundMode::CAST_RINT**（round-to-nearest-even）、SatMode::NO_SAT、ZEROING。
- 精度约束: 目的位宽 < 源位宽时，MaskReg+RegLayout 作用下 dst 无效元素为 0；**fp32 输出仅支持不饱和模式**；饱和模式需配合 SetCtrlSpr 设置（NO_SAT 已在 trait 中显式声明）。本算子数值链 spec 要求 fp16 上转 fp32 后全程寄存器内 FP32 计算、收窄时 CAST_RINT——与 trait 配置一致。
- 代码中的使用位置: common.h:96（fp16→fp32，LoadAndCast）、common.h:108（fp32→fp16，StoreY）。

### Sub / ReduceMax（核心清单内但本代码未使用）
- 未使用，不预研。

---

## 归约操作

### ReduceSum（高阶 AR/RA 模式，reduce.h:232-244 显式 sharedTmpBuffer 重载）
- 代际差异: **有**。① 950 支持 dtype int32/uint32/float/int64/uint64（A2/A3 仅 float）；② **950 上 srcInnerPad 参数为预留**——接口内部由 srcShape+pattern 自行判断最内层是否 32B 对齐（A2/A3 只支持 true）；③ 3510 有专属 impl（reduce_sum_3510_impl.h，内部走 Reg::ReduceSum 树形归约）；④ 仅 AIV 有效（AIC 直接 return）。
- 函数签名:
  ```cpp
  template <class T, class pattern, bool isReuseSource = false>
  __aicore__ inline void ReduceSum(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                   const LocalTensor<uint8_t>& sharedTmpBuffer, const uint32_t srcShape[], bool srcInnerPad);
  ```
- 对齐要求: srcShape[1]（最内层宽度）决定分支——`(srcShape[1]*sizeof(T)) % 32 == 0` 走对齐路径（使用 tmpAddr），否则走 unaligned-reuse 路径（**isReuseSource 语义**）。ARA 路径代码强制 srcShape[1] 为 32B 对齐宽度（ara_strided.h:177-178 注释为 DESIGN §3.5(4) 红线规则）。
- 参数限制: pattern 仅 AR/RA（二维）；srcShape 维度须与 pattern 一致（当前仅支持二维）；dst/src/sharedTmpBuffer 均须在 UB（VECIN/VECCALC/VECOUT）；**不支持 src 与 dst 地址重叠、sharedTmpBuffer 与 src/dst 地址重叠**（注意 ara_strided.h:189-190 的 `ReduceSum(sqLocal, sqLocal, ...)` dst==src 别名——依赖 isReuseSource=true 时树归约结果已落 src 头部的实现特性，代码注释已记录该依据）。
- 精度约束: 累加器须 FP32（本算子 sq 源即 fp32，满足 accumulator_dtype）；**接口不处理累加溢出，溢出场景不保证精度**。
- tmp 空间: 大小应通过 GetReduceSumMaxMinTmpSize 获取（min 为功能正确下限）；本算子用 kernel 侧公式 ComputeReduceBufSize（common.h:115-120: repeats=ceil(rLengthAlign/64)，bytes=ceil(repeats/8)*8*4，下限 4096B）。
- 代码中的使用位置: AR 模式 ar_full_load.h:147、multi_seg.h:311（srcShape={batch, colsAlign2VL}，2VL=128 fp32 行对齐）；RA 模式 ara_strided.h:182/189、multi_seg.h:379（srcShape={rCount, tileAligned}，tileAligned 为 32B 对齐宽度）。

### ReduceSum（基础 Level 2，一维 count 重载，kernel_operator_vec_reduce_intf.h:182-184）
- 代际差异: **有**。950 支持 half/float/int64/uint64；**非 3510 代际的 impl 在接口内部自带 SetFlag/WaitFlag\<HardEvent::V_S\> 同步（见 vec_reduce_intf_impl.h:1477-1479），3510 分支直接下放 impl、结果回读的 V→S 同步须由调用方自行完成**——代码 ar_split_d.h:157-158 的显式 V_S SetFlag/WaitFlag 即为此约束的正确应对。
- 函数签名: `template <typename T, bool isSetMask = true> __aicore__ inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src, const LocalTensor<T>& sharedTmpBuffer, const int32_t count)`。
- 参数限制: **count ∈ [1, UB 总大小/sizeof(T)]**（ASCENDC_CHECK_VALUE_RANGE）；dst 为单标量结果槽（fp32）；sharedTmpBuffer 在 UB。
- 精度约束: 950 累加方式——Counter 模式且数据量 256~1024B 用方式三（repeat 间向量加法合并），否则方式二（全二叉树）；不处理溢出。
- 代码中的使用位置: ar_split_d.h:154（in-chunk 一维求和，count=cnt 有效长度）。

### ReduceMax（核心清单内但本代码未使用）
- 未使用，不预研。

---

## 代际专属 API（DAV_3510 RegBase 路线）

### RegTensor / VECTOR_REG_WIDTH
- 代际差异: 专属。`AscendC::Reg::RegTensor<T>`（模板 regTrait 支持 RegTraitNumOne/Two）；寄存器宽度常量 `AscendC::VECTOR_REG_WIDTH`（950 = 256B；V_LENGTH = 64 fp32 lanes，common.h:50）。仅在 `__VEC_SCOPE__` 作用域内合法；VF 循环归纳变量须 uint16_t（cce 向量循环规则，代码各处已遵守）。
- 代码中的使用位置: 全部计算模板 `__VEC_SCOPE__` 块内；common.h:42-47（GetVRegSize）。

### MaskReg / CreateMask / UpdateMask
- 代际差异: 专属（3510/5102/3003/3113）。
- 函数签名: `MaskReg CreateMask<T, MaskPattern::ALL>()`（全 lane 有效）；`MaskReg UpdateMask<T>(uint32_t& scalarValue)`。
- 参数限制: **UpdateMask 参数为引用（POST_UPDATE 语义）——每次调用后 `scalarValue = (scalarValue < VL_T) ? 0 : (scalarValue - VL_T)` 自动递减一个寄存器 lane 数**，必须传具名左值（multi_seg.h:323/391/416 注释 "named lvalue (POST_UPDATE ref param)"）；T 支持 b8/b16/b32/b64。
- 资源限制: **MaskReg 物理寄存器上限 8 个**，超出溢出到预留 8K UB 引起性能劣化。
- 代码中的使用位置: 滑动掩码 UpdateMask: ar_full_load.h:135/164、elewise.h:149、ar_split_d.h:145/201、ara_strided.h:168/196/220/254、multi_seg.h:298/323/348/364/391/416/472/512；全量掩码 CreateMask<ALL>: ar_full_load.h:157、ar_split_d.h:190、multi_seg.h:190/380 等。

### SetFlag / WaitFlag（HardEvent::V_S / S_V，ISASI 类）
- 代际差异: ISASI 类别**不保证跨硬件版本兼容**（跨版本兼容须用 TQueSync 版）；950 eventID 范围 0-7（**ID6 系统保留、ID7 为 TPipe 自动同步，不建议直接使用 6-7**）。
- 函数签名: `template <HardEvent event> void SetFlag(int32_t eventID)` / `WaitFlag(int32_t eventID)`。
- 配对/同步要求: **SetFlag 与 WaitFlag 必须成对使用且模板参数 event 与 eventID 完全一致，不匹配会引发 timeout**；SetFlag 只置硬件标志不阻塞源流水。VF 写 UB → S 标量读（GetValue）前须 `SetFlag/WaitFlag<HardEvent::V_S>`；S 写（SetValue）→ VF 读（DIST_BRC_B32 广播）前须 `SetFlag/WaitFlag<HardEvent::S_V>`。**采用 TPipe-TQue 框架时 eventID 应通过 AllocEventID/FetchEventID 获取**（代码用固定 EVENT_ID0，与 TQue 并存——检视关注点：队列框架与手工 eventID 的冲突风险，代码注释标注为 sibling-grad 先例）。
- 代码中的使用位置: ar_split_d.h:157-158（V_S，GetValue 前）、165-166（S_V，DIST_BRC_B32 广播读前）。

### __VEC_SCOPE__
- 代际差异: 专属（Reg 路线作用域宏，编译器提供）。所有 VF 寄存器操作（DataCopy reg 重载/Add/Mul/Div/Maxs/Sqrt/Cast/UpdateMask 使用）须包裹在内；文档示例的规范形态即 `__VEC_SCOPE__ { ... UpdateMask/LoadAlign/计算/StoreAlign ... }`。
- 代码中的使用位置: 全部计算段（ar_full_load.h:128/153、elewise.h:137、ar_split_d.h:139/187、ara_strided.h:162/191/215/249、multi_seg.h:291/316/359/384/409/463/506）。

---

## 未匹配 API（代码中使用但不在核心清单中的）

- **Maxs**: Reg 二元标量比较 `dstReg_i = max(srcReg_i, scalarValue)`（Maxs.md，3510 专属 Reg 路线）。本算子 RED LINE：`Maxs(sum, eps)` 必须在 `Sqrt` 之前（eps 垫底进 sqrt）。位置：ar_full_load.h:159、elewise.h:152、ar_split_d.h:195、ara_strided.h:222、multi_seg.h:418。
- **Sqrt**: Reg 一元（Sqrt.md，3510 专属）。**约束：src 为非正数可能产生未知结果**——即 Maxs(eps) 先行的文档依据；精度模式 INTRINSIC/1ULP_FTZ_TRUE 误差 1ulp，高精度模式 0ulp（代码用默认）。位置：ar_full_load.h:160、elewise.h:153、ar_split_d.h:196、ara_strided.h:223、multi_seg.h:419。
- **Duplicate（经典 LocalTensor 版）**: `Duplicate(dst, scalarValue, count)` 将标量填充 count 个元素（数据填充/Duplicate.md，代际无关；950 额外支持 LocalTensor src 版）。用于 reduce 源/累加器预清零（覆盖 padding lane，防止尾 lane 污染归约）。位置：ar_full_load.h:119、ar_split_d.h:132、ara_strided.h:146/161、multi_seg.h:189/283/350/351。
- **DataCopyExtParams / DataCopyPadExtParams**: DataCopyPad 的参数结构体（约束详见 DataCopyPad 节）。
- **LocalTensor::GetValue / SetValue**: S pipe 标量读写 UB 单元素；GetValue 仅支持 VECIN/VECCALC/VECOUT 位置；VF→S 需 V_S 同步（见 SetFlag 节）。位置：ar_split_d.h:159/164。
- **LocalTensor::GetPhyAddr / GlobalTensor::SetGlobalBuffer**: 取 UB 物理地址（转 `__ubuf__` 指针供 Reg 路线 DataCopy）/ 绑定 GM 基址。位置：SetGlobalBuffer 各模板 Init（ar_full_load.h:77-78 等 5 处）；GetPhyAddr 各计算段。
- **GetBlockIdx**: 获取当前逻辑核索引（多核偏移与裁剪），代际无关。位置：ar_full_load.h:60、elewise.h:67、ar_split_d.h:76、ara_strided.h:81、multi_seg.h:73。
- **AscendC::AlignUp / IsSameType**: 工具函数（对齐取整/类型相等判断），代际无关。位置：ar_full_load.h:72-73、ara_strided.h:93-95、multi_seg.h:109 等。
- **KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)**: 框架宏，声明 kernel 任务类型为纯 AIV（本算子全 Vector，无 Cube）。位置：l2_normalize.cpp:41。
- **REGISTER_NONE_TILING / GET_TILING_DATA_WITH_STRUCT**: 框架宏。两分区 TilingData 结构不同 → 入口不注册统一结构体，各 `if constexpr` 分支用 GET_TILING_DATA_WITH_STRUCT 取各自 plain struct（与 host 侧 GetTilingData\<T\>/memcpy 写入配对语义）。位置：l2_normalize.cpp:42/44/49。
- **ASCENDC_TPL_ARGS_DECL / ASCENDC_TPL_UINT_DECL / ASCENDC_TPL_ARGS_SEL / ASCENDC_TPL_UINT_SEL**: 模板参数声明框架（ascendc/host_api/tiling/template_argument.h），声明 partition/mode 两个 uint8 维度及 6 个实例化组合（partition×mode：ELEWISE/EMPTY/AR_FULLLOAD/AR_SPLIT_D/ARA_STRIDED/MULTI_SEG）。位置：l2_normalize_tiling_key.h:58-85。

---

## 日落 API

比对基线：CANN 920beta2（9.2.0-beta.2）废弃接口清单（clause.get_sunset_api.py 动态拉取）。

- **未检测到日落 API 使用**。
- 说明：日落清单全部为 host 侧符号（Runtime C 的 aclrt*/ACL_ERROR*、Runtime Python 的 acl.op.*/acl.util.*、算子库 aclnn* 系列、libopapi.so / op_proto 头文件路径变更）。本检视范围（Kernel 侧 l2_normalize.cpp + arch35 头文件）为纯 device 侧 AscendC 代码，`#include` 仅含 kernel_tiling/kernel_tiling.h、kernel_operator.h、arch35/*、adv_api/reduce/reduce.h、ascendc/host_api/tiling/template_argument.h，无 aclrt*/aclnn*/acl.op.* 符号引用，无 op_proto inc 路径与 libopapi 链接依赖。词法边界比对（如 aclrtGetVersion 不误匹配 aclrtGetVersionV2 类）无命中。
