# NonZeroWithValue arch35 设计文档

> 设计输入:①A2 TIK 算法(`canndev/ops/built-in/tbe/impl/non_zero_with_value.py`);②参照结构 ops-nn 普通 NonZero 的 arch35 regbase(`index/non_zero/op_kernel/arch35/`)。
> 范围锚定 01 需求:**A5 only / x/value 12 类 dtype(🆕,见 01 §5)/ 严格 2D / transpose=True / 静态 max-size 输出**。

## 1. 范式与模板选型

- 范式:**regbase(Reg 矢量 VF)**,对齐 ops-nn NonZero arch35 既有实现。
- **参照模板:`index/non_zero/op_kernel/arch35/`**(完整 regbase NonZero)。
  - 复用:非零判定 + 压缩 + 跨核前缀和同步 + 坐标生成的整套 VF idiom 与 host tiling 骨架,**可直接迁移**。
  - 差异:NonZero **只出 index+shape**;NonZeroWithValue 额外出 **value**(非零元素值),且限 **2D/fp32/transpose=True**,故只需 NonZero 的 **dim2 坐标主序**一条路径,砍掉 dim1/dim3..8 与另一种排布。
- **不照抄 A2 arch22/TIK**(A2 TIK 仅用于提取语义:坐标主序排布、count 前缀和、nan 判定;不复制其 `vreduce`/DMA 结构)。

## 2. 算法到 arch35 的映射(方案总述)

NonZeroWithValue 是**压缩类(compaction)算子**,核心是"并行找非零 + 保序压缩 + 坐标/值对齐输出",arch35 映射如下:

1. **切核**:按**展平行主序**把 `numel=row*col` 线性切到多核(对齐 A2 与 NonZero:core i 拥有连续线性区间 `[i*numPerCore, ...)`)。
2. **找非零(VF)**:每核逐 UB tile,`DataCopyPad` 载入 x → `CompareScalar<fp32, CMPMODE::NE>(cmpReg, xReg, 0.0f)` 得非零 `MaskReg`;掩码持久化到 UB 供输出遍复用(参照 `VfPerCoreNonZeroNum3` non_zero_base.h:609-656)。
3. **计数遍**:每核 `VfReduceSum` 得本核非零数 → 写 `workspaceGm_[blockIdx*32]` → **`SyncAll()`** → 每核读回全部核计数,算**独占前缀和** `gmOffset_`(本核输出起始)与 `allNum_`(总数)。**确定性来源见 §6.x**。
4. **输出遍**:重建掩码,`Arange` 生成本核全局线性位置 → `GatherMask` 压缩出非零线性 idx → 用 quick-division 常量把线性 idx 拆成 (row, col) 两分量。
5. **value 通道(本算子新增)**:**同一掩码**对 x 值 `GatherMask` 压缩出 `valueReg`,与坐标位置对齐;按 `gmOffset_` 写 `value` 输出(与 index/坐标同序)。
6. **写出**:index 按**坐标主序** `[2, numel]`(row 平面在前、col 平面在后)写 `gmOffset_` 处;value 按 `[numel]` 写 `gmOffset_` 处;`count` 输出写 `allNum_`。

> ⚠️ **排布对齐关键点(必核对)**:A2 `transpose=True` = 坐标主序 `res_gm(2,num)`(row 平面 / col 平面)。NonZero arch35 内部模板名 `trans`/`no_trans` 与 attr **反转**(`needTranspose_=transpose?0:1`),attr `transpose=True` 实际走 **`no_trans` 模板(`ComputOutNo2`/`CopyOut` `[rank,num]`)** —— 这才是坐标主序,与 A2 一致。**实现时以"产出坐标主序 `[2,numel]`"为准,别被模板名误导**(参照报告 §7 曾写成 trans,需现场核对 `ComputOutNo2` 与 `CopyOut` non_zero_base.h:701-712)。

## 3. 调度结构与 TilingKey

入口 `op_kernel/non_zero_with_value.cpp` 按 TilingKey 分发(**仅 2D/fp32/transpose=True,坐标主序**):

| TilingKey | 模板类 / 文件 | 适用条件 |
|---|---|---|
| 1000 | `NonZeroWithValueNull` / non_zero_with_value_null.h | 空张量(numel==0)→ count=0,value/index 不写 |
| 1020 | `NonZeroWithValueGeneral` / non_zero_with_value_general.h | **唯一非空计算路径**:多核 + 按 tile 循环,任意 numel |

- 选择判据(host):非空一律 → general。**不分 full_load / small_mask / big_mask**。
- **为何单一路径(区别于 NonZero 的三路分工)**:NonZero 的 small_mask 存 mask、big_mask 重算 mask、full_load 单核免同步,是为省"输出遍重载 x"。但 **NonZeroWithValue 的 value 通道输出遍必须重载 x(gather 非零值)**,x 既已加载,重算 mask 仅一条 `CompareScalar`(计算,非搬运)近乎免费 → 存 mask 无收益,big_mask/full_load 优化对本算子不成立。故收敛为单一 general:重算 mask + tile 循环,单核小张量(realCoreNum=1 时 SyncAll/前缀和自然退化,offset=0)与超大张量(tile 循环)统一覆盖。
- 相比 NonZero 41 个模板,本算子锁定 2D + 单路径,仅 null + general 两个。

## 4. Tiling 设计

- **核间**:`numPerCore = CeilDiv(numel, coreNum)`,`realCoreNum = CeilDiv(numel, numPerCore)`,尾核取余(对齐 NonZero `.cpp:225-259`)。
- **UB**:计数遍分 x buffer + mask buffer;输出遍另需 **value gather buffer(fp32)** + idx buffer + 坐标 scratch。相比 NonZero 需**额外预留 value 区**(见 §5 改造点 5)。
- **TilingData 字段**(裁剪 NonZero 的 `NonZeroTilingData`,去掉多 rank 相关):
  - `row, col, numel`(2D 专用,替代通用 `inputDims/mulInDimRList`)
  - `realCoreNum, numPerCore, numTailCore, ubFactorNum` + 计数遍/输出遍 loop 字段
  - `tilingKey`;col 的 quick-division 常量 `quickDivColK/quickDivColM`(线性 idx → row=idx/col, col=idx%col)
- host tiling 放 `op_host/arch35/`,`gert::TilingContext` + `IMPL_OP_OPTILING`。

## 5. Kernel 实现要点 / 相对 NonZero arch35 的改造点

基座参照 `non_zero_base.h` 的 dim2 坐标主序路径(单核场景由 general 在 realCoreNum==1 时自然退化覆盖,不单列 full_load)。**逐条改造**:

1. **新增 `value` GM 输出**:def 加第 2 个 `Output("value")`(fp32);kernel 入口签名从 `(x, y, outShape, workspace, tiling)` 改为 **`(x, value, index, count, workspace, tiling)`**(对齐 01 原型:输入→输出→ws→tiling)。注意 A2 输出序是 value,index,count。
2. **value gather 通道**:base 加 `valueGm_`(fp32);输出遍在 `VfComputeIds` 的 `GatherMask` 处,用**同一 `maskReg`** 对 x 值再做一次 `GatherMask` → `valueReg`;新增 `CopyOutValue`(镜像 `CopyOut`,按 `gmOffset_` 写 `allNum_` 个 fp32)。掩码计数遍已持久化,值可在同一 VF 循环 gather,无需额外比较。
3. **count 输出改为显式标量**(与 NonZero 的数据依赖 outShape 机制**不同**):NonZeroWithValue 是**静态 max-size**,不用 `OutputShapeDependOnCompute`。value/index 按 max(numel/2×numel)静态申请;`count` 是普通输出,`blockIdx==0` 写 `count_gm[0]=allNum_` 即可。**删掉 NonZero 的 shape record(0x80000002)那套**。
4. **排布锁定坐标主序**:只保留 `ComputOutNo2`/`CopyOut`(`[rank=2, num]`)路径;index flat = `[row_0..; col_0..]`。删掉 trans([num,rank] 交错)与 no_trans 之外的分支(§2 关键点)。
5. **value dtype 显式 = x dtype**:A2 TIK 把 `res_value_gm` 误声明 int32(靠字节拷贝蒙对),arch35 显式 `GlobalTensor<TValue>`(TValue=value dtype,12 类见改造点 7;A2 int32 误声明不重蹈)。
6. **裁剪多 rank**:去掉 dim1/dim3..8 的坐标分解(`ComputeOutIds3..8`)与对应 quick-div 数组,只留 2D 的 row=idx/col、col=idx%col 两分量。

7. **🆕 x/value 扩展全 12 类 dtype**(见 01 §5;value dtype 恒等于 x,index/count 恒 int32)。原 fp32 路径不动,按 dtype 字节宽分层:
   - **入口**:`using KValue = Conditional<IsSameType<DTYPE_VALUE,bool>, int8_t, DTYPE_VALUE>`——bool 按 int8 实例化(值字节一致,VF 微 API 支持 int8 不支持 bool);模板 `NonZeroWithValueGeneral<KValue, DTYPE_INDEX>`。
   - **计数遍/压缩遍按 `sizeof(TValue)` 三分支**(避免污染已验证的 4 字节路径):
     - `==4`(fp32/int32/uint32):原 regbase 路径不变。
     - `<4`(int8/uint8/int16/uint16):一个 VF 寄存器装 4×/2× 于 int32 的元素,mask 也是 TValue 宽度。计数用 `Select`(TValue 宽 0/1)+`UnPack` 展宽到 int32(1 字节拆 4、2 字节拆 2)分别累加(照母算子 non_zero `VfPerCoreNonZeroNum` 宽度膨胀);索引用 `MaskUnPack` 拆 mask 成 4/2 个 int32 块,逐块 `Arange`(推进 V32)+`GatherMask`;value 用 `GatherMask<TValue>`(本就匹配宽度)+`CreateAddrReg<TValue>` 修步长。
     - `==8`(double/int64/uint64):`GatherMask` 不支持 64 位。**count/index**:reinterpret int64 + `CompareScalar<int64>`(double 先 `ShiftLefts` 丢符号位使 -0.0 判零)+`MaskPack` 压到 int32 宽 + `GatherMask<int32>` 压缩位置。**value 两段式**(学 gather_v2):计数遍已把非零线性位置压进 idxUb[0:count],value 遍读连续位置→减 gmBase 得 tile 局部→`DataCopyGather(RegTensor<int64,RegTraitNumTwo>, xUbPtr, localPos, preg)`(int64 占两个 32 位槽,否则只搬对低 32 位)→对齐 `DataCopy` 写(1:1,不需 DataCopyUnAlign——其不支持 RegTraitNumTwo)。
   - **tiling**:`bytesPerElem`/`ubFactorNum`/`xInputSize`/`valueBufSize` 按 value dtype 字节数(`GetSizeByDataType`)动态算,idx 三平面恒 int32 记账。
   - **idxOutBuf 分配修正**(关键):idx 三平面(压缩 idx/row/col)恒 int32、与 value dtype 无关,kernel `InitBuffer` 必须按 int32 分配(`(ubFactorNum+V32)*sizeof(int32)*3`),**不能按 `xInputSize`**(那是 value 字节数,对 sub-32bit 小 4×,dense+多 tile 时第 3 平面越界踩 valOutBuf → value 每 4 坏 3)。

## 6. 支持范围

| 维度 | arch35 支持 | 相对 A2 |
|---|---|---|
| **dtype** | **x/value 12 类(double/float32/float16/int8/uint8/int16/uint16/int32/uint32/int64/uint64/bool);index/count int32** | **🆕 新增**(A2 实机仅 fp32) |
| shape | 严格 2D | 一致 |
| transpose | 仅 `True`(坐标主序);`False` 不做 | 一致(A2 实机仅 True:AICore 拒 False + AICPU 无本体,见 01 §6.2) |
| 输出语义 | 静态 max-size(value=[numel]/index=[2×numel]/count=[1]) | 一致 |

### 6.x DFX / 边界与异常输入支持声明

| 项 | 声明 |
|---|---|
| **确定性** | ✅ **完全确定,稳定 = 全局行主序**。机制:线性连续切核 + 核内 `GatherMask` 保序 + `SyncAll` + 独占前缀和 `gmOffset_`,等价单线程行主序扫描,**与核调度无关,无原子竞争**。value[k] 与 index 第 k 个坐标严格对应(同 `gmOffset_`/同掩码)。 |
| **空 tensor** | numel==0 → 走 TilingKey 1000(null),`count=0`,value/index 不写(或写 0 长度)。 |
| **inf/nan** | 非零判定 `CompareScalar NE 0.0f`:`nan != 0` 为真 → **nan 算非零**;±inf 算非零;`-0.0 == 0.0` → 负零算零(排除)。与 A2 IEEE 语义一致。 |
| **非连续 / -1-2 动态 shape** | 不涉及(A2 亦不支持;输入按 2D 连续处理)。 |

## 7. 交付物(arch35)

- **文件命名**(现代约定,非 `_apt`):
  - 入口 `op_kernel/non_zero_with_value.cpp`(按 tilingKey 分发 null / general)
  - 调度头 `op_kernel/arch35/non_zero_with_value_{null,general}.h` + 共享 `non_zero_with_value_base.h`
  - tiling `op_host/arch35/non_zero_with_value_tiling_arch35.{cpp,h}`;kernel 侧 struct `op_kernel/arch35/non_zero_with_value_tiling_data.h`
- **def / config**:`op_host/non_zero_with_value_def.cpp`(x → value,index,count;attr transpose,dtype)+ config_regbase + `AddConfig("ascend950")` + `config/ascend950/binary.json`;`ascendc_config.json` 补 ascend950 条目。
- **CMake**:`add_kernel_sources(KERNEL_SRC arch35/non_zero_with_value.cpp COMPUTE_UNITS ascend950)`。
- **通路(对齐 01 §4)**:
  - **GE 图**:`op_graph/non_zero_with_value_proto.h`(`REG_OP(NonZeroWithValue)`)+ infershape(照 `NonZeroWithValueInfer`:value=[numel]/index=[2×numel]/count=[1],rank<2 FAILED)。（geir 图模式真跑闭环为环境后置项，未随本批提供 example。）
  - **tf**:`framework/non_zero_with_value_tf_plugin.cpp`(含 `output_type→dtype` 映射)。
  - **无 aclnn**:对齐 A2(A2 本无 NonZeroWithValue aclnn)。aclnn 架构上 SOC 无关(一份 op_api 跨 SOC,`func.cmake` 无条件编),若建则会泄漏进 A2 包(有接口无 kernel→561000),故不建。
- **tests**:`tests/ut/op_host/arch35/`(tiling UT)+ `tests/ut/op_host/`(infershape UT)。
- **算子资料(docs)**:GE 文档 / README 均须**显式声明"当前仅支持 `transpose=True`"**(及 fp32 only、严格 2D、静态 max-size 输出),对齐 A2 实机支持面(依据见 01 §6.2 证据链)。transpose 属性描述里注明 false 不支持。
- **交付件**:本目录 04_golden(竞品/参考接口)+ 05_test_result/{generalization,precision,performance} xlsx。

## 8. 风险与已解决

- **[实现细节,非风险] 输出排布锚定 A2,不锚 NonZero 模板名**:**输出排布的权威是 A2 算法**(已摸清:坐标主序 `res_gm(2,num)`,`[0,:]`=行/`[1,:]`=列)。NonZero arch35 仅作 VF idiom + 多核压缩的**结构参照**,不是排布真相来源。其 `trans`/`no_trans` 命名与 attr 反转只是"抄哪段搬运骨架"的复用细节——挑产出 A2 坐标主序的那段(实测应为 `ComputOutNo2`/`CopyOut`),**最终以 A2 golden 逐位比对为准**,不靠模板名判断。
- **[已明确] 确定性**:前缀和 + SyncAll 机制天然稳定行主序,value 与坐标共用 `gmOffset_`,不会错位。
- **[已明确] value/index 对齐**:同一掩码 GatherMask,位置天然对齐(A2 靠同掩码 3×vreduce 保证,arch35 同理)。
- **[需评估] 尾块 <32B 对齐**:A2 有"借后核数据凑满 32B / gm 地址回退覆盖"两种 case 防多核踩踏(TIK 417-482)。arch35 `CopyOut`/`GatherMask` 的 unalign store(`DataCopyUnAlign POST_MODE_UPDATE`)是否已覆盖此边界,需在 general 路径多核尾块验证。
- **[已明确] count 语义**:静态 max-size,count 是显式标量输出,不走 NonZero 数据依赖 shape record。
- **[已明确] value dtype**:显式 fp32,不重蹈 A2 int32 误声明。

## 9. 测试与精度验证建议

- **精度判据**:value = 原值拷贝(**逐位相等 binary_equal 可用**,非计算类);index/count = 整数(**逐位相等**)。fp32 无双万分之一松弛需求(不做算术)。
- **覆盖网格**:
  - shape:小(单核)× 中(多核)× 大(tile 循环)——均走 general 单一路径;行主序切核的**跨行边界**、非零稀疏度(全零/全非零/稀疏/稠密)。
  - 对齐:numel 非 32B/64B 对齐、尾核 <8 元素(§8 尾块风险)。
  - transpose=True 固定;dtype fp32 固定。
- **确定性验证**:同输入多跑 ≥3 遍,value/index/count **逐位一致**(压缩类算子偶现风险点:未初始化 UB slack 混入压缩、掩码尾 lane 未清)。
- **DFX**:
  - 空 tensor(numel=0)→ count=0。
  - inf/nan 输入 → nan/inf 计入非零(与 numpy `x != 0` golden 对齐)。
  - 全零输入 → count=0,value/index 空有效区。
- **golden**:必须**竞品接口实现或竞品算子拼接**生成,**禁止 numpy 纯公式**(golden 铁律)。**竞品按通路选**:kernel/geir 通路 → **torch**;tf 通路 → **tf**。NonZeroWithValue 无单一竞品直出 value+index+count,走**竞品算子拼接**:
  - **kernel/geir(用 torch)**:坐标 `torch.nonzero(x)` → `[N,2]` 点主序 → **转置成坐标主序 `[2,N]`**(对齐 A2 `res_gm(2,num)`:行平面/列平面);值 `x[x != 0]`(与 `torch.nonzero` 同序);计数 `torch.nonzero(x).shape[0]`;三者拼成 value/index/count。
  - **tf 通路**:改用 tf 对应算子拼接(`tf.where` 出坐标 + `tf.boolean_mask` 出值 + 转置 + count),别拿 torch 顶替 tf 语义。
  - 落 `04_golden/`;`nan/inf` 用例需确认竞品 `x != 0` 对 nan 判非零(与 arch35 一致)。
- **验证走部署 binary**:`--binary=release`,JIT 仅调试(见 verification.md 铁律)。
