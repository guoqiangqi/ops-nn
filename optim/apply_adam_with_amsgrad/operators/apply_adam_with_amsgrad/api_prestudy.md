# API 预研报告 — ApplyAdamWithAmsgrad Kernel (arch35 / DAV_3510)

> 资料来源：CANN 9.1.0 `asc` devkit interface 头文件（`/root/Ascend/cann-9.1.0/x86_64-linux/asc/include/`），
> 对应 `__NPU_ARCH__ == 3510`（arch35）。本地 `$ASC_DEVKIT_DIR/docs/api/*.md` 未安装，故以官方 devkit
> 头文件（函数签名 + 参数 struct 定义 + `kernel_operator_data_copy_check.h` 约束断言）为权威依据。
> 环境备注：CLAUDE.md 记录环境为 A3/8.5.0，但实际参与 arch35 编译的 devkit 为 cann-9.1.0 `asc`，本报告以其为准。

## 关键结论速览（检视时优先核对）

- 本 kernel **fp32-only**（`T = DTYPE_VAR = float`），全部 vector API 走 **Level 2（count 形参）** 重载，
  `count` 为 `int32_t`；Level 2 不暴露 `repeatTimes`，由 API 内部自动做 repeat 拆分，**无 repeatTimes≤255 约束**。
  代码传入的 `currentNum` 为 `int64_t`，会隐式收窄到 `int32_t` —— 只要单核单次分块元素数 ≤ INT32_MAX 即安全（tiling 保证）。
- `DataCopyPad`（GM↔UB）要求 **UB 侧 LocalTensor 基地址 32B(ONE_BLK_SIZE) 对齐**；`AllocTensor`/`TBuf.Get` 返回的
  tensor 基地址天然 32B 对齐，满足要求。**长度（blockLen）无需 32B 对齐**——这正是 Pad 相对 DataCopy 的用途（自动处理非对齐尾块）。
- arch35 的 `DataCopyExtParams`：`blockLen` 为 **uint32_t**，`srcStride`/`dstStride` 为 **int64_t**（非 arch35 为 uint32_t）。
  `blockLen` 单位是**字节**，须满足 `blockLen % sizeof(T) == 0`，取值范围 `[0, 2097151]`；`blockCount` 范围 `[0, UINT12_MAX=4095]`。
- `EnQue`/`DeQue` 必须成对；`AllocTensor`/`FreeTensor` 必须成对。本 kernel 5 入 + 4 出队列的配对已在下文逐一核验。

---

## 数据搬运

### DataCopyPad
- **函数签名（arch35 / 3510）**
  - GM→UB (MTE2)：
    `template <typename T, PaddingMode mode = PaddingMode::Normal>`
    `void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, const DataCopyExtParams& dataCopyParams, const DataCopyPadExtParams<T>& padParams)`
  - UB→GM (MTE3)：
    `template <typename T, PaddingMode mode = PaddingMode::Normal>`
    `void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, const DataCopyExtParams& dataCopyParams)`  ← **无 padParams**
  - 头文件：`include/interface/kernel_operator_data_copy_intf.h:387-420`
- **对齐要求**
  - GM→UB：`dst`（UB LocalTensor）基地址必须 **32 字节(ONE_BLK_SIZE)对齐**（`CheckGmToLocalPadTensor` → `CheckTensorAlignment(dst, ONE_BLK_SIZE)`，check 头 :356）。
  - UB→GM：`src`（UB LocalTensor）基地址必须 **32 字节对齐**（`CheckLocalToGmPadTensor` → :367）。
  - GM 侧地址无 32B 对齐硬约束（DataCopyPad 的核心价值：自动 pad 处理非对齐搬运）。
- **参数限制（DataCopyExtParams，arch35）**
  - `blockLen`（uint32_t，**单位字节**）：范围 `[0, 2097151]`；GM→UB 时须 `blockLen % sizeof(T) == 0`（check 头 :318-320）。
  - `blockCount`（uint16_t）：范围 `[0, 4095]`（check 头 :312）。
  - `srcStride`/`dstStride`：int64_t，单位为**字节**间隙（block 间 gap）。
  - `DataCopyPadExtParams<T>`：`{isPad, leftPadding, rightPadding, paddingValue}`；`leftPadding*sizeof(T) ≤ 32B`，`rightPadding*sizeof(T) ≤ 32B`（check 头 :328-335）。当 `sizeof(T)==8` 时 paddingValue 仅支持 0。
- **同步机制**：MTE2/MTE3 pipe，需配合 `TQue.EnQue`/`DeQue`（或手工 event）建立生产者-消费者同步；本 kernel 用 TQue 队列自动插同步。
- **代码中的使用位置与核验**
  - GM→UB：`op_kernel/arch35/apply_adam_with_amsgrad_kernel.h:168-172`（var/m/v/vhat/grad）
    - `blockLen = currentNum * sizeof(T)`，T=float→ `currentNum*4`，天然满足 `% 4 == 0` ✅
    - `blockCount=1`、`srcStride=dstStride=0` ✅
    - padParams `{false,0,0,0}` → isPad=false ✅
    - **注意**：`blockLen` 字段类型 uint32_t，代码用 `static_cast<uint32_t>(currentNum * sizeof(T))`（:165）显式转换 ✅
    - **潜在关注点**：`currentNum*sizeof(T)` 上限 2097151 字节 → float 时 currentNum ≤ 524287 元素。ubFactor 若超过该值会越界，需在 tiling 侧核对（见 TILING 条款）。
  - UB→GM：`kernel_operator_data_copy_kernel.h:283-287`（varOut/m/v/vhat）— UB→GM 重载不带 padParams，与签名一致 ✅
  - dst/src 均来自 `AllocTensor`/`Get<float>()`，基地址 32B 对齐 ✅

### DataCopy（未使用）
- 本 kernel 未使用裸 `DataCopy`（Level 2 count 形式要求元素数 32B 对齐，无法处理非对齐尾块）；改用 `DataCopyPad` 正确。

---

## 内存管理

### TPipe.InitBuffer
- **签名**：`template <class T> bool InitBuffer(T& que, uint8_t num, uint32_t len)`（TQue 用）；
  `template <TPosition pos> bool InitBuffer(TBuf<pos>& buf, uint32_t len)`（TBuf 用）。头：`include/interface/kernel_tpipe.h:412,415`
- **约束**
  - TQue 版 `num` 为队列深度（= BUFFER_NUM），`len` 为**单块字节数**；总占用 = `num * len`。
  - TBuf 版仅 `len`（字节），单块无双缓冲。
  - 所有 InitBuffer 分配之和不得超过 UB 物理容量（arch35 UB 192KB 级，具体以 tiling 上限为准）。
- **代码核验**：`kernel_operator_...kernel.h:136-151`
  - 9 个 TQue（5 VECIN + 4 VECOUT）各 `BUFFER_NUM(=1) * ubLength_*sizeof(T)`；
  - 7 个 TBuf（fp32Var/M/V/Vhat/Grad + tmpA + tmpB）各 `ubLength_*sizeof(float)`。
  - **UB 预算**：`(9 + 7) * ubLength_ * 4` 字节 = `64 * ubLength_` 字节。ubFactor 必须使该值 ≤ UB 可用容量，需 tiling 侧核对（PERF/TILING 条款重点）。BUFFER_NUM=1（single_buffer）无双缓冲流水，是本算子已知的性能取舍。

### TQue.AllocTensor / FreeTensor
- **签名**：`template<typename T> LocalTensor<T> AllocTensor()`；`template<typename T> void FreeTensor(LocalTensor<T>& tensor)`。头：`kernel_tpipe.h:53-59`
- **约束**：Alloc 与 Free 必须成对；AllocTensor 返回基地址 32B 对齐；深度=1 时同一 tensor 未 Free 前不可再次 Alloc（会阻塞/断言）。
- **代码核验**
  - CopyIn：5 次 `inQueX_.AllocTensor<T>()`（:157-161）→ LoadAndUpcast 中 5 次 `FreeTensor`（:211-215）成对 ✅
  - LoadAndUpcast：4 次 `outQueX_.AllocTensor<T>()`（:191-194）→ CopyOut 中 4 次 `FreeTensor`（:289-292）成对 ✅

### TQue.EnQue / DeQue
- **签名**：`template<typename T> bool EnQue(const LocalTensor<T>& tensor)`；`template<typename T> LocalTensor<T> DeQue()`。头：`kernel_tpipe.h:60-66`
- **约束**：EnQue（生产端）与 DeQue（消费端）必须成对，构成 pipe 同步；VECIN 队列由 CopyIn EnQue、Compute DeQue；VECOUT 队列由 Compute EnQue、CopyOut DeQue。
- **代码核验**
  - VECIN：CopyIn 5 次 `EnQue`（:174-178）↔ LoadAndUpcast 5 次 `DeQue<T>()`（:185-189）✅
  - VECOUT：DowncastAndStore 4 次 `EnQue<T>`（:255-258）↔ CopyOut 4 次 `DeQue<T>()`（:272-275）✅
  - 时序：CopyIn→Compute(LoadAndUpcast/ComputeAmsgrad/DowncastAndStore)→CopyOut，配对闭合，无悬挂 ✅

### TBuf.Get
- **签名**：`template<typename T> LocalTensor<T> Get()` / `Get(uint32_t len)`。头：`kernel_tpipe.h:181-182`
- **约束**：TBuf（VECCALC）为纯计算暂存，无队列同步语义；同一 TBuf 反复 Get 返回同一块地址（复用），需自行保证读写不冲突。
- **代码核验**：LoadAndUpcast 中 7 次 `Get<float>()`（:196-202）取 fp32 计算视图；这些是 VECCALC 常驻缓存，与 VECIN/VECOUT 不重叠（注释 :204 声明「三组 buffer 全程不重叠」）✅

### ReinterpretCast
- **用途**：LocalTensor 成员方法，按位重解释 dtype（不改数据），用于 T↔float 视图切换。
- **代码核验**：`:205-209`（VECIN T→float）、`:250-253`（float→VECOUT T）。因 fp32-only（T=float），此处 `ReinterpretCast<float>` 实为同型 no-op，语义安全；若后续扩展 fp16/bf16 变体，此处将真正改变元素解释，需重新评估（当前单变体无风险）✅

---

## 向量计算（全部 Level 2 / count 形式）

> 通用约束：Level 2 重载签名 `f(dst, src..., const int32_t& count)`，`count` = 参与计算的元素个数。
> Level 2 由 API 内部处理 repeat 拆分，**不暴露 repeatTimes**，故无「repeatTimes ≤ 255」限制（该限制仅 Level 0 mask+repeatTime 形式）。
> 全部要求 dst/src 为 UB LocalTensor 且 dtype 一致（本 kernel 均为 float）。arch35 上 Div/Sqrt 带可选 `config`（算法/精度模式）模板参数，默认 `INTRINSIC`。

### Adds（binary_scalar，Level 2）
- 签名：`template<typename T> void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue, const int32_t& count)`。头：`kernel_operator_vec_binary_scalar_intf.h:97-99`
- 语义：`dst[i] = src[i] + scalar`。
- 代码用途：`Adds(..., 0.0f, currentNum)` 作为**逐元素拷贝 + dtype 视图搬运**（升精度 :205-209 / 降精度回写 :250-253）以及 `Adds(tmpA_, tmpA_, epsilon_, currentNum)`（:239，加 epsilon）。+0.0f 拷贝对 float 无精度损失 ✅

### Muls（binary_scalar，Level 2）
- 签名：`void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, const T& scalarValue, const int32_t& count)`。头：`:174-176`
- 语义：`dst[i] = src[i] * scalar`。
- 代码用途：`Muls(tmpA_, tmpA_, oneMinusBeta1_/oneMinusBeta2_, ...)`（:224,230）、`Muls(tmpB_, mF_, lrT_, ...)`（:240，先乘 lr_t 缩小量级防溢出）。

### Add（binary，Level 2）
- 签名：`void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)`。头：`kernel_operator_vec_binary_intf.h:76-78`
- 语义：`dst[i] = src0[i] + src1[i]`。允许 dst 与某个 src 同址（in-place），本 kernel `Add(mF_, mF_, tmpA_, ...)`（:225）、`Add(vF_, vF_, tmpA_, ...)`（:231）即 in-place 累加 ✅

### Sub（binary，Level 2）
- 签名：`void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)`。头：`:118-120`
- 语义：`dst[i] = src0[i] - src1[i]`。
- 代码用途：`Sub(tmpA_, gradF_, mF_, ...)`（:223）、`Sub(tmpA_, tmpA_, vF_, ...)`（:229）、`Sub(varF_, varF_, tmpB_, ...)`（:242）。

### Mul（binary，Level 2）
- 签名：`void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)`。头：`:160-162`
- 语义：`dst[i] = src0[i] * src1[i]`。
- 代码用途：`Mul(tmpA_, gradF_, gradF_, ...)`（:228，求 grad²）。src0==src1 同址读安全 ✅

### Max（binary，Level 2）
- 签名：`void Max(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)`。头：`:305-307`
- 语义：`dst[i] = src0[i] > src1[i] ? src0[i] : src1[i]`。
- 代码用途：`Max(vhatF_, vhatF_, vF_, ...)`（:234，vhat_t = max(vhat, v_t)），in-place 到 vhatF_ ✅

### Sqrt（unary，Level 2）
- 签名（arch35）：`template<typename T, const SqrtConfig& config = DEFAULT_SQRT_CONFIG> void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count)`。头：`kernel_operator_vec_unary_intf.h:345-346`
- 语义：`dst[i] = src[i]^0.5`。默认 `SqrtAlgo::INTRINSIC`；可选更高精度模式 `PRECISION_1ULP_FTZ_*`（`reg_compute/kernel_reg_compute_utils.h:107-118`）。
- 精度约束：input 须 ≥ 0（负数结果为 NaN）。vhat_t = max(vhat, v_t)，若初值非负则恒非负；需确认 vhat 初始 GM 值不含负（PREC 条款关注）。
- 代码用途：`Sqrt(tmpA_, vhatF_, currentNum)`（:238）。默认 INTRINSIC 精度，未显式选高精度 config —— 若精度门槛严格可评估切 `PRECISION_1ULP_FTZ_FALSE`（PREC/性能权衡）。

### Div（binary，Level 2）
- 签名（arch35）：`template<typename T, const DivConfig& config = DEFAULT_DIV_CONFIG> void Div(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, const int32_t& count)`。头：`kernel_operator_vec_binary_intf.h:214-217`
- 语义：`dst[i] = src0[i] / src1[i]`。默认 `DivAlgo::INTRINSIC`；可选 `PRECISION_1ULP/0ULP_FTZ_*` 高精度模式。
- 精度/溢出约束：除数（sqrt(vhat_t)+epsilon）须非零——epsilon>0 保证分母 ≥ epsilon，规避除零 ✅。代码注释（:236-237）说明「先乘 lr_t 再除」以防 m_t 量级过大时中间除法溢出 inf，属精度设计（PREC 条款重点核对 epsilon 加法顺序：`sqrt(vhat)+eps` 锁定）。
- 代码用途：`Div(tmpB_, tmpB_, tmpA_, currentNum)`（:241），in-place ✅

---

## 未匹配 API（核心清单外，但代码使用）

- `ReinterpretCast<T>()`：LocalTensor 成员，按位 dtype 重解释（不搬数据）。fp32-only 下为同型 no-op；多 dtype 扩展时需重评（见上）。
- `TBuf<TPosition::VECCALC>.Get<float>()`：VECCALC 暂存视图获取，无队列同步。
- `GlobalTensor.SetGlobalBuffer(ptr, len)`：绑定 GM 地址 + 长度，`Init` 中按 `offset` 分核切分（:129-134）。
- `AscendC::GetBlockIdx()`：取当前 AI Core 块号，用于多核 offset 计算（:109,128）。
- `sqrt(...)`（host/scalar 标量数学，:126）：这是标量 `<cmath>`/内建函数，用于 host 预计算 `lrT_` 标量，**非 vector Sqrt API**，不涉 UB。

---

## 检视重点提示（供 Phase 1 clause-review 引用）

1. **API-* / 内存**：EnQue/DeQue（5 入 4 出）、AllocTensor/FreeTensor 配对已闭合；BUFFER_NUM=1 无双缓冲。
2. **PERF-***：UB 占用 `64 * ubLength_` 字节（16 块 × 4B），需与 tiling ubFactor 上限交叉核对；single_buffer 无 CopyIn/Compute/CopyOut 流水重叠，是已知性能取舍。
3. **PREC-***：全程 fp32 无升降精度；融合差分式（m_t/v_t）减少中间舍入；epsilon 顺序 `sqrt(vhat_t)+eps` 锁定；Div/Sqrt 用默认 INTRINSIC 精度（如需更高精度可选 config 变体）；Sqrt 入参非负性依赖 `max(vhat, v_t)`。
4. **对齐**：DataCopyPad UB 侧基地址 32B 对齐（AllocTensor/Get 保证）；`blockLen(字节) % sizeof(float)==0` 满足；blockLen ≤ 2097151 字节 → ubFactor ≤ 524287（float）需 tiling 保证不越界。
5. **收窄**：`currentNum`（int64_t）→ vector API count（int32_t）与 DataCopyExtParams.blockLen（uint32_t，static_cast）存在隐式/显式收窄，依赖 tiling 保证单次分块规模在范围内。
