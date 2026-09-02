# probe_ara_strided 穿刺结果（迭代 1 / 穿刺 3）

**状态**: ✅ 成功（编译通过 + 5/5 case 精度比对通过 + 设计假设成立，可复用到主线）

**运行环境**: cannsim 仿真（camodel 直接执行方式；实机 Ascend950PR_9579 当前 NPU Alarm 8C4BA00C，真实 NPU 运行暂不可用）

## 1. 任务信息

| 项目 | 内容 |
| --- | --- |
| Task Name | probe_ara_strided |
| TilingKey | ARA_STRIDED（参考编码 7020） |
| Dtype | float16 |
| Memory Strategy | double_buffer + 分母向量 + `Pattern::Reduce::RA` tmpBuffer |
| 穿刺场景 | R 非尾轴（合轴后 (A1, R, A0) 且 A0>1）；主 case `x.shape=[4, 64, 128]`、`axis=[1]` |
| 工程位置 | `ops-nn/norm/l2_normalize/probe/probe_ara_strided/`（Kernel 直调，`--npu-arch=dav-3510`，CANN 9.2.0 工作区版本） |
| 执行方式 | `bash run.sh`（编译 -j16 → gen_data → camodel 仿真 → FP64 golden 比对） |

## 2. 验证摘要

验收口径：fp16 混合容差 `abs(actual-golden) <= atol + rtol*abs(golden)`（rtol=atol=0.001953125）、matched_ratio ≥ 0.99、max_abs_error ≤ 0.1；golden 为 FP64 canndev 公式（先 max 后 sqrt）。

| # | case | shape | 数据形态 | tiling 结果 | matched_ratio | max_abs_error | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 主场景（全载形态） | [4,64,128] | randn | tileA0Len=64, a0Outer=2, tilesTotal=8, rChunk=64（=rSize，单批） | 1.00000000 | 0.00012207 | ✅ PASS |
| 2 | 分载形态 | [2,512,64] | randn | rChunkMax=255（repeat 上限生效），rChunk=255，3 批（255+255+2），跨批 Add | 1.00000000 | 0.00006104 | ✅ PASS |
| 3 | 尾 tile 非对齐 | [3,33,100] | randn | tiles=[64,36]，尾 tile tileCols=36（tileAligned=48，非 2VL），奇数 R=33 | 1.00000000 | 0.00003052 | ✅ PASS |
| 4 | eps-floor 公式顺序判别 | [4,64,128] | 全 1e-4 | 平方和 6.4e-7 < eps=1e-4 → eps 下限生效 | 1.00000000 | 0.00000000（输出全 0.01） | ✅ PASS |
| 5 | fp16 上溢边界 | [4,64,128] | 全 60000.0 | FP32 升精度平方路径 | 1.00000000 | 0.00000000（输出全 0.125） | ✅ PASS |

平台信息（camodel 运行时查询，无硬编码）：`vectorCoreNum=64, ubSize=221184 bytes (216.0 KB)`。
UB 预算自检（DESIGN §3.10 ARA_STRIDED 公式 `(2·es+2·es+4)·rChunk·C + C·4 + tmpBuf ≤ ubSize − 8KB`）全部 PASS（最紧 case 2：200192 + 8192 = 208384 ≤ 221184）。

## 3. 穿刺要点逐项验证

| 穿刺要点 | 验证结论 | 证据 |
| --- | --- | --- |
| `[R, colAlign]` 块搬入（DataCopyPad，srcStride 跨 A0） | ✅ 成立 | `blockCount=rChunk、blockLen=tileCols×es（有效字节）、srcStride=(a0Size−tileCols)×es、dstStride=0`，UB 行按 32B 块对齐落位（行距=tileAligned）；case 1/2/3 全部精确匹配 |
| sqBuf 物化 x²（fp32，寄存器 Cast 升精度） | ✅ 成立 | `LoadAndCast`（DIST_UNPACK_B16 + widening Cast）→ `Mul` → 掩码存 sqBuf；case 5（60000.0）证明平方在 FP32 完成（fp16 直接平方会 inf→y=0，实测 y=0.125 精确） |
| `ReduceSum<Pattern::Reduce::RA>` 列向归约 + 显式 tmpBuffer | ✅ 成立 | 5 参数显式 sharedTmpBuffer 重载（`ReduceSum<float, RA, true>(dst, src, tmpLocal, srcShape, false)`）；tmpBuf 按 `ComputeReduceBufSize`（最小 4KB）Host 推导下发 |
| srcShape[1] 使用 alignedCols（32B 对齐） | ✅ 成立 | `srcShape={rCount, tileAligned}`，tileAligned=AlignUp(tileCols, 16)（fp16 32B 块）；case 3 尾 tile 36→48 非 2VL 仍精确（RA 对 32B 对齐即可，无需 2VL） |
| repeatTime ≤ 255 约束 | ✅ 成立 | Host 两步推导第 3 步 `rChunkMax = max(1, min(R, 255, R_ub))`；case 2 实测 R_ub=271（fp16 C=64 UB 侧）→ 255 上限生效，rChunk=255，3 批拆分正确 |
| rChunk 按 UB 两步推导（先 R_ub 再 min(255)） | ✅ 成立 | step1 `R_ub=⌊(ubSize−8KB−C×4−4096)/(12×C)⌋`（fp16）→ step2 tmpBuf 复核循环 → step3 repeat 上限；仿真 UB=216KB（≠真机典型 248KB）下动态适配正确 |
| 分母向量 + repeat 形态 src1RepStride=0 广播语义 | ✅ 成立 | RegBase 等价实现：分母向量常驻 VF 寄存器、逐行复用（列 chunk 外层/行内层循环），零物化广播 buffer；case 1/2 逐元素精确 |
| 公式顺序红线（先 `Maxs(sq,eps)` 后 `Sqrt`） | ✅ 成立 | case 4 判别力验证：全 1e-4 输入输出全 0.01（=1e-4/sqrt(1e-4)）；若误用 grad 的 sqrt-then-max 顺序会得 1.0（差 0.99，必被容差捕获） |
| double_buffer | ✅ 成立 | `InitBuffer(que, 2, tileElems×es)`，inQueueX/outQueueY 双缓冲 |
| 分载形态跨批累加 | ✅ 成立 | case 2：批 0 RA 直写 denBuf，批 1/2 RA 结果落 sq 头部 + VF Add 逐元素累加进 denBuf（Duplicate 清零初始化），3 批（含尾批 rCount=2）全部正确 |
| 多核 tile 均分 | ✅ 成立 | `tilesTotal = a1Size×a0Outer`，tilesPerCore 均分 + GetBlockIdx 裁剪；case 1 用 8 核、case 3 用 6 核 |
| FP16 输出 CAST_RINT 收缩 | ✅ 成立 | `StoreY`：`Cast<half,float,CAST_RINT>` + `DIST_PACK_B32` 打包写回 |

## 4. 关键发现与实现决策（供主线整合参考）

1. **CANN 9.1.0 → 9.2.0 API 差异：`RoundMode` 命名空间**。9.2.0 中 `RegLayout/SatMode/MaskMergeMode` 在 `AscendC::Reg` 内，但 `RoundMode` 在 `AscendC::` 顶层（`kernel_utils_mode.h`）；同族 grad 与 probe_ar_split_d（基于 9.1.0 编译）使用的 `AscendC::Reg::RoundMode::CAST_RINT` 在 9.2.0 下编译失败。主线（DESIGN 基于 9.2.0 SDK 验证）须用 `AscendC::RoundMode::CAST_RINT`。
2. **`__VEC_SCOPE__` 内循环归纳变量必须为 `uint16_t`**（ccec vector loop 约束，`uint32_t/int64_t` 直接报错）；同族 grad 的 `uint16_t` 写法即为该约束的正确先例。rCount ≤ rChunk ≤ 255、列 chunk 数均无损收敛于 uint16_t。
3. **`UpdateMask<T>(uint32_t&)` 接收左值引用**，不能传 `static_cast<uint32_t>(...)` 临时值；须先落局部变量（同族 grad `sregOuter` 写法）。
4. **`isReuseSource=true` 下 RA 的 dst 可与 src 头部别名**（3510 `reduce_common_ra_reuse_align_3510_impl.h` 树形归约最终结果单次写回 dst，读先于写）：分载形态以 sqBuf 头部作批结果槽位 + VF Add 累加进 denBuf，保持 §3.9 buffer 表（in/out + sqBuf + denBuf + tmpBuf）零额外 buffer。首批（b==0）仍直写 denBuf（无别名、无额外 Add）。
5. **`ComputeReduceBufSize` 公式（max 4KB）与 `isReuseSource=true` 配套**：实测 `!isReuseSource` 路径会把 src 拷入 tmp 工作区（需 ~mainR×dimA 元素），4KB tmpBuf 不足以支撑；主线沿用本穿刺的 `isReuseSource=true`（sq 归约后即弃、x 行仍存活，grad AR 先例同款）。
6. **仿真 UB 容量 ≠ 真机典型值**：camodel 报 216KB（真机 DAV_3510 典型 248KB），运行时 `aclrtGetDeviceInfo(ACL_DEV_ATTR_UBUF_PER_VECTOR_CORE)` 动态查询 + 两步推导正确适配——验证了"禁止硬编码 UB"设计的必要性。
7. **alignedCols 口径（fp16）**：DESIGN §3.4 公式 `⌈tileA0Len×4B/32B⌉×32B/4B` 为 fp32 口径（8 元素对齐）；fp16 下 DataCopyPad dstStride=0 的行落位粒度是 32B/2B=16 元素，故 fp16 取 `AlignUp(tileCols, 16)`（16 ⊂ 8 的倍数，同时满足 RA 对 fp32 src 的 32B 对齐）。主线 tiling 需按 dtype 分档对齐粒度。
8. **+VL slack**：UB→Reg 无掩码满 VL 载入会越过末行有效区，buffer 预算需 `+V_LENGTH` 元素余量（同族 grad dx_strided 先例）；denBuf 同理（`(C+VL)×4`）。

## 5. 工程产物与复现

```text
probe_ara_strided/
├── CMakeLists.txt                  # 直调工程，--npu-arch=dav-3510，-j16
├── op_kernel/
│   ├── l2n_ara_tiling.h            # tiling struct + 两步推导常量/公式
│   └── l2n_ara_kernel.asc          # AraStrided kernel（RA 归约 + 寄存器广播除法）
├── op_host/
│   ├── l2n_ara.asc                 # Host main（平台查询 + tiling 推导 + <<<>>> 直调）
│   └── data_utils.h
├── scripts/
│   ├── gen_data.py                 # 5 种数据形态（randn/eps_floor/fp16_max）
│   ├── golden.py                   # FP64 canndev 公式（先 max 后 sqrt）
│   └── verify_result.py            # fp16 混合容差 + 双门槛
├── run.sh                          # 编译 → 数据 → cannsim 仿真 → 比对（--case1-only/--skip-build）
├── RESULT.md                       # 本文件
└── build/sim_run_all_cases.log     # 完整运行日志留痕
```

复现命令：`bash run.sh`（完整流程）；环境变量 `L2N_A1/L2N_R/L2N_A0/L2N_EPS/L2N_PATTERN` 可覆盖 case 参数。

## 6. 结论与后续

- **穿刺判定：成功**——编译通过（dav-3510/ascend950）、5/5 case 精度通过（matched_ratio 全部 1.0、max_abs_error ≤ 0.00012207 ≪ 0.1）、DESIGN §3.5(4)/§3.9/§3.10 的 ARA_STRIDED 设计假设全部成立，**可整块复用到主线** `l2_normalize_regbase_ara_strided.h`（按 §3 发现 1/2/3/7 适配 9.2.0 API 与 dtype 对齐分档）。
- 残余风险：真机（NPU Alarm 解除后）需回归一次（camodel 为指令级仿真，MTE2/MTE3 时序与真机仍有差异）；eps/NaN/Inf 域外行为仍属 spec `pending_device_probe`，本穿刺未生成域外断言。
