# probe_multi_seg 验证结果（RESULT）

| 项目 | 内容 |
|------|------|
| **任务** | l2_normalize 迭代一 穿刺4：MULTI_SEG（TilingKey 参考编码 7030） |
| **状态** | ✅ 成功（编译通过 + cannsim 仿真 9/9 用例精度通过 + 确定性 bitwise 通过） |
| **运行环境** | **cannsim 仿真**（camodel，`tools/simulator/dav_3510`，SoC 映射 Ascend950PR_9589；`CMAKE_ASC_RUN_MODE=sim` 链接）。实机 Ascend950PR_9579 当前 NPU Alarm（8C4BA00C）不可用，未做真机运行，如实标注。 |
| **日期** | 2026-09-03 |
| **dtype / 内存策略** | float16；double_buffer（inQueueX/outQueueY DB=2）+ 段间 partial 累加器（最内 A0 列向量口径，复用 AR/ARA 局部 buffer：sqBuf/tmpSumBuf/partialBuf/accBuf/denBuf/tmpBuf） |

---

## 1. 验证摘要

| 验证项 | 结果 | 详情 |
|-------|------|------|
| 编译 | ✅ 通过 | ascend950 目标（`--npu-arch=dav-3510`），`make -j16`，0 error / 0 warning |
| 运行（cannsim 仿真） | ✅ 通过 | 9/9 用例完成，`all cases done`，零 ERROR / 零断言（含对齐检查） |
| 精度比对 | ✅ 通过 | FP64 golden（canndev 公式，先 max 后 sqrt）；matched_ratio = 1.0000（≥0.99）；max_abs_error ≤ 0.000244（≤0.1）；fp16 rtol=atol=0.001953125 混合容差 |
| 确定性 | ✅ 通过 | 同 tiling 重复运行 ≥2 次，9/9 用例输出 **bitwise 一致**（spec `determinism.bitwise_reproducible: true`） |
| spec boundary case 4 | ✅ 通过 | x.shape=[2,3,4]、axis=[0,2]（多轴归约保持维度，分母内部 broadcast 回 x.shape）；输出与 FP64 golden 在 fp16 上 bitwise 一致 |

### 用例矩阵与结果（全部 float16）

| # | 用例 | shape × axis | 覆盖点 | n | matched | max_abs | bitwise | 结果 |
|---|------|--------------|--------|---|---------|---------|---------|------|
| 1 | bc4（必测） | [2,3,4]×[0,2] | spec boundary case 4；R-A-R 前置 A[1]→ARAR；2 段 | 24 | 1.0000 | 0.000183 | OK | PASS |
| 2 | arar_2grp | [2,3,4,5]×[1,3] | A-R-A-R；2 分组多核（2 cores）；eps=0（spec boundary eps=0 路径） | 120 | 1.0000 | 0.000217 | OK | PASS |
| 3 | rar_ara | [2,3,4,5]×[0,2] | 末维为 A：最内段走 **ARA 局部策略**（Pattern::Reduce::RA 列向归约） | 120 | 1.0000 | 0.000200 | OK | PASS |
| 4 | ararar_5d | [2,3,4,5,6]×[0,2,4] | 3 段 R；2 个段间 A 维（累加器平坦折算 accStride） | 720 | 1.0000 | 0.000105 | OK | PASS |
| 5 | arar_8d | [2]⁸×[1,3,5,7] | 4 段 R、8 维（spec rank 上界邻域）；2 分组多核 | 256 | 1.0000 | 0.000121 | OK | PASS |
| 6 | ara_rowsplit | [2,3,300,4]×[0,2] | ARA 段 R=300 > 255：**行分批**（rChunk=255+45）+ 批间 Add 合并 | 7200 | 1.0000 | 0.000030 | OK | PASS |
| 7 | ar_colsplit | [3,4,8000]×[0,2] | AR 段 R=8000 超单批：**列分 chunk**（chunkCols=2000×4）+ 跨 chunk partial 累加 | 96000 | 1.0000 | 0.000004 | OK | PASS |
| 8 | ar_rowsplit | [2,1024,4]×[0,2] | AR 段 A0=1024 超行批：**行分批**（ubFactorN=264×4 批）+ 槽位偏移累加 | 8192 | 1.0000 | 0.000244 | OK | PASS |
| 9 | ara_colsplit | [2,3,10,2048]×[0,2] | ARA 段 A0=2048 超列 tile：**A0 列切分**（tileA0Len=1024×2） | 122880 | 1.0000 | 0.000221 | OK | PASS |

> 合计 236,560 元素 × 2 遍扫描 × 2 轮仿真（determinism）；单轮仿真约 11 分钟（TmSim 串行模式，Total tick 605,942）。

---

## 2. 实现与 DESIGN.md Design Contract 一致性

| Design Contract 条目 | 落实情况 |
|---------------------|----------|
| **Compute Chain（§3.5/§3.6）**：`y = x / sqrt(max(Σx², eps))`，**先 Maxs 后 Sqrt**（eps 位于 sqrt 内部，与同族 grad 顺序相反） | ✅ `ComputeDenominator()` 中 `Maxs(denReg, accReg, eps) → Sqrt(denReg, denReg)`，注释显式标注红线，未照抄 grad 的 Sqrt→Maxs |
| **Programming Model（§3.1）**：RegBase 四层（Host tiling → kernel outer shell TPipe/TQue/TBuf → UB CopyIn/Compute/CopyOut → VF `__VEC_SCOPE__` RegTensor/MaskReg） | ✅ 完整四层；host 侧 tiling 复现 DESIGN §3.4 推导（合轴→前置 A[1]→strides/accStrides→UB 预算求解→多核分组） |
| **MULTI_SEG 嵌套展开（§3.5(5)，multi-axis-transform.md）**：每段 R 依"右侧是否还有 A 维"独立走 AR/ARA 局部策略；≥5 维统一 PadDimOne/前置 A[1] 口径 | ✅ 递归模板 `Traverse<kDim>` 编译期展开（运行期无递归）；末维为 R → AR 局部策略（Pattern::Reduce::AR 行归约，行标量写入列向量槽位=单槽退化形态）；末维为 A → ARA 局部策略（Pattern::Reduce::RA 列向归约，partial 向量逐元素 Add 合并）；外层 R 段嵌套循环 + 段间 partial 累加 |
| **段间 partial 累加器（§3.9 MULTI_SEG 行）**：恒按最内 A0 列向量（alignedCols × fp32）口径分配核算 | ✅ accBuf/denBuf 按 alignedAcc（物理槽位）× fp32；累加次序固定（循环升序 + 批次升序）→ determinism bitwise 验证通过 |
| **API Constraints（§3.6/§3.7）**：ReduceSum 显式 tmpBuffer 重载；AR 行 stride 2VL（fp32 128）对齐；RA srcShape[1] 用 32B 对齐列数；repeatTimes ≤ 255 | ✅ `ReduceSum<float, Pattern::Reduce::AR/RA, true>(dst, src, tmpBuf, srcShape, false)`（显式 sharedTmpBuffer，计入 UB 预算）；AR sq 行距 `AlignUp(colC,128)`；RA `srcShape[1]=AlignUp(cB,8)`；rChunk ≤ 255 |
| **Precision Strategy（§4.2/§5.2）**：FP16 全链 FP32 中间计算（VF 寄存器 Cast，不物化 FP32 中间输入）；输出 CAST_RINT 收缩；FP64 golden | ✅ `MsLoadAndCast`（b16→b32 widening ZEROING）/ `MsStoreY`（CAST_RINT + DIST_PACK_B32）；sq/累加器/分母恒 fp32；golden 为 FP64 canndev 公式 |
| **Memory Strategy（§3.9/§3.10）**：输入/输出队列双缓冲；分母广播零物化；UB 预算逐项核算 | ✅ `InitBuffer(que, 2, ...)`；AR 每行分母 `DIST_BRC_B32` 标量广播、ARA 分母向量常驻寄存器逐行复用（零物化广播 buffer）；host/kernel 同口径成本公式（含 ReduceSum tmpBuffer、+VL 装载裕量），probe 预算 192KB−8KB（真实 Host 按 §3.4 用 PlatformAscendC 动态获取，直调 host 无该接口，见 §5 简化说明） |
| **废弃宏禁令**：禁用 `TILING_KEY_IS` / `BEGIN_TILING_DATA_DEF` | ✅ 未使用（直调工程单模板，无 TilingKey 分发需求；主线分发按 §3.2 走 ASCENDC_TPL，迭代二整合验证） |

**公式顺序红线复核**（验收标准 4）：kernel 中分母计算为 `Maxs(squareSum, eps)` 在前、`Sqrt` 在后（`ComputeDenominator`），eps 位于 sqrt 内部；golden 同序（`np.sqrt(np.maximum(s, eps))`）。✅

---

## 3. Host tiling 推导结果（9 用例）

| 用例 | dims | segs | endsWithA | groups | accTotal→alignedAcc | 关键批参数 |
|------|------|------|-----------|--------|--------------------|-----------|
| bc4 | 4（A1,R2,A3,R4） | 2 | 0 | 1 | 3→8 | ubFactorN=3, chunkCols=4 |
| arar_2grp | 4（A2,R3,A4,R5） | 2 | 0 | 2 | 4→8 | ubFactorN=4, chunkCols=5 |
| rar_ara | 5（A1,R2,A3,R4,A5） | 2 | 1 | 1 | 15→24 | rChunk=4, tileA0Len=5 |
| ararar_5d | 6（A1,R2,A3,R4,A5,R6） | 3 | 0 | 1 | 15→24 | ubFactorN=5, chunkCols=6 |
| arar_8d | 8（A2,R2,A2,R2,A2,R2,A2,R2） | 4 | 0 | 2 | 8→32 | ubFactorN=2, chunkCols=2 |
| ara_rowsplit | 5（A1,R2,A3,R300,A4） | 2 | 1 | 1 | 12→24 | rChunk=255, tileA0Len=4 |
| ar_colsplit | 4（A1,R3,A4,R8000） | 2 | 0 | 1 | 4→8 | ubFactorN=4, chunkCols=2000 |
| ar_rowsplit | 4（A1,R2,A1024,R4） | 2 | 0 | 1 | 1024→1024 | ubFactorN=264, chunkCols=4 |
| ara_colsplit | 5（A1,R2,A3,R10,A2048） | 2 | 1 | 1 | 6144→6144 | rChunk=10, tileA0Len=1024 |

（合轴规则验证：size=1 A 维消除、相邻同类型合并、R 开头前置 A[1]——全部按 DESIGN §3.4 Step 3 消歧：size=1 的 R 维保留。）

---

## 4. 关键发现（整合阶段必读）

### 4.1 段间累加器 32B 对齐约束（重要）

DAV_3510 的 `RV_VLD/RV_VST`（VF 整 VL 装载/写回）要求 UB 地址 **32 字节对齐**。段间 partial 累加器的
合并/分母向量装载若在任意 4B 槽位偏移发起（如 accStride=5 → 字节偏移 20/40），仿真/硬件直接 misalign 断言
（修复前日志：`build/sim_run0.log`，62 条 `check_addr_aligned` 错误）。

**已验证修复**（详见 `issues/issue_20260903_multi-seg-acc-alignment_01.md`）：
累加器物理布局按 32B 粒度填充——最内 extent 块 `AlignUp(extent, 8)`、外层 A 维步进取内层物理块宽；
`ubFactorN`/`tileA0Len` 收敛到 8 的倍数（行批/列 tile 起点恒 8 倍数）；填充槽位恒零无害。
`DIST_BRC_B32` 标量广播实测容忍 4B 对齐（与 grad 用法一致），无需处理。

### 4.2 求解次序

AR 侧批参数求解须以小行批（rowsFloor=8）为基准解最大 chunkCols，再最大化 ubFactorN——
否则全行批先求解会把列 chunk 过度收缩（case 8 曾被收缩到 chunkCols=1，仿真时间劣化 5×+）。

### 4.3 仿真特性记录

- cannsim（camodel dav_3510）为 TmSim 串行精确仿真：~43 万元素 × 2 遍 × 9 用例单轮约 11 分钟；
- 直调工程以 `CMAKE_ASC_RUN_MODE=sim` + `CMAKE_ASC_ARCHITECTURES=dav-3510` 直接链接
  `tools/simulator/dav_3510/lib` 的 `runtime_camodel/npu_drv_camodel`（无需 LD_LIBRARY_PATH 注入）；
- `aclrtGetDeviceInfo(ACL_DEV_ATTR_VECTOR_CORE_NUM)` 在仿真下可用（返回仿真核数）；
  分组切分与核数解耦（各组独立累加），核数波动不影响确定性与结果。

---

## 5. 探针简化说明（与真实算子工程的差异，整合时不带入）

| 探针简化 | 真实工程（迭代二整合目标） |
|----------|--------------------------|
| host 侧 UB 预算取保守静态 192KB（ACL 设备属性不暴露 UB 容量） | op_host/arch35 经 `PlatformAscendC::GetCoreMemSize(CoreMemType::UB)` 运行时获取（DESIGN §3.4，禁硬编码） |
| 直调单模板（无 TilingKey 分发；tiling struct 直调 host 现算） | 统一 kernel 入口 + `ASCENDC_TPL_ARGS_DECL`/`ASCENDC_TPL_SEL_PARAM` 编译期分发（§3.2/§3.5，禁 TILING_KEY_IS） |
| 核数经 ACL 属性查询 + 保守回退 8 | `GetCoreNumAiv()` 动态获取 + `SetBlockDim(usedCoreNum)` |
| kernel 读取 `__gm__ MultiSegTilingData*`（直调指针） | `REGISTER_NONE_TILING` + `GET_TILING_DATA_WITH_STRUCT`（分区 B struct） |
| fp16 单 dtype | binary.json 双 binary 变体（float16/float32），FP32 路径无 Cast 直算 |

---

## 6. 复现步骤

```bash
cd ops-nn/norm/l2_normalize/probe/probe_multi_seg
source $ASCEND_HOME_PATH/bin/setenv.bash   # CANN 9.1.0（x86_64-linux）
bash run.sh                                 # 编译(-j16) -> 生成数据 -> cannsim 仿真 x2 -> 精度+确定性验证
# 或分步：cd build && cmake .. && make -j16 && python3 ../scripts/gen_data.py
#          timeout 1800 ./probe_multi_seg   # run1；再跑一次作 run2
#          python3 ../scripts/verify_result.py output_run1 output_run2
```

工程结构：`op_kernel/`（tiling.h + kernel.asc）、`op_host/`（直调 host + data_utils）、`scripts/`（gen_data / verify_result）、`CMakeLists.txt`、`run.sh`；仿真日志与输出留存于 `build/sim_run{1,2}.log`、`build/output_run{1,2}/`。

---

## 7. 结论

MULTI_SEG 模板（7030）在 float16 上的核心假设全部成立：嵌套展开（AR/ARA 局部策略 + 段间 partial 累加）
在非连续多轴归约（含 spec boundary case 4）上功能正确、精度满足 fp16 混合容差双门槛、同 tiling 输出
bitwise 可复现；非连续轴 stride 搬运（DataCopyPad blockCount/blockLen/srcStride + GM 偏移跳转）与
段间累加次序稳定均验证通过。**判定：成功，可复用到主线**（需按 §4.1/§4.2 落实累加器 32B 对齐与求解次序，
已在 issues 登记）。
