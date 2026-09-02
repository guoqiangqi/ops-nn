# l2_normalize ELEWISE 模板穿刺结果（迭代 1 / 穿刺 1）

**状态**: ✅ 成功（编译通过 + cannsim 仿真运行 + FP64 golden 比对全部通过 + UB 预算成立）

**运行环境**: **cannsim 仿真**（camodel 直接执行方式，`Ascend950PR_9599` 模型，CANN 9.2.0）
——实机 Ascend950PR_9579 当前 NPU Alarm（8C4BA00C，不可恢复），真实 NPU 运行不可用；
仿真结果**不冒充 NPU 实测**，上板验证待设备恢复后补充。

## 1. 任务信息

| 项目 | 内容 |
| --- | --- |
| Task Name | probe_elewise |
| TilingKey | ELEWISE（参考编码 1000，分区 A / MODE_ELEWISE） |
| Dtype | float16（FP16→FP32 寄存器内 Cast，不物化 FP32 中间 buffer） |
| Memory Strategy | double_buffer（inQueueX/outQueueY 各 DB=2，`InitBuffer(que, 2, size)`） |
| 穿刺场景 | `axis=[]` 空 axis 逐元素路径（spec boundary case 1）；示例 `x.shape=[4096]`、`axis=[]`（展平 1D 多 tile 流水） |
| 目标架构 | dav-3510 / arch35 / ascend950（`--npu-arch=dav-3510`） |
| 工程形态 | Kernel 直调（`<<<>>>` launch，Host main 计算 tiling），对齐 ascendc-direct-invoke-template + 同族 grad arch35 VF 写法 |

## 2. 验证摘要

| 验证项 | 结果 | 详情 |
| --- | --- | --- |
| 编译 | ✅ 通过 | CANN 9.2.0（`/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0` 全流程统一），dav-3510 目标，`make -j16`，产物 `build/l2n_elewise`；仅 3 条 GM_ADDR 宿主侧属性解析 warning（模板固有，无影响） |
| 仿真运行 | ✅ 通过 | camodel 直接执行（LD_LIBRARY_PATH 前置注入），3 case 全部 `TASK_DONE`，exit=0，无 VEC_ERROR/AIC error/illegal 访问 |
| 精度比对 | ✅ 通过 | 3 case 全部 `matched_ratio=1.00000000`、`max_abs_error=0.00000000`（与 FP64 golden 收缩 fp16 后 bitwise 一致）；门槛：matched_ratio≥0.99、max_abs_error≤0.1、混合容差 rtol=atol=0.001953125 |
| UB 预算 | ✅ 成立 | 公式 tile case：`4×ubFormer×es + 8KB = 221184 = ubSize`（精确贴合运行时 216KB UB 包络，InitBuffer 成功） |
| 确定性 | ✅ 通过 | 同输入同 tiling 复跑输出 md5 一致（bitwise identical，spec `determinism.bitwise_reproducible`） |

### 测试 case 明细

| Case | totalNum | ubFormer | 多核/多 tile 形态 | matched_ratio | max_abs_error | 结果 |
| --- | --- | --- | --- | --- | --- | --- |
| 1（主 case，穿刺场景） | 4096 | 640（穿刺覆盖，强制多 tile） | 2 核 ×（3 完整 tile + 1 尾 tile 128）；blockFormer=2048（512 对齐） | 1.00000000 | 0.00000000 | ✅ PASS |
| 2（尾块/尾 tile 非对齐） | 5000 | 640（穿刺覆盖） | 3 核；尾 block=904 → 1 完整 tile + 尾 tile 264（末 repeat 仅 8 有效 lane，部分掩码） | 1.00000000 | 0.00000000 | ✅ PASS |
| 3（公式 tile，全预算） | 2097152 | 26624（UB 公式推导） | 64 核 ×（1 完整 tile + 1 尾 tile 6144）；blockFormer=32768 | 1.00000000 | 0.00000000 | ✅ PASS |

输入数据注入锁定 Golden 域内的有限值边界段：跨 `sqrt(eps)=0.01` 边界 / 全零 / ±60000（fp16 近上溢，验证先升 FP32 再平方）/ fp16 最小 subnormal（x² 下溢 → `max(·,eps)` 生效）/ 小值线性区 / 大值段（y=±1）。
仿真平台（camodel 运行时查询，无硬编码）：`vectorCoreNum=64`，`ubSize=221184 B (216.0 KB)`。

## 3. Design Contract 符合性

| 约束 | 实现 | 结果 |
| --- | --- | --- |
| **公式顺序红线**：先 `Maxs(sq, eps)` 后 `Sqrt`（eps 位于 sqrt 内部；与同族 grad 的 `Sqrt→Maxs` 相反） | `Compute()` VF 链：`Mul → Maxs(sqReg, eps_) → Sqrt → Div`（`l2n_elewise_kernel.asc` Compute 内，顺序与 grad 明确相反） | ✅ |
| `axis=[]` 时 `s = x²`，不归约；禁止隐式替换为全轴归约/默认轴 1 | ELEWISE 路径逐元素 `sq = x·x` 直接进 Maxs，无归约调用 | ✅ |
| FP16 全链 FP32 中间计算，VF 寄存器内 Cast，**不物化 FP32 中间 buffer** | `L2nLoadAndCast`（DIST_UNPACK_B16 + widening Cast，ZEROING）+ `L2nStoreY`（CAST_RINT 收缩 + DIST_PACK_B32 打包）；UB 仅 `inQueueX/outQueueY` 按 fp16 原生大小申请 | ✅ |
| 双缓冲 | `TQue<QuePosition::VECIN/VECOUT, 2>` + `InitBuffer(que, 2, ubFormer×es)` | ✅ |
| 多核切分 512 元素对齐（ELEM_ALIGN_FACTOR）、tile 256B 对齐 | `blockFormer = CeilAlign(CeilDiv(totalNum, coreNum), 512)`；ubFormer 按 128 元素（256B）粒度对齐 | ✅ |
| 核数/UB 运行时获取，禁止硬编码 | Host `aclrtGetDeviceInfo(VECTOR_CORE_NUM / UBUF_PER_VECTOR_CORE)`；kernel `GetBlockIdx()` 与 `usedCoreNum` 比较裁剪 | ✅ |
| TilingData 字段与 DESIGN §3.3 分区 A 一致 | `eps/totalNum/usedCoreNum/blockFormer/blockNum/blockTail/ubFormer/ubLoopOfFormerBlock/ubTailOfFormerBlock/ubLoopOfTailBlock/ubTailOfTailBlock` | ✅ |
| eps 无值域校验，原样下发 | Host 原样读取 env/默认 1e-4 下发，无校验 | ✅ |

## 4. 验证结论（穿刺目的逐项）

1. **空 axis 逐元素路径 VF 链正确性**：`Mul(x,x) → Maxs(eps) → Sqrt → Div` 全链在 3 种 tiling 形态（多 tile/尾块非对齐/公式全预算 tile）下与 FP64 canndev 公式 golden 比对 bitwise 一致，公式顺序红线（先 Maxs 后 Sqrt）成立。
2. **FP16 Cast 组件**：b16→b32 widening（ZEROING）+ b32→b16 收缩（CAST_RINT）+ DIST_PACK_B32 打包写回组合，在边界值段（±60000 / subnormal / 跨 eps 边界 / 全零）下无损通过——`LoadAndCast/StoreY` 可直接复用为 `l2_normalize_regbase_common.h` 公共组件。
3. **多 tile 流水**：DB=2 双缓冲下每核 2~4 tile 交错执行（case1: 3+1，case3: 1+1），尾 tile `UpdateMask`（POST_UPDATE 自动递减）部分掩码路径（case2 末 repeat 8 lane）正确。
4. **UB 预算成立**：ELEWISE 公式 `ubFormer = (ubSize−8KB)×8/(4×16)`，256B 对齐，在 216KB 仿真 UB 下取 26624，`4×ubFormer×es + 8KB` 精确等于 ubSize，InitBuffer 成功。

## 5. 关键发现与偏离记录

1. **运行时 UB 查询的价值被实证**：camodel 报告 UB=216KB（非 DAV_3510 典型 248KB）。若按 248KB 硬编码推导 ubFormer=30720，则 `4×30720×2+8192 = 253952 > 221184`，InitBuffer 将越界失败。本次按运行时查询取 26624 恰好贴合包络——DESIGN「禁止硬编码 UB 容量/核数」的强制约束在仿真环境下即已兑现正确性收益。
2. **CANN 9.2.0 相对 9.1.0 时期写法的 API 差异**（同族 grad / 9.1.0 先例代码直接照抄会编译失败，整合时需注意）：
   - `RoundMode` 位于 `AscendC` 命名空间（非 `AscendC::Reg`），CastTrait 初始化用非限定名；
   - `__gm__` 指针不得传入局部地址空间形参——kernel 入口先做 GM→栈局部逐字段拷贝（等价生产 `GET_TILING_DATA_WITH_STRUCT` 的 memcpy 语义）再传局部指针；
   - `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 在 9.2.0 单文件直调编译模式下不可用（展开依赖缺失符号），直调 `<<<>>>` launch 不需要该宏（add_custom 模板先例）；
   - ccec 向量循环（`__VEC_SCOPE__` 内）归纳变量必须 `uint16_t`。
3. **穿刺覆盖 tile（ubFormer=640）**：[4096] 等 4KB 级 shape 按公式 tile（26624）单 tile 即可覆盖，无法验证多 tile 流水；穿刺以 `L2N_UB_FORMER>0` 覆盖公式强制 640（128 元素对齐）制造多 tile + 尾 tile。**该覆盖仅属穿刺简化，主线 tiling 恒走 UB 公式**（case3 已单独验证公式路径 + 全预算）。
4. **仿真 LD_LIBRARY_PATH 与 python numpy 冲突**：camodel/CANN lib64/driver 目录自带 libstdc++ 等与 buildtools python 的 numpy C 扩展冲突（症状 `No module named 'numpy'`）；run.sh 已改为命令内联注入（不 export），验证脚本用系统库路径运行。
5. **实机未验证**：本穿刺全部结论基于 cannsim 指令级仿真（bit-accurate）；`Ascend950PR_9579` 实机 Alarm（8C4BA00C）恢复后建议上板复跑 case1-3 作为回归。

## 6. 复用结论（供迭代二整合）

- **判定**：成功（编译通过、核心用例通过、设计假设成立）→ **复用到主线**。
- 可直接复用件：`L2nLoadAndCast` / `L2nStoreY`（→ `l2_normalize_regbase_common.h`）、`KernelL2nElewise` 计算链（→ `l2_normalize_regbase_elewise.h`）、ELEWISE tiling 公式（→ `op_host/arch35/l2_normalize_tiling.cpp` 分区 A 分支）、本 RESULT 第 5.2 条 API 差异清单（整合其余模板时同样适用）。
- 整合注意：主线 kernel 入口按 DESIGN §3.5 用 `REGISTER_NONE_TILING + GET_TILING_DATA_WITH_STRUCT`（本穿刺的逐字段局部拷贝即其 memcpy 语义的直调等价物）；dtype 经 `DTYPE_X` 按 binary 变体实例化（本穿刺固定 half）。

## 7. 工件清单

```
probe/probe_elewise/
├── op_kernel/
│   ├── l2n_elewise_tiling.h        # TilingData struct + 常量（DESIGN §3.3 分区 A 字段）
│   └── l2n_elewise_kernel.asc      # ElewiseNorm kernel（VF 链 + 双缓冲 + 核裁剪）
├── op_host/
│   ├── l2n_elewise.asc             # Host main（运行时取平台资源 + ELEWISE tiling + <<<>>> launch）
│   └── data_utils.h
├── scripts/
│   ├── gen_data.py                 # fp16 输入 + 边界值段注入
│   ├── golden.py                   # FP64 canndev 公式（axis=[]：s=x²，先 max 后 sqrt）
│   └── verify_result.py            # 混合容差 + matched_ratio + max_abs_error 三重门槛
├── CMakeLists.txt                  # dav-3510（ascend950）直调工程
├── run.sh                          # 编译(-j16) → gen → cannsim(camodel) → verify（CANN 9.2.0 锁定）
├── build/l2n_elewise               # 编译产物
└── RESULT.md                       # 本文件
```

复现命令：`bash run.sh`（完整流程：编译 + 3 case）；`bash run.sh --case1-only`（仅主 case [4096]）。
