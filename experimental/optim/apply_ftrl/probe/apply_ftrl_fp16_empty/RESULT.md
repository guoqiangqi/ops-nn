# 模板穿刺验证结果 — apply_ftrl_fp16_empty

## 状态: ✅ 通过（NPU 实测）

| 项目 | 内容 |
|------|------|
| Task Name | apply_ftrl_fp16_empty（迭代一 穿刺3） |
| 算子 / OpType | apply_ftrl / `ApplyFtrl` |
| TilingKey | (FLOAT16, PAD_TAIL=0, HAS_L1=1) |
| Dtype | FLOAT16 |
| 内存策略 | 空 Tensor / 0 元素：tiling 短路（blockFactor=ubFactor=0、SetBlockDim(1)），kernel Process() 直接返回，不写越界 |
| 实现方式 | Kernel 直调（ascendc-direct-invoke-template，`.asc` + `find_package(ASC)` + `<<<>>>` launch） |
| **运行环境** | **NPU**（Ascend 910B3，dav-2201；deviceId=0，vector core num=40；**非 Mock**） |
| 编程框架 | 手写 AscendC 经典 SIMD intrinsic（内部 fp32 计算，fp16 入口 Cast→fp32 / 末尾 Cast→fp16） |

## 穿刺目标

验证 spec.yaml `boundary_conditions` 「空 Tensor（0 元素）直通」（`machine_check: returns_empty`）：
tiling 短路 + kernel 安全直返，不发生越界读写、不崩溃，输出张量保持（空，不被破坏）。
附带验证一个极小非空 shape 作为对照，确认非空路径正常。

## 验证摘要

| 场景 | 验证点 | 结果 | 详情 |
|------|--------|------|------|
| A. 空 Tensor（0 元素，**核心**） | tiling 短路 + Process() 安全直返 + 无越界写 + 无崩溃 | ✅ PASS | totalElements=0 → blockFactor=ubFactor=0, blockDim=1；kernel `Init()` 检测 `totalElements==0` 提前返回，`Process()` 因 `blockLen_<=0` 直返；accum/linear/var_out 三块哨兵守卫缓冲（各 256B，填 0x5A）运行后 **0/256 字节被改写**，证明无任何越界写；`aclrtSynchronizeStream` 成功（无崩溃/卡死） |
| B. 极小非空对照（6 元素 fp16） | 同一 binary 经 tiling 走完整 FTRL 计算路径 | ✅ PASS | shape [2,3]=6，HAS_L1=1 sign+软阈值+gate 全链；三输出 var/accum/linear 与 CPU golden（fp64 按 spec 公式）**max_diff=0.00000**（bit 级一致，容差 rtol/atol=2e-2 远未触及） |

## 关键指标

- 编译：✅ 通过（`cmake` + `make`，无 error/warning；kernel 标记 `__vector__`）
- NPU 运行：✅ 通过（空 Tensor 安全直返；非空对照三输出落盘并比对）
- 空 Tensor 越界写检测：accum/linear/var_out 各 256B 守卫缓冲 **0 字节被破坏**
- 非空对照精度：var/accum/linear 全部 PASS，max_diff = 0.00000

## 验证点结论

| 验证点 | 结论 |
|--------|------|
| tiling 短路（blockFactor=ubFactor=0, blockDim=1） | ✅ host `ComputeTiling(total=0)` 正确产出短路 tiling |
| kernel Process() 安全直返 | ✅ `Init()` 提前 return（不分配 UB、不读写 GM）+ `Process()` `blockLen_<=0` 直返 |
| 无越界读写 | ✅ 哨兵守卫缓冲全量不变（0/256B 改写） |
| 无崩溃/卡死 | ✅ NPU 同步成功，退出码 0 |
| 输出张量保持（空，不被破坏） | ✅ var_out 守卫缓冲不变 |
| 非空路径正常（对照） | ✅ 完整 FTRL 三输出与 golden 一致 |

## 关键发现 / 可复用结论

1. **空 Tensor 短路模式可直接并入主线 kernel**：`Init()` 内 `if (totalElements==0 || blockFactor==0) { blockLen_=0; return; }` +
   `Process()` 内 `if (blockLen_<=0) return;` 两道短路（结构对齐 apply_proximal_adagrad），NPU 实测安全。
   迭代二整合时此空 Tensor 路径可直接复用（✅ 成功）。
2. **DataCopyPad rightPadding 上限 = 32 字节**（GMToUB DataCopyPad 约束「leftPadding/rightPadding 所占字节数不能超过 32 字节」）。
   设计 §3.8 要求把尾块 pad 到 256B(64 元素) 以满足 Compare/Select 的 256B count 约束，**不能单靠 DataCopyPad 一步 pad 到 64**：
   - 修正方案：DataCopyPad 仅 pad 到 **32B 块**（fp16 ≤16 元素，rightPadding≤30B 合法）；
   - [nCopy, n=64) 的剩余 lanes 在 **fp32 域用 `Duplicate` 填安全值**（accum=1.0 防 Ln(0)=-Inf，其余=0），再 `Cast` 真实数据覆盖 [0,nCopy)。
   - 此前误用 rightPadding=58 元素（116B）直接触发 **507035 向量核异常**（已定位并修复）。
   **该结论须回写给主线/穿刺1（PAD_TAIL）实现，迭代二整合 kernel 的尾块 padding 须采用「DataCopyPad pad 到 32B + fp32 Duplicate 填到 256B」两段式，而非设计文档字面的单步 64 元素 pad。**

## 复现

```bash
source $ASCEND_HOME_PATH/set_env.sh
cd experimental/optim/apply_ftrl/probe/apply_ftrl_fp16_empty
bash run.sh            # 编译 + 生成数据 + NPU 运行（空 Tensor + 非空对照）+ 验证
bash run.sh --skip-build   # 复用已编译产物
```

## 产物

```
probe/apply_ftrl_fp16_empty/
├── CMakeLists.txt                    # ASC 直调工程（--npu-arch=dav-2201）
├── run.sh                            # 一键 编译/数据/NPU运行/验证
├── op_kernel/
│   ├── apply_ftrl_tiling.h           # ApplyFtrlTilingData + 常量（host/kernel 共用）
│   └── apply_ftrl_kernel.asc         # ApplyFtrl<half,false,true> 类 + apply_ftrl_kernel 入口（空短路 + 完整 FTRL）
├── op_host/
│   ├── apply_ftrl.asc                # host main：场景 A（空 Tensor 哨兵自检）+ 场景 B（非空对照）
│   └── data_utils.h                  # 文件读写工具
└── scripts/
    ├── gen_data.py                   # 对照输入 + fp64 golden 生成
    └── verify_result.py              # 空 Tensor 状态校验 + 对照精度比对
```
