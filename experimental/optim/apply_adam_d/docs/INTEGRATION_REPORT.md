# ApplyAdamD ascend910b 全量实现 — 实现说明 / 集成报告

> 范围：experimental/optim/apply_adam_d，ascend910b（DAV_2201）端侧原生 AscendC 实现。
> 一次性实现全部 6 个 TilingKey（3 dtype × useNesterov），含 NPU 真机 smoke。
> 真值源：docs/spec.yaml（数学契约/阈值）、docs/DESIGN.md（实现蓝图）。

## 1. 交付件清单

```
experimental/optim/apply_adam_d/
├── CMakeLists.txt                       # SUPPORT_COMPUTE_UNIT=ascend910b, ACLNNTYPE aclnn_exclude, DISABLE_IN_OPP
├── README.md
├── op_host/
│   ├── apply_adam_d_def.cpp             # OpType=ApplyAdamD, 10in/3out/2attr, AddConfig("ascend910b"), ExtendCfgInfo opFile.value=apply_adam_d
│   ├── apply_adam_d_infershape.cpp      # InferShape4ApplyAdamD + InferDataType4ApplyAdamD
│   └── apply_adam_d_tiling.cpp          # 多核切分 + UB 切分 + SelectTilingKey(D_T × USE_NESTEROV)
├── op_kernel/
│   ├── apply_adam_d.cpp                 # __global__ 入口 apply_adam_d，template<D_T,USE_NESTEROV>
│   ├── apply_adam_d.h                   # NsApplyAdamD::ApplyAdamD<T,USE_NESTEROV>（Init/LoadScalars/CopyIn/Compute/CopyOut/Process）
│   ├── apply_adam_d_tiling_data.h       # struct ApplyAdamDTilingData
│   ├── apply_adam_d_tiling_key.h        # ASCENDC_TPL：D_T{FLOAT16,BF16,FLOAT} × USE_NESTEROV{0,1}
│   └── CMakeLists.txt                   # add_kernel_sources(COMPUTE_UNITS ascend910b)
└── op_graph/
    ├── apply_adam_d_proto.h             # REG_OP(ApplyAdamD)（承接现有 IR，未改）
    └── CMakeLists.txt                   # add_graph_plugin_sources()
```

ascendc_config.json：**未修改**（结论见 §5）。

## 2. 6 TilingKey 映射（已实测确认全部出二进制）

TilingKey 由 `ASCENDC_TPL_SEL_PARAM(context, dtypeKey, useNesterov)` 生成，低→高位：D_T（取 C_DT 枚举值）+ USE_NESTEROV（8bit 宽，nesterov=1 即 `1<<8=256`）。

| 组合 | D_T (C_DT 值) | USE_NESTEROV | 实测 TilingKey | 计算路径 | 二进制 .o |
|------|---------------|--------------|----------------|----------|-----------|
| K(fp32,0) | C_DT_FLOAT(0)  | 0 | **0**   | reinterpret，无 Cast | ApplyAdamD_eca5542…o (符号 _0) |
| K(fp32,1) | C_DT_FLOAT(0)  | 1 | **256** | reinterpret + nesterov | 同上 (符号 _256) |
| K(fp16,0) | C_DT_FLOAT16(1)| 0 | **1**   | Cast-up→FP32→Cast-down(RINT) | ApplyAdamD_0d1dd4…o (符号 _1) |
| K(fp16,1) | C_DT_FLOAT16(1)| 1 | **257** | Cast-up + nesterov | 同上 (符号 _257) |
| K(bf16,0) | C_DT_BF16(27)  | 0 | **27**  | Cast-up→FP32→Cast-down(RINT) | ApplyAdamD_d67b98…o (符号 _27) |
| K(bf16,1) | C_DT_BF16(27)  | 1 | **283** | Cast-up + nesterov | 同上 (符号 _283) |

> 验证手段：`nm -C <op>.o` 显示每个 dtype 的 .o 内含 2 个 `__global__` 函数（后缀即 TilingKey），3 个 dtype 共 6 个 → 6 TilingKey 全部编译成二进制。运行期由 tiling 读 var dtype + use_nesterov attr 选键。

## 3. 构建与产物

```bash
bash build.sh --pkg --experimental --soc=ascend910b --ops=apply_adam_d -j16
```

- 结果：`[SUCCESS] Build package success!`
- 自定义算子包：`build_out/cann-ops-nn-custom_linux-aarch64.run`
- ascend910b kernel 二进制（3 dtype × 各含 2 nesterov 内核）：
  `build_out/.../packages/vendors/custom_nn/op_impl/ai_core/tbe/kernel/ascend910b/apply_adam_d/ApplyAdamD_*_high_performance.{o,json}`
- 图原型：`.../op_proto/inc/apply_adam_d_proto.h`、tiling：`liboptiling.so`、`libcust_opmaster_rt2.0.so`。

## 4. NPU 真机 smoke（运行环境：NPU = Atlas 910B3）

- 方式：Kernel 直调（`<<<>>>`，--npu-arch=dav-2201），直接实例化真实内核类 `NsApplyAdamD::ApplyAdamD<T,USE_NESTEROV>`（薄封装 entry，复用真实 .h，不复制逻辑）。
- golden：numpy 内部 FP32 计算（标量先按 dtype 量化再升 FP32，与 kernel 读 dtype GM 标量一致），bf16 用 ml_dtypes。
- 判定：spec.yaml numerical_tolerance（max_relative，allclose `|out-gold|<=atol+rtol*|gold|`）。

| 用例 | dtype | useNesterov | shape | var max_rel | m max_rel | v max_rel | 阈值(rtol) | 结果 |
|------|-------|-------------|-------|-------------|-----------|-----------|-----------|------|
| 1 | fp16 | 0 | [2,3] | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.77e-04 | ✅PASS |
| 2 | fp16 | 1 | [2,3] | 0.000e+00 | 0.000e+00 | 0.000e+00 | 9.77e-04 | ✅PASS |
| 3 | bf16 | 0 | [2,3] | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.81e-03 | ✅PASS |
| 4 | bf16 | 1 | [2,3] | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.81e-03 | ✅PASS |
| 5 | fp32 | 0 | [2,3] | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.22e-04 | ✅PASS |
| 6 | fp32 | 1 | [2,3] | 0.000e+00 | 0.000e+00 | 0.000e+00 | 1.22e-04 | ✅PASS |
| 7（鲁棒） | fp32 | 0 | [1003] | 6.21e-08 | 0.000e+00 | 0.000e+00 | 1.22e-04 | ✅PASS |
| 8（鲁棒） | bf16 | 1 | [1003] | 0.000e+00 | 0.000e+00 | 0.000e+00 | 7.81e-03 | ✅PASS |

- 用例 1-6：满足任务要求的 6 代表性组合（小 shape [2,3]），全部 **max_rel=0**（与 numpy fp32-internal golden 逐位一致），远优于 spec 阈值。
- 用例 7-8：额外 n=1003 非 32B 对齐大 shape，验证多 loop + 尾块 DataCopyPad 路径正确。
- 结论：6 TilingKey 全部在真机跑通且达 spec 阈值；bf16 Cast 全链路（DESIGN §3.6 标 ⚠ 重点风险）实测无异常。
- smoke 工程位于 `/tmp/aad_smoke`（非交付件，不入库）。

## 5. ascendc_config.json HIGH 风险处理结论（DESIGN §5.1）

**结论：无需修改 `scripts/kernel/binary_config/ascendc_config.json`，且不应修改（避免破坏主仓构建）。**

实证依据：
1. **experimental 构建路径绕过 ascendc_config.json**：`cmake/gen_ops_info.cmake:173` 在 `ENABLE_EXPERIMENTAL=ON` 分支**跳过** `gen_compile_option.sh`（该脚本是 ascendc_config.json 编译选项/auto_sync 的唯一消费者，见 `scripts/util/gen_compile_option.sh:135`）。
2. **二进制由 op_kernel/CMakeLists.txt 的 `add_kernel_sources(COMPUTE_UNITS ascend910b)` 驱动**：op_type 由 `get_op_type_from_op_name` 直接 grep `OP_ADD(...)` 得到（`cmake/func.cmake:597`），不依赖 ascendc_config.json 条目；auto_sync 缺省 true，由 add_kernel_sources 写入 cache 列表。
3. **实测**：未改 ascendc_config.json 的前提下，`--experimental --soc=ascend910b` 成功为 ApplyAdamD 出 6 个 ascend910b kernel 二进制（§2/§3）。
4. **若强行给现有 `{"name":"ApplyAdamD","compute_units":["ascend950"],...,"--cce-simd-at-voss=true"}` 增补 ascend910b**：主仓（ENABLE_EXPERIMENTAL=OFF）的 optim/apply_adam_d 仅有 arch35 kernel，全局 config 增 ascend910b 会让主仓 `--soc=ascend910b` 构建去找不存在的 910b kernel → 破坏主仓构建。且 atvoss 编译选项是 arch35 专用，标准 910b 路径不得带。

**OpType 共用冲突结论**：OpType `ApplyAdamD` 在 experimental 与主仓共用，但二者经 `ENABLE_EXPERIMENTAL` on/off **互斥构建**，不在同一次构建重复注册；experimental 自定义包 `DISABLE_IN_OPP TRUE` 不并入已部署 OPP。无构建/部署冲突，无需向主 Agent / developer 升级。

## 6. 相对 DESIGN.md 的偏差（均为实现优化，不改数学语义）

| # | DESIGN 蓝图 | 实际实现 | 原因 |
|---|------------|----------|------|
| 1 | §3.4.3：lr_t 的 sqrt(1-beta2_power) 用 1 元素向量 Sqrt + GetValue（顾虑 device 标量 sqrt 不可用） | 直接用标量 `sqrt()` | 主仓 910b 算子 `apply_adam_w_v2_fp.h:119` 已证 device 标量 `sqrt(float)` 可用；更简洁。实测 lr_t 精确（var max_rel=0）。 |
| 2 | §3.4.3：标量 GM 读后用 `ToFloat()` 转 float | fp32 直接 GetValue；fp16/bf16 经 1 次向量 `Cast`（对暂存 UB 标量缓冲）升 FP32 | 实证 device `ToFloat`（kernel_scalar_convert.h）`static_assert` **仅支持 bfloat16_t**（排除 half/float）；向量 Cast 跨 dtype 统一、架构可移植，且已是 kernel 主路径 API。 |
| 3 | §3.8：tiling_key.h 由 apply_adam_d.h（类头）包含 | 移至 apply_adam_d.cpp（entry） | tiling_key.h 的 `ASCENDC_TPL_*` 宏依赖注册/host 编译上下文（C_DT_* 来自 graph/c_types.h）；类头不应依赖 host tiling schema。registry 构建不受影响（重建已验证），同时使 Kernel 直调 smoke 可独立编译真实类头。 |
| — | §3.4.3：epsilon floor 兜底（可选） | 未加 | 与 numpy golden / arch35 / TBE 完全一致（合法输入无 0/0）；实测 max_rel=0。 |

## 7. 跨组件不变量自检

- OpType `ApplyAdamD` 逐字节一致：def `OP_ADD(ApplyAdamD)` / tiling `IMPL_OP_OPTILING(ApplyAdamD)` / infershape `IMPL_OP_INFERSHAPE(ApplyAdamD)`+`IMPL_OP(ApplyAdamD)` / proto `REG_OP(ApplyAdamD)` / 二进制 `op_type:"ApplyAdamD"`。✓
- 核函数入口 `apply_adam_d`（snake_case），`ExtendCfgInfo("opFile.value","apply_adam_d")` = kernel 文件名。✓
- TilingData `ApplyAdamDTilingData` host↔kernel 同名（`REGISTER_TILING_DEFAULT` / `GET_TILING_DATA_WITH_STRUCT`）。✓
- 10 输入 / 3 输出 / 2 属性（use_locking=0, use_nesterov=1）与现有 IR/proto 一致。✓

## 8. 性能优化（v3.2 tiling 限核 · min-work-per-core）

> 阶段 3.2 性能验收后追加的 tiling 优化。**只改 host tiling 的多核派发，不改 kernel 计算逻辑（`.o` 二进制未变）、不改 6 TilingKey 语义、不改精度**。

### 8.1 改了什么

- **文件**：`op_host/apply_adam_d_tiling.cpp` `ComputeMultiCoreSplit`。
- **改动**：新增常量 `MIN_ELEM_PER_CORE = 2048`，多核切分由「恒按 `coreNum` 切」改为「按每核最小元素下限限核」：
  ```
  wantCore   = clamp(CeilDiv(totalNum, MIN_ELEM_PER_CORE), 1, coreNum)
  blockFactor = CeilAlign(CeilDiv(totalNum, wantCore), alignElem)
  usedCoreNum = CeilDiv(totalNum, blockFactor)   // 据对齐后的 blockFactor 回算，无空尾核
  ```
- `totalNum < alignElem` 仍单核；空 tensor 仍 `usedCoreNum=1, blockFactor=0`（kernel 早退）。设计同步更新于 `docs/DESIGN.md §3.3 步骤 3 / §4.1`。
- **UT 同步**：`tests/ut/op_host/test_apply_adam_d_tiling.cpp` 中受影响的多核断言（T011 n=120→单核 blockFactor=120；T012 n=65536 bf16→32 核 blockFactor=2048）更新为新策略期望值；T010（n=262144）仍 64 核不变。UT 22/22 通过。

### 8.2 为何（动因）

优化前小 shape（n=4096）恒摊到 `GetCoreNumAiv()≈40` 核（Block Dim 37–40），每核仅 ~104 元素，**多核 launch/标量加载/同步固定开销主导**，device ratio≈2.0（builtin 小 shape 仅用 2–4 核）。限核后 4096 派发到 **Block Dim=2**，device ratio 降到 0.99–1.05（与 builtin 持平）。大/中 shape（≥ coreNum×2048≈82K 元素）`wantCore` 仍 clamp 到满 `coreNum`，性能不变。

### 8.3 风险与防回归

| 风险 | 处置 |
|------|------|
| 新切核（fewer cores / 更大 blockFactor）破坏多核逐元素正确性 | `aad_aclop probe` 对 **全 12 组 (shape×dtype×nes) 全张量逐元素** vs CPU/FP32 golden 校验 **bad=0**（fp32 maxRel~1e-7、fp16≤9.77e-4、bf16≤7.81e-3，均达 spec 阈值）。kernel 逐 block 切分逻辑（`offset=blockFactor*blockIdx`，尾核 `blockLength` clamp）本就通用，限核是其已验证逻辑的子集。 |
| 大/中 shape 性能回归 | 限核仅作用于 < coreNum×2048 的小 shape；中(262144)/大(4194304) Block Dim 仍 40，重测 ratio 与优化前同档（抖动内）。 |
| 全量回归 | UT 22/22、Mock ST 515/515、真机 ST 515/515、白盒 73/73 全部真实重跑通过；CP2/CP3 validator STATUS: PASSED；案集计数（515/73/22）不变。 |

### 8.4 效果（真机重测，详见 docs/performance-report.md）

- 小 shape device ratio：fp32 1.973→1.019、fp16 1.977→1.048、bf16 1.989→0.994（追平 builtin）。
- 全 12 组 geomean(dev) 1.092→0.958、更快(ratio<1) 组数 5→6；大 shape 6 组 geomean dev 0.852 / e2e 0.862（仍快 18–35%）。
- 0.6× 软目标仍未在任一单组严格达成（最接近 e2e 0.631 fp32-large-nes / dev 0.652 bf16-large），属结构性原因（小 shape overhead-bound、fp16 builtin 专用快路、大 shape HBM 带宽上限）。
- **fp16 评估结论**：保持 FP32 内部计算（不引入 fp16 原生 Div/Sqrt），因精度回归风险（fp16 阈值 9.77e-4）大于收益，正确性优先。
