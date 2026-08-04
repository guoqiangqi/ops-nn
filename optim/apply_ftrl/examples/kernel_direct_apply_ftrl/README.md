# ApplyFtrl kernel 直调调用示例

本目录是 ApplyFtrl 算子的**最小可编译可运行调用示例**，采用 **kernel 直调**（graph/kernel direct-invoke）路径，与生产实际调用路径一致。

## 为什么是 kernel 直调，而不是 aclnn / geir 示例（诚实说明）

- ApplyFtrl 为 **RegBase 重写 + 原地开发**，走 **路线B**：**不暴露 aclnn / op_api / torch_npu 接口**，与原始 A5 完全一致（原始 A5 从来没有 `aclnnApplyFtrl` 两段式接口，git 历史已确认）。
- 因此标准工作流模板中的 `examples/test_aclnn_apply_ftrl.cpp`（依赖 `aclnnApplyFtrlGetWorkspaceSize` / `aclnnApplyFtrl` 两段式接口）在路线B 下**结构性无法生成**——补 aclnn 会直接违背路线B 与 A5 一致性，故**不提供** `test_aclnn_*.cpp`。
- `docs/aclnnApplyFtrl.md` 仅作为**公式/参数/dtype/约束的数学契约参考**，其中描述的 aclnn 接口在路线B 下并未实际暴露。
- 本示例改为提供**与生产同路径的 kernel 直调示例**：host 下发 + 直接 `#include` 生产 RegBase kernel 头 + 一组输入 + 三路原地回写结果打印/校验。该范式复用已在 Ascend950PR 真机验证过的 `tests/harness` 与 `probe/probe_full_chain` 直调 harness。

> `examples/test_geir_apply_ftrl.cpp` 为原始 A5 模板遗留的图模式示例，依赖 `op_graph/apply_ftrl_proto.h` 构图路径；它不是本次 RegBase 重写的生产调用路径，生产调用路径以本目录 kernel 直调为准。

## 目录结构

```
kernel_direct_apply_ftrl/
├── CMakeLists.txt                       # --npu-arch=dav-3510 双 TU 构建
├── run.sh                               # 编译 + 3 dtype 下发 + 校验
├── run.log                              # 真机运行日志（Ascend950PR device 0，3/3 PASS）
├── op_host/
│   ├── apply_ftrl_example.asc           # Host 下发（ACL 内存/流 + <<<>>> launch + 回读）
│   └── data_utils.h                     # ReadFile / WriteFile
├── op_kernel/
│   └── apply_ftrl_example_kernel.asc    # 直 include 生产 RegBase kernel 头，导出 3 dtype 入口
└── scripts/
    ├── gen_data.py                      # 生成一组输入 + CPU golden（三路回写）
    └── verify_result.py                 # 打印结果 + 与 golden 比对（per-dtype 容差）
```

## 调用链

1. `scripts/gen_data.py <dtype>` 生成 `input/`（var/accum/linear/grad + lr/l1/l2/lr_power + meta.txt）与 `output/golden_*.bin`。
2. `apply_ftrl_example <dtype>`（host 驱动）读取输入，构建单核 `EleBaseTilingData`，通过 `<<<blockNum, nullptr, stream>>>` 下发 `apply_ftrl_example_{fp32,fp16,bf16}` 入口到 device 0。
3. kernel wrapper（device pass）直接 `#include "apply_ftrl_regbase.h"`，调用生产 `ApplyFtrlRegbase::Kernel<U>::Init/Process`，在片上完成完整 FTRL-proximal 计算链，**三路原地回写** var/accum/linear。
4. host 把 `var_out`（来自 var_out buffer）与 `accum` / `linear`（原地回写，从各自 device buffer 回读）DMA 回主机，写 `output/*.bin`。
5. `scripts/verify_result.py <dtype>` 打印三路结果并与 CPU golden 按 per-dtype 容差比对。

## 运行

```bash
source ${ASCEND_HOME_PATH}/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=0
bash run.sh                 # 完整：编译 + fp32/fp16/bf16 三 dtype
bash run.sh --dtype fp32    # 仅 fp32
bash run.sh --skip-build    # 复用已编译产物
```

- 平台：Ascend950PR / DAV_3510 / arch35，真实 NPU device 0。
- 容差（max_relative，spec numerical_tolerance）：bf16 `7.8e-3` / fp16 `9.8e-4` / fp32 `1.3e-4`。
- 退出码 0 = 全部通过。`run.log` 为真机执行证据（3/3 dtype PASS）。

## 与生产/验收的关系

- 被测代码即生产 kernel `op_kernel/arch35/apply_ftrl_regbase.h`（`__VEC_SCOPE__` MicroAPI），示例直 include 它，无 mock / 仿真。
- 完整精度验收见 `docs/precision-report.md`（真机 537/537 通过）；性能见 `docs/performance-report.md`（RegBase vs DAG 加速比 1.19×–18.83×）。本示例是同一直调路径的**最小演示子集**。
