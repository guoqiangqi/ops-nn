# bn_training_reduce 构建排查记录（2026-04-21）

## 目标
- 解决 `build/tbe/config/aic-ascend910b-ops-info.ini` 为空。
- 解决 `build_binary_opc_gen_task failed` 与 `cp: cannot stat .../tbe/dynamic/*.py`。

## 尝试记录

### 尝试 1（历史）
- 现象：`aic-ascend910b-ops-info.ini` 为空，`_ascend910b_tmp.csv` 仅有表头。
- 结论：算子注册未正确进入 opbuild 产物链路。

### 尝试 2（历史）
- 操作：在 `bn_training_reduce_tiling.cpp` 里调整 `AICore` 配置。
- 结果：问题仍在，`opc info` 为空。
- 结论：仅改 tiling 配置不足以让 opbuild 识别算子定义。

### 尝试 3（本次）
- 关键回溯发现：
  1. `op_host/CMakeLists.txt` 里 `OPTYPE` 被写成了 `bn_training_reduce_experimental`，导致 `*_def*.cpp` 的匹配名错误。
  2. `op_host/bn_training_reduce_def.cpp` 为空。
  3. 真实 `OP_ADD(BnTrainingReduce)` 与 `AddConfig("ascend910b")` 写在 `*_tiling.cpp`，而 opbuild 的 OPDEF 收集规则只会按 `OPTYPE` 匹配 `*_def*.cpp`。
- 已执行修复：
  1. `op_host/CMakeLists.txt`：`OPTYPE` 改回 `bn_training_reduce`。
  2. `op_host/bn_training_reduce_def.cpp`：补齐完整 `OpDef`、`OP_ADD`、`AddConfig("ascend910b")`。
  3. `op_host/bn_training_reduce_tiling.cpp`：仅保留 tiling 逻辑，移除 `OpDef` 定义，避免职责混杂。

## 下一步验证
1. 重新执行：`bash build.sh --experimental --ops=bn_training_reduce --soc=ascend910b -j16`
2. 关注：
   - `build/tbe/config/aic-ascend910b-ops-info.ini` 非空
   - `build/tbe/temp/_ascend910b_tmp.csv` 出现 `BnTrainingReduce,dynamic/*.py,*func*`
   - `build/tbe/dynamic/` 生成对应 `.py`
   - `build_binary_opc_gen_task` 不再报错

## 新增记录（同日续）

### 尝试 4（按“删除 opapi，使用自动生成 aclnn”重试）
- 命令：`bash build.sh --ops=bn_training_reduce --experimental --pkg`
- 结果：构建进入 `asc_opc` 阶段后失败，报错统一为：`not support bf16 type cast`。
- 结论：问题不在 opapi/aclnn 生成链路，而在 AscendC kernel 中 BF16 到 float 的转换方式。

### 尝试 5（kernel BF16 转换修复）
- 修改文件：`op_kernel/bn_training_reduce.cpp`
- 修改点：
  1. 新增 `ToFloat<T>()` 模板。
  2. 对 `bfloat16_t` 提供特化，用位级转换到 `float`，避免后端不支持的直接 `static_cast<float>(bfloat16_t)`。
  3. 将所有 `x_proc.GetValue(...)` / `x_gm_.GetValue(...)` 的 `static_cast<float>(...)` 改为 `ToFloat(...)`。
- 复测命令：`bash build.sh --ops=bn_training_reduce --experimental --pkg`
- 结果：`[SUCCESS] Build package success!`。

### 产物确认
- 自动生成 ACLNN 头文件已进入包：
  - `packages/vendors/custom_nn/op_api/include/aclnn_bn_training_reduce.h`
  - `packages/vendors/custom_nn/op_api/include/aclnnop/aclnn_bn_training_reduce.h`
- BF16/FP16/FP32 各格式 kernel 二进制均已产出并打包（`nchw/nhwc/ncdhw/nc1hwc0/ndc1hwc0`）。
