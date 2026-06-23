# upsample_linear1d 代码审查修复响应（第1轮）

## 修复概要
- 审查报告: R1 审查（SetLocalMemorySize 调用问题）
- 修复代码目录: /home/zhongheng/code/gen_simt_code/ops_math_skeleton/custom/upsample_linear1d/
- 修复时间: 2026-06-08 03:04:00

## 问题逐项响应

| # | 审查问题 | 是否接受 | 修复措施 | 根因追溯 | 修改前 | 修改后 |
|---|---------|---------|---------|---------|--------|--------|
| 1 | tiling.cpp 调用 SetLocalMemorySize(ubSize-128KB)，将 UB 划分为 128KB local memory + 128KB DCache，但 MDE 文档第 4.4 节要求不调用 SetLocalMemorySize，UB 全部留给 DCache | 接受 | 删除 SetLocalMemorySize 调用及相关校验代码，删除不再使用的 DCACHE_SIZE 和 STATIC_UB_ESTIMATE 常量 | op_dev_skill 参考示例中未使用 SetLocalMemorySize，MDE 4.4 节明确要求 UB 全部留给 DCache | `constexpr uint32_t DCACHE_SIZE = 128 * 1024; constexpr uint32_t STATIC_UB_ESTIMATE = 0;` + `OP_CHECK_IF((ubSize <= DCACHE_SIZE + STATIC_UB_ESTIMATE), ...)` + `auto res = context->SetLocalMemorySize(static_cast<uint32_t>(ubSize - DCACHE_SIZE - STATIC_UB_ESTIMATE));` + `OP_CHECK_IF((res != ge::GRAPH_SUCCESS), ...)` | 仅保留 `context->SetBlockDim(tiling->needCoreNum);`，注释标注"不调用 SetLocalMemorySize，UB 全部留给 DCache" |

## 修复验证

### Linter 检查
- 命令: `python3 /home/zhongheng/code/gen_simt_code/tools/dev/ascendc_linter.py /home/zhongheng/code/gen_simt_code/ops_math_skeleton/custom/upsample_linear1d`
- 结果: 全部通过
- FAIL 项: 0
- PASS: 22, WARN: 0, SKIP: 2

### 编译验证
- 命令: `bash build.sh --pkg --soc=ascend950 --build-type=Debug`
- 结果: ophost/opapi/opgraph 阶段编译成功（`libophost_math.so` 和 `libopapi_math.so` 生成）
- binary 阶段因仓库中 diou 算子缺少 binary.json 而失败（与本次修复无关，属于仓库预存问题）

### 修改文件列表
- `op_host/arch35/upsample_linear1d_tiling.cpp` - 删除 DCACHE_SIZE/STATIC_UB_ESTIMATE 常量定义，删除 SetLocalMemorySize 调用及相关校验代码