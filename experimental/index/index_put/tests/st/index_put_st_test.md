# IndexPut 系统测试(ST)说明

- 算子: `aclnnIndexPutImpl`(custom_nn vendor,本工程 IndexPut AIV 单算子)
- 平台: Ascend910B(910B3), NPU 6
- 关联 UT: `tests/ut/op_kernel/test_index_put.cpp`(6 用例)、`tests/ut/op_host/test_index_put_tiling.cpp`(5 用例)
- 关联性能: `tests/index_put_general_precision_perf_report.md`(66 例精度+性能+加速比)

## 1. ST 组成

ST 覆盖 aclnn 接口层(两段式 GetWorkspaceSize/Execute + 端到端 kernel 执行),共两层:

### 1.1 examples 级 aclnn 接口冒烟
- 文件: `examples/test_aclnn_index_put.cpp`
- 内容: 直接调用 `aclnnIndexPutImplGetWorkspaceSize` + `aclnnIndexPutImpl`,
  构造 self[8] + indices{0,3,7} + values{10,20,30},断言输出 self[0]=10/self[3]=20/self[7]=30。
- 编译: `g++ ... -lcust_opapi -lopapi_math -lascendcl -lnnopbase -Wl,--allow-shlib-undefined`
- 运行: `./test_aclnn_index_put` → `IndexPut example passed.`(优化后 kernel 已复测通过)

### 1.2 66 例泛化精度对比(aclnn 端到端)
- 脚本: `tests/index_put_general_precision_test.py`(读取 `tests/index_put_perf_general_cases.jsonl`)
- 数据流: `torch.index_put` 在 NPU 侧自动路由到 custom_nn 的 `aclnnIndexPutImpl_IndexPut_IndexPut` kernel,
  与 CPU 参考 `torch.index_put` 对比。
- 阈值: MERE < thr 且 MARE < 10*thr(int8 逐位一致;fp16 2^-10 / bf16 2^-7 / fp32 2^-13)
- 覆盖: 66 例 × (int8/fp16/bf16/fp32 × int32/int64 索引 × single/multi × assign/accumulate × 1D/2D/3D)
- 结果: **66/66 PASS**(优化后 kernel,2026-08-18 复测)
- 报告: `tests/index_put_general_precision_report.json`(逐例 MERE/MARE)

## 2. 运行方式

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate ascend
export ASCEND_RT_VISIBLE_DEVICES=6
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib:${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}

# examples 冒烟(需先编译)
g++ examples/test_aclnn_index_put.cpp -I ${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/include \
  -I ${ASCEND_HOME_PATH}/include -I ${ASCEND_HOME_PATH}/include/aclnnop \
  -L ${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib -L ${ASCEND_HOME_PATH}/lib64 \
  -lcust_opapi -lopapi_math -lascendcl -lnnopbase -Wl,--allow-shlib-undefined \
  -o /tmp/test_aclnn_index_put -Wl,-rpath=${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib
/tmp/test_aclnn_index_put

# 66 例精度 ST
python3 tests/index_put_general_precision_test.py tests/index_put_perf_general_cases.jsonl
```

## 3. ST 结果(2026-08-18, 优化后 kernel)

| ST 项 | 用例数 | 结果 |
| ----- | ------ | ---- |
| examples aclnn 接口冒烟 | 1 | PASS |
| 66 例泛化精度对比 | 66 | 66/66 PASS |
| 合计 | 67 | 67/67 PASS |
