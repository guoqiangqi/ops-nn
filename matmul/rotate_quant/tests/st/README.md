# RotateQuant 空 Tensor 数据回归

`test_rotate_quant_empty.cpp` 在 Atlas A2/A3 上调用 ACLNN 两段接口，覆盖 issue #7414。
请链接本次构建的真实 ACLNN 实现，不要链接 UT 的桩库。`ROTATE_QUANT_LIB` 指向包含修复的共享库。

```bash
source /path/to/cann/set_env.sh
export ROTATE_QUANT_LIB=/path/to/built/aclnn/library.so

g++ -std=c++17 matmul/rotate_quant/tests/st/test_rotate_quant_empty.cpp \
    -I"${ASCEND_HOME_PATH}/include" \
    "${ROTATE_QUANT_LIB}" -L"${ASCEND_HOME_PATH}/lib64" \
    -Wl,-rpath,"$(dirname "${ROTATE_QUANT_LIB}")" \
    -lnnopbase -lascendcl -o test_rotate_quant_empty
./test_rotate_quant_empty <空闲设备编号>
```

共 16 组用例：FP16/BF16 输入 × INT8/INT32 输出 × 以下 4 种情况。

| x shape | scaleOut 布局 | 预期 |
| --- | --- | --- |
| (4, 0) | 连续，带尾部存储哨兵 | 4 个输出元素为 0，哨兵不变 |
| (4, 0) | stride=2、offset=1 | 4 个输出元素为 0，间隔及边界哨兵不变 |
| (0, 128) | 空输出 | 存储哨兵不变 |
| (0, 0) | 空输出 | 存储哨兵不变 |

测试先将整个 scaleOut 存储区填充为 `1e30f`，执行第二段接口并同步 stream 后逐元素精确比较。
任何接口失败、输出不为 0 或哨兵被改写均返回非零退出码。旧实现应在首个 `(4,0)` 用例失败，修复后应打印 16 条 PASS。

该测试真正检查设备输出；`tests/ut/op_host/test_aclnn_rotate_quant.cpp` 中的接口 UT 负责覆盖参数和执行计划构建。
