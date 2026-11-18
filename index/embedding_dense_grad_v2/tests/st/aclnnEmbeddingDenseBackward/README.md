# aclnnEmbeddingDenseBackward 精度测试

现有 ATK 用例用于正常输入的精度比较。test_int64_indices.cpp 为 A2/A3 安全转换回归，
通过 ACLNN 接口运行 89 个用例并逐元素比较结果，覆盖：

- INT64 极值、负值及截断后会别名到合法行的超大索引；
- 1、5、31、32、33、63、64、65、1024、1025、40961 个索引的尾块和多轮处理；
- 确定性与非确定性、scaleGradByFreq 开关、padding 行；
- 超过 2²⁴ 的合法索引精确保留。

超出合法范围的索引用于验证防护行为，不扩展接口文档规定的输入范围。
运行前加载 CANN 和当前 custom 包的环境，并确保优先加载当前 custom 包的 libcust_opapi.so。

```bash
g++ -std=c++17 -O2 test_int64_indices.cpp \
    -I"${ASCEND_HOME_PATH}/include" -L"${ASCEND_HOME_PATH}/lib64" \
    -lascendcl -lnnopbase -lopapi -o "${TMPDIR}/test_int64_indices"
"${TMPDIR}/test_int64_indices"
```

所有用例的 mismatches 均为 0 且进程返回 0 表示通过。
