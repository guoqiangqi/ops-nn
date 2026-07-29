# ISSUE-003：CANN 库 `__cxa_finalize` 阶段全局 std::map 二次析构（进程退出 abort / exit-134）

- **发现阶段**：阶段二 汇合验证（A5 / DAV_3510 Real ST）
- **严重性**：低（不影响功能正确性，仅进程退出期崩溃）
- **状态**：已定位、已规避（不可根治，属闭源 CANN 库缺陷）
- **归属**：CANN 运行时库（`libopapi.so` / `libopapi_math.so`），非本算子代码

## 现象

Real 模式 C++ ST 在**全部用例打印完毕、判定完成之后**，进程退出阶段偶发/稳定崩溃：

```
corrupted size vs. prev_size
```

即使全部 15 个用例 PASS、`aclnnFusedSgd` 返回 0，进程退出码仍可能为 134（SIGABRT）。该崩溃发生在 `main` 的 `return` 之后、C 运行时静态析构阶段，与用例计算结果无关。

## 定位过程

1. 单用例复现：即使只跑一个用例、结果 PASS，退出期仍 abort，排除"某用例数据"因素。
2. AddressSanitizer（`LD_PRELOAD=$(g++ -print-file-name=libasan.so)`，因 CANN 库先加载须用 LD_PRELOAD 抢先）回溯：崩溃栈落在 CANN 库 `__cxa_finalize` → 全局 `std::_Rb_tree<ge::DataType, long>`（dtype→size 映射表）析构。该全局对象在 `libopapi.so` 与 `libopapi_math.so` 中被**析构两次**（double-free），破坏 glibc 堆元数据触发 abort。
3. 该 double-free 位于闭源 CANN 库内部，算子侧、ST harness 侧均无法修复。

## 规避方案（已落地于 ST harness）

在 `main` 结束、`aclFinalize` 之后，Real 分支用 `_exit(rc)` 直接退出，**跳过 `__cxa_finalize`**（不触发 CANN 库全局析构），使退出码如实反映用例判定：

```cpp
int rc = (failed == 0 && goldenOk) ? 0 : 1;
#ifndef USE_MOCK_ACLNN
    std::fflush(stdout);
    std::fflush(stderr);
    _exit(rc);   // 绕过 CANN 库 __cxa_finalize 阶段的 double-free
#endif
    return rc;
```

- stdout 打印的通过/失败计数是权威判定依据；`_exit` 前已 flush，输出完整。
- 该规避仅作用于 ST harness 进程退出，不改变任何算子业务逻辑。

## 影响与后续

- **对功能/精度无影响**：崩溃发生在计算与判定完成之后。
- **根因在 CANN 库**，需由 CANN 版本升级修复；本仓无法根治。
- 若后续 CANN 版本修复该 double-free，可移除 `_exit` 规避、恢复正常 `return`。
