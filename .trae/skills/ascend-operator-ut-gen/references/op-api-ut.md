# op_api UT

仅当仓内存在手写 `op_host/op_api/aclnn_<op>.cpp` 时，才补 `tests/ut/op_api/test_aclnn_<op>.cpp`。

## 判断

```bash
rg --files <op_root>/op_host/op_api
```

存在手写 cpp：写 op_api UT。

仅由生成工具生成 aclnn、仓内没有手写 cpp：不要强行补 op_api UT，除非当前仓库已有同类自动生成 op_api UT 接入方式。

## 用例目标

- 正例调用 `aclnnXxxGetWorkspaceSize` 或对应 OP_API_UT helper，期望 `ACLNN_SUCCESS`。
- 覆盖主要参数校验负例时，期望明确错误码。
- tensor desc、format、dtype、shape 必须与 op_api 参数校验一致。

`aclnn_exclude`、`aclnn_inner` 等打包分类不等同于“不能写 op_api UT”；以源码和当前仓库 UT 接入为准。
