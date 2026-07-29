# 空边界三态 NPU 实测证据（A5 / Ascend950PR / DAV_3510）

> 目的：核实「纯空 tensor list」在 A5(ascend950) 通道的**真实行为**（干净错误码 vs SIGSEGV 崩溃），
> 并对照混合 list / 空 List(Size==0) 形成三态真值表。据实记录，不为"好看"改写。

## 环境
- NPU：Ascend950PR（`npu-smi info` NPU ID 0，Health OK）
- CANN：`/home/developer/Ascend/cann-9.0.0-beta.2`
- 算子包（A5 通道）：`fused_sgd_opp_install/vendors/custom_nn`（含 `op_impl/.../ascend950/fused_sgd.json` 内核二进制），
  经 `Ascend/opp/vendors/customize` 符号链接激活；`libcust_opapi.so` 提供 `aclnnFusedSgd` 两段式接口。
- 探针源码：`tmp_probe/probe_empty_list.cpp`（每形态单独进程执行，可捕获 SIGSEGV→139）

## 探针调用
`aclnnFusedSgdGetWorkspaceSize(pList, gList, mList, nullptr, wd=0, mom=0.9, lr=1e-3, damp=0, nesterov=false, maximize=false, isFirstStep=true, ...)`
→ 若成功再调 `aclnnFusedSgd(...)`。params/grads/x 三 List 同形态，dtype=float32。

## 三态真值表（实测）

| 形态 | pList/gList.Size | GetWorkspaceSize ret | 二段 ret | 进程退出码 | 结论 |
|------|------------------|----------------------|----------|-----------|------|
| **空 List（Size()==0）** | 0 | `0` (ACL_SUCCESS), ws=0 | `0` | 0 | **no-op 成功返回**（returns_empty 语义） |
| **纯空 tensor list `{{0}}`**（一个 shape=[0] 的 tensor） | 1 | **`561103` (ACLNN_ERR_INNER_NULLPTR)** | 未到达 | **0（进程正常退出，非崩溃）** | **干净错误码返回，非 SIGSEGV、非 161002** |
| **混合 list `{{0},{4}}`** | 2 | `0` (ACL_SUCCESS), ws=16777728 | `0` | 0 | **跳过空槽 + 有效槽正常计算**（matches_oracle） |

纯空 tensor list `561103` 结果连续复跑 5 次稳定复现（run1~run5 均 code=561103，exit=0）。

## 关键诚实结论（更正上一轮判断）

1. **纯空 tensor list 在 A5 通道是「干净返回码 561103」，不是 SIGSEGV 崩溃。**
   上一轮探针观察到的 SIGSEGV(139) 未能在本次 A5(ascend950) 已安装算子包通道复现；
   本次在真实 A5 通道稳定得到 `561103`（ACLNN_ERR_INNER_NULLPTR），进程正常退出（exit 0）。
2. 该错误码为 **561103 = ACLNN_ERR_INNER_NULLPTR**（`op_errno.h`），并非 `161002 (ACLNN_ERR_PARAM_INVALID)`。
   成因与先前分析一致：A2/A3 共享 L2 host `MakeContiguousTensorList` 对空 tensor `continue` →
   产出空 contiguous list 下发 `l0op::FusedSgd`，其取 `[0]` 时内部空指针 → L2 host 捕获并返回 561103，
   **未发生段错误**。REQUIREMENTS §5 明确 params/grads「不支持空 Tensor」，此为越界不支持输入的实际返回行为。
3. A5 要求与 A2/A3 完全一致；该行为源自 A2/A3 共享 host 逻辑，A5 复用，故三平台一致。

## 对 TEST/spec 的取值决策
- 纯空 tensor list 的期望字段应写 **`raises_error 561103`（ACLNN_ERR_INNER_NULLPTR）**，
  按实测据实锁定为可执行断言（干净返回码，可 in-process 断言，无需 error-injection 崩溃处理）。
- **不写 161002**（实测非该码）；**不写 SIGSEGV/undefined**（实测非崩溃、可干净断言）。
