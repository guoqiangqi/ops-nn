# NLLLoss 迭代执行计划（ascend910b）

## 迭代一：骨架 + 常规场景
- 目标：x=[N,C] 常规；reduction 三态（none/sum/mean）+ weight present + ignore_index。
- 交付：op_host(def/infershape/tiling) + op_kernel(nll_loss.cpp/.h/tiling_data/tiling_key) + op_api(移植) + op_graph proto + CMake。
- 穿刺点：单核 vs 多核（schMode 0/1）；FLOAT 主线，先跑通 FLOAT+INT64+reduction=mean。
- 判定：build.sh --ops=nll_loss --soc=ascend910b --experimental 编译通过 + 部署 + NPU 上与 torch golden 比对通过。

## 迭代二：dtype/reduction 全覆盖
- 目标：FLOAT/FLOAT16/BF16 × INT32/INT64/UINT8 × reduction 三态；weight 缺省路径。
- 判定：全 dtype/reduction 组合 NPU 精度通过。

## 迭代三：边界补齐
- 目标：x=[C] 单样本、ignore 全命中（total_weight=0，mean→0）、weight 缺省。
- （空 tensor 由 aclnn 层短路，不入 kernel。）

## 门禁
- GT2：部署后 `nm -D $ASCEND_CUSTOM_OPP_PATH/op_api/lib/libcust_opapi.so | grep aclnnNLLLoss*GetWorkspaceSize` 非空。
- GT6：`check_no_suppressions.py experimental/loss/nll_loss` 退出 0。
- 精度：PyTorch(NPU) vs torch.nn.functional.nll_loss，≥ 代表性 dtype/reduction 组合全过。

## 穿刺结果判定
- 编译通过且 NPU 精度比对通过 = ✅；仅编译通过 = ⚠；编译失败/精度不符 = ❌（记 issue 后重试 ≤2）。
