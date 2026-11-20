# CrossEntropyLossV2：LSE 输出与 logits 显式反向

## 范围与来源

新增 `CrossEntropyLossV2`、`CrossEntropyLossGradV2` 两个独立注册算子及 ACLNN 入口，原接口保持不变。
基线为 fork master `d47be108f08250677fe9a9e7e736fd61a4d3a513`。
计算依据为本仓库原 CE 的 `cross_entropy_loss_full_load.h`、`cross_entropy_loss_ar_big_c.h`
和原反向的 `cross_entropy_loss_grad_base.h`；不依赖任何训练框架。
仅支持 Ascend950。向 A2/A3 扩展不在本次交付范围内。

## 复用与数值约定

- 全载分支复用原 max、exp、ReduceSum、log-sub、负号和最终 loss 转换。
- 大 C 分支复用原 max、尾块折叠、二分归约 cache、log-sub。
- Host 的全载选择、UB 预算、C 分块、二分树参数按原 none/无 weight/无 smoothing 策略移植，
  不沿用早期 V2 固定 16384 列的分块策略。
- 大 C 的目标 log-probability 仍按 `(target_logit-max)-log(sum)` 计算；不能改写成
  `target_logit-(max+log(sum))` 后声称逐位相同。
- loss 与 logits 类型相同。BF16/FP16 输入只在末尾舍入一次并直接写出，不再转回 FP32；FP32 输入直接写出。
- 原头文件仅将三处 `private` 改为 `protected`，供 V2 继承复用；旧实例代码不改。
- 显式反向 grad_loss 与 LSE 仍为 FP32，不随前向 loss 类型改变。
- 梯度按 `exp(logits-lse)-one_hot` 计算，FP32 乘上游后最终转回输入类型。
  旧反向先保存低精度 log_prob，两者不承诺梯度逐位一致。
- 对特殊非有限 logits 和不同 CANN 编译器，不承诺跨版本逐位一致。
  同环境逐位对照结果以固定输入测试记录为准，不能用容差测试替代。

## 内存

前向返回 `[N]` loss（与 logits 同类型）及 `[N]` FP32 LSE，OpDef/IR/ACLNN 均没有 log_prob 输出槽位。
没有完整 `[N,C]` log_prob GM 分配。全载分支局部 UB scratch 保持有界，不能把它称为完整 GM 输出。
反向读调用者提供的 logits/LSE，并逐块写 dlogits；允许精确原地覆盖完整 logits。
节省的辅助输出大小为 `N*C*sizeof(input_dtype)`；完整训练峰值还取决于调用者是否重算 logits。

## 测试入口

```bash
# 原仓 CMake/UT 入口
GTEST_FILTER='*V2*' bash build.sh -u --ophost --soc=ascend950 \
  --ops=cross_entropy_loss,cross_entropy_loss_v2,cross_entropy_loss_grad_v2 -j4
bash build.sh -u --opkernel --soc=ascend950 \
  --ops=cross_entropy_loss_v2,cross_entropy_loss_grad_v2 -j4

# 独立 CPU golden
python3 -m pytest -q loss/cross_entropy_loss_v2/tests/test_reference.py

# 安装/选择新 vendor 与 Python 扩展后运行；不导入任何训练项目
python3 -m pytest -q \
  loss/cross_entropy_loss_v2/tests/st/test_cross_entropy_loss_v2.py \
  loss/cross_entropy_loss_grad_v2/tests/st/test_cross_entropy_loss_grad_v2.py
```

ST 使用 `CE_TEST_DEVICE` 选择单卡，默认 0；`CE_TORCH_PACKAGE` 可选择隔离 Python 包名。
测试文件名遵循 pytest 自动发现规则；CI 接入时使用上面显式路径，不扫描依赖其他 vendor 的整个 tests 目录。

| 类别 | 覆盖 |
|---|---|
| CPU oracle | 均匀分布、有限差分、空输入、忽略行、旧 loss 舍入 |
| InferShape/InferType | 正常/动态维度、未知 rank、行数/类型错误、loss 随 logits、LSE 固定 FP32 |
| Tiling | 全载、大 C、尾块、空输入、原 tiling 参数对照、错误 loss 类型拒绝 |
| Kernel 仿真 | 同输入/tiling 的新旧前向逐位对照，给定 LSE 原地反向 |
| NPU 数值 | 三种 logits 类型、两种标签类型、全载/大词表、固定 seed |
| NPU 接口 | 空输入、C=1、负/大标签、忽略 NaN 上游、out、原地、非默认 stream |
| 内存 | JIT 结束后 peak allocated 检查，不分配完整 log_prob |
| 旧算子回归 | 原 CE 的 loss/log_prob/grad 兼容检查，新增包不应改变旧接口行为 |

Meta 与 IR 定义不等于所有图编译后端都已验收。TorchAir/设备图验证需单独记录。
测试结果、使用的软件版本和源码摘要随 PR 材料单独保存，不把未执行项写成通过。

## 历史合入与交付检查

参考本仓 `CONTRIBUTING.md`、`.gitcode/PULL_REQUEST_TEMPLATE.zh-CN.md`，以及：

- `372b57144630f57b33801ca709498fdf14cd3ca5`：HardswishBackwardV2 的确定性 ST、执行器、边界覆盖。
- `8eb9f7a96`：原 CE 的推导/输出与同步时机修复，说明只测试公式不够。
- DynamicQuant/V2：独立注册，底层模板复用；新名字不需要修改旧 ABI。

交付包含 OpDef、IR、Tiling、kernel、二进制配置、CMake、UT、ST、CPU golden、
中英文 README/API、直接 ACLNN 示例、显式 Python 包装和基准脚本。
PR 前仍需按贡献流程完成需求 Issue/SIG、CLA、上游 CI 与维护者评审；本地脚本不能代替这些流程。

## 直接 ACLNN 示例的构建

在生成包已解压到 `$vendor`、CANN 环境与 `ASCEND_CUSTOM_OPP_PATH` 已设置后：

```bash
g++ -std=c++17 loss/cross_entropy_loss_v2/examples/test_aclnn_cross_entropy_loss_v2.cpp \
  -I"$vendor/op_api/include" -I"$ASCEND_HOME_PATH/include" \
  -L"$vendor/op_api/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -lcust_opapi -lnnopbase -lascendcl -o /tmp/aclnn_ce_v2_example
/tmp/aclnn_ce_v2_example
```

`nnopbase` 显式提供 `aclCreateTensor` / `aclDestroyTensor`，不能只链接 `ascendcl`。
