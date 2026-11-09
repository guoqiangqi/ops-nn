# MaxPool2dWithMaskBackward 标准测试

使用交付材料中的任务附件、冻结输入和对应版本的 AscendOpTest。测试前按算子 README 完成标准构建、安装和环境加载。AscendOpTest 的安装依赖按其 README 执行；测试使用 NumPy 和 ml_dtypes。以下命令在包含附件与 `data/` 的测试目录执行。

## 精度

附件包括 `max_pool2d_with_mask_backward_prototype.json`、`max_pool2d_with_mask_backward_cases.json` 和 `max_pool2d_with_mask_backward_golden.py`。A2 使用原始140条；310P使用 `official103-cases.json` 中的103条FP32/FP16，37条BF16不适用。新增泛化用例独立放在 `general67-cases.json`，不增加正式性能门槛。

```bash
export ASCENDOPTEST_DIR=/absolute/path/to/AscendOpTest
export MAXPOOL_BACKWARD_VENDOR="$MAXPOOL_BACKWARD_INSTALL/vendors/task52_nn"
export ASCEND_CUSTOM_OPP_PATH="$MAXPOOL_BACKWARD_VENDOR"
export LD_LIBRARY_PATH="$MAXPOOL_BACKWARD_VENDOR/op_api/lib:${LD_LIBRARY_PATH:-}"
export DDK_PATH="$ASCEND_HOME_PATH" NPU_HOST_LIB="$ASCEND_HOME_PATH/lib64"
export CPLUS_INCLUDE_PATH="$MAXPOOL_BACKWARD_VENDOR/op_api/include:$ASCEND_HOME_PATH/include/aclnnop${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
python3 "$ASCENDOPTEST_DIR/run_test.py" \
  -i max_pool2d_with_mask_backward_prototype.json -c official103-cases.json \
  -a aclnn-official103 --op-path "$MAXPOOL_BACKWARD_VENDOR/op_api" --op-type custom \
  -r official103-result.csv
```

复现已有数据时先校验冻结输入清单，不重新生成 `data/`。需要新建输入时执行：

```bash
python3 max_pool2d_with_mask_backward_golden.py --prepare-data --cases official103-cases.json
```

该命令只构造合法 self/indices，gradOutput 按用例的生成规则处理；新生成数据的结果与历史冻结输入分开记录。indices 必须符合配套前向的 INT32 前缀协议，不能用随机 INT8 或 SDK 的其他 mask 表示替代。

除 AscendOpTest 的 `compare_result` 外，对结果 CSV 中每个 `gradInput` 的 `data_path` 与 `golden_path` 逐字节比较，确认实际执行条数与所选用例数相等。测试结果应保留源码提交、输入哈希、标准入口日志、逐例精度和实际加载库。

K=1容量边界、合法大padding、空窗口拒绝、非连续输入输出、属性长度和确定性切换使用交付材料中的独立接口检查，附件Golden的K>=2范围不因此修改。真实前后向组合使用配套Ascend C前向产生的同一device indices，不用CPU打包索引替代。

## 性能

使用 CANN 官方 `msopprof` 对标准入口生成的执行程序进行采集，采用固定预热和采样次数，并保留 `OpBasicInfo`、`PipeUtilization` 及原始日志。执行命令中的 case_name 和 timestamp 必须取自刚完成的标准测试结果。例如：

```bash
msopprof --application="/absolute/path/to/execute_max_pool2d_with_mask_backward_op --case_name CASE --timestamp TIMESTAMP" \
  --output=profile-case --aic-metrics=PipeUtilization --warm-up=1 --launch-count=100
```

汇总一次ACLNN调用包含的全部kernel耗时，核对实际kernel与采集后输出，不混入旧安装结果。310P按任务书对应的A2 SDK耗时五倍参考逐例列示，A2按SDK/候选不低于0.95列示；正式结论取同一固定版本的完整适用集合。泛化性能单独说明，不与官方用例结果混合。
