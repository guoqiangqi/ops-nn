# 概述

通过ascendoptest调用的方式调用SoftplusBackward算子。

# 目录结构介绍

软件架构说明 该项目主要包含以下几个模块，各模块分工明确，协同完成 Ascend C 算子的精度与性能测试工作：

- **`aclnn-gen` 模块**：用于生成 ACLNN 相关的内容。
  - `aclnn_gen`：核心功能实现目录。
  - `pyproject.toml`：Python 项目配置文件，定义项目元数据和依赖项。
  - `requirements.txt`：列出项目所需的 Python 依赖库。
  - `setup.cfg`：Python 项目的配置文件，用于配置打包相关信息。
- **`compare` 模块**：负责预期数据和实际数据对比，判断测试结果是否符合预期。
  - `compare`：包含数据比较的核心代码。
  - `data_compare.py`：模块入口，可以单独调用该模块进行数据对比。
  - `output_parse`：用于解析测试输出结果的目录。
- **`data_gen` 模块**：生成测试所需的数据。
  - `data_gen`：数据生成的核心代码目录。
  - `data_gen.py`：模块入口，可以单独调用该模块进行数据生成。
  - `input_parse`：用于解析测试输入的目录。
- **`golden` 模块**：生成预期数据。
  - `case_parse`：用于解析测试用例的目录。
  - `golden_gen`：基准数据生成的核心代码目录。
  - `golden_gen.py`：模块入口，可以单独调用该模块进行预期数据生成。
- **`run_test.py`**：项目的主测试脚本，用于协调各模块完成测试任务。
- **`SoftplusBackward.py`**：预期函数。
- **`SoftplusBackwardTestCase.json`**： 测试用例信息。
# 环境安装

编译运行此样例前，请参考[《 AscendOpTest》](https://gitee.com/sutonghua/ascendoptest#https://gitee.com/link?target=https%3A%2F%2Fwww.hiascend.com%2Fdocument%2Fdetail%2Fzh%2FCANNCommunityEdition%2F82RC1%2Fdevaids%2Foptool%2Fatlasopdev_16_0083.html)完成开发运行环境的部署。

# 运行样例算子

  **请确保已根据算子包编译部署步骤完成本算子的编译部署动作。**

  - 进入样例代码所在路径
  - 修改SoftplusBackwardTestCase.json中expect_func的绝对路径

```bash
cd ${git_clone_path}/ops-nn/experimental/activation/softplus_backward/examples/ascendoptest
```

  - 精度测试

    ```bash
    python run_test.py -i ../SoftplusBackward.json -c SoftplusBackwardTestCase.json
    ```

  - msprof --application性能测试

    ```bash
    python run_test.py -i ../SoftplusBackward.json -c SoftplusBackwardTestCase.json --msprof -d msprof_dir
    ```

# 更新说明

| 时间       | 更新事项     |
| ---------- | ------------ |
| 2025/11/13 | 新增本readme |