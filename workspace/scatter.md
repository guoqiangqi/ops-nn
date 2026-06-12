帮我写一个ascendc simt算子，算子名称为：scatter，开启审查模式，开启ttk测试，开启性能优化，开启完整交付，开启后处理，开启复盘模式，每一步自动执行不要询问我,这个算子是一个全新算子，不要参考canndev、ops-nn等仓库的实现和定义，必须遵循/cann-bench/tasks/level2/scatter/下的定义，需要ttk自定义输入，保证输入索引不重复。

算子信息位于/cann-bench/tasks/level2/scatter/ 目录下，包含以下文件：
- cases.csv / cases.yaml：算子用例信息，包含 input_shape、dtype、attrs、value_range、baseline_perf_us
- desc.md：算子描述信息，包含数学公式、输入输出信息、精度标准等
- golden.py：算子对标竞品的标杆实现（torch）
- proto.yaml：算子原型信息，包含算子分类、支持的数据类型、难度分类等