"""TTK e2e 以 torch.nn.GRU / torch.nn.GRU.backward 为 api_name 的启动期签名注册。

TTK 主进程在 _parse_testcases 阶段按 api_info 校验张量计数；torch.nn.GRU
默认走 docstring 解析 __init__ 签名（input_size 被误判 tensor_like，
max_input=1），3 张量用例被 INPUT_COUNT_EXCEEDED 拦截。本文件经
PYTHONPATH 在 Python 启动期（site 阶段）向 _MANUAL_OVERRIDES 注册
函数式签名，使校验与参数装配按函数式布局进行：
  - torch.nn.GRU:         (input, hx, params[TensorList], has_biases,
                           num_layers, dropout, train, bidirectional,
                           batch_first) -> (output, hy)
  - torch.nn.GRU.backward: (grad_y, grad_h, input, hx, params[TensorList],
                           has_biases, num_layers, dropout, train,
                           bidirectional, batch_first)
                           -> (dx, dhx, *dparams)

site 阶段 sys.path 尚无 CWD 条目（python -c/-m 的 '' 在 site 之后才
加入），ttk 包不可见——此处先插入 CWD（TTK 需在仓库根目录运行，与
其官方约定一致）再导入注册。

运行期函数式分发由 golden 插件在同目录的 import 期补丁承载：
  - gru.py：torch.nn.GRU（int 首参构造段原样透传真实类，张量首参走
    构造 + 装配权重 + forward）
  - gru_grad.py：torch.nn.GRU.backward（构造 + 装配 + 前向记图 +
    autograd 反传，NPU 侧经 GruNpuBackward autograd 节点执行）

用法（需在 ttk 仓库根目录执行；本文件所在目录经 PYTHONPATH 生效）：
    PYTHONPATH=<本目录> python3 -m ttk e2e -i <csv> --plugin <插件目录> \
        --compare close
CSV api_name 列填 torch.nn.GRU / torch.nn.GRU.backward。非 TTK 环境
（CWD 无 ttk 包）静默跳过，无副作用。
"""

import os
import sys

try:
    from ttk.utilities.simple_param_extractor import ParamInfo, register_api_params
except Exception:
    _cwd = os.getcwd()
    if os.path.isdir(os.path.join(_cwd, "ttk")) and _cwd not in sys.path:
        sys.path.insert(0, _cwd)
    try:
        from ttk.utilities.simple_param_extractor import ParamInfo, register_api_params
    except Exception:
        register_api_params = None

if register_api_params is not None:
    try:
        register_api_params("torch.nn.GRU", [
            ParamInfo(name="input", type="Tensor"),
            ParamInfo(name="hx", type="Tensor"),
            ParamInfo(name="params", type="Tensor[]"),
            ParamInfo(name="has_biases", type="bool", default=True, is_optional=True),
            ParamInfo(name="num_layers", type="int", default=1, is_optional=True),
            ParamInfo(name="dropout", type="float", default=0.0, is_optional=True),
            ParamInfo(name="train", type="bool", default=True, is_optional=True),
            ParamInfo(name="bidirectional", type="bool", default=False, is_optional=True),
            ParamInfo(name="batch_first", type="bool", default=False, is_optional=True),
        ], source="gru-nn-register")
        # 反向：autograd 函数式布局（grad_y/grad_h 与 output/hy 同构，
        # params 为前向权重平铺；无 r/z/n/h_n/h 门控槽——autograd 由前向
        # 重算门控，给定门控输入不是 torch 接口语义）。运行期分发由
        # gru_grad.py 的 import 期补丁承载（torch.nn.GRU 无原生 backward
        # 属性），NPU 侧经 GruNpuBackward autograd 节点执行。
        register_api_params("torch.nn.GRU.backward", [
            ParamInfo(name="grad_y", type="Tensor"),
            ParamInfo(name="grad_h", type="Tensor"),
            ParamInfo(name="input", type="Tensor"),
            ParamInfo(name="hx", type="Tensor"),
            ParamInfo(name="params", type="Tensor[]"),
            ParamInfo(name="has_biases", type="bool", default=True, is_optional=True),
            ParamInfo(name="num_layers", type="int", default=1, is_optional=True),
            ParamInfo(name="dropout", type="float", default=0.0, is_optional=True),
            ParamInfo(name="train", type="bool", default=True, is_optional=True),
            ParamInfo(name="bidirectional", type="bool", default=False, is_optional=True),
            ParamInfo(name="batch_first", type="bool", default=False, is_optional=True),
        ], source="gru-nn-register")
    except Exception:
        pass
