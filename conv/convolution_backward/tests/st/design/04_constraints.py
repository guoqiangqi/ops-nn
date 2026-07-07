"""
3D 卷积反向 outputPadding 约束模块

限制条件来源：ops-nn 代码仓 outputPadding 新开发代码
关键改动（相比模板默认）：
- transposed 支持 [false, true]
- outputPadding 在 transposed=true 时取值 [0, stride[i])
- shape 推导根据 transposed 分两条路径
- weight.shape 根据 transposed 交换 Cout/Cin 位置

依赖中间因子（由 02_test_factors.yaml 提供）：
- _N, _Cin_per_group, _Cout_per_group, _groups
- _Din, _Hin, _Win, _kD, _kH, _kW
- _sD, _sH, _sW, _pD, _pH, _pW, _dD, _dH, _dW
- _opD, _opH, _opW
"""

import random

from solver import solves, Candidates, SKIP, NOT_APPLICABLE


# ---------------------------- outputMask 约束 ---------------------------------

_VALID_OUTPUT_MASKS = [
    [True, False, False],
    [False, True, False],
    [True, True, False],
    [True, False, True],
    [False, True, True],
    [True, True, True],
]

@solves('outputMask.value', sources=[])
def solve_outputMask_value():
    return random.choice(_VALID_OUTPUT_MASKS)


# ---------------------------- dtype 一致性 -----------------------------------

@solves('input.dtype', sources=['gradOutput.dtype'])
def solve_input_dtype(gradOutput_dtype):
    assert gradOutput_dtype in ('float32', 'float16', 'bfloat16'), \
        f"gradOutput.dtype invalid: {gradOutput_dtype}"
    return gradOutput_dtype


@solves('weight.dtype', sources=['gradOutput.dtype'])
def solve_weight_dtype(gradOutput_dtype):
    return gradOutput_dtype


@solves('gradInput.dtype', sources=['input.dtype'])
def solve_gradInput_dtype(input_dtype):
    return input_dtype


@solves('gradWeight.dtype', sources=['weight.dtype'])
def solve_gradWeight_dtype(weight_dtype):
    return weight_dtype


@solves('gradBias.dtype', sources=['gradOutput.dtype'])
def solve_gradBias_dtype(gradOutput_dtype):
    return gradOutput_dtype


# ---------------------------- shape 推导 -------------------------------------

@solves('weight.shape',
        sources=['_Cout_per_group.value', '_groups.value', '_Cin_per_group.value',
                 '_kD.value', '_kH.value', '_kW.value', 'transposed.value'])
def solve_weight_shape(Cout_pg, groups, Cin_pg, kD, kH, kW, transposed):
    Cout = int(Cout_pg) * int(groups)
    Cin = int(Cin_pg) * int(groups)
    if transposed:
        result = [Cin, int(Cout_pg), int(kD), int(kH), int(kW)]
    else:
        result = [Cout, int(Cin_pg), int(kD), int(kH), int(kW)]
    assert len(result) == 5, f"weight.shape must be 5D, got {result}"
    assert all(v >= 1 for v in result), f"weight.shape has non-positive dim: {result}"
    return result


def _conv_out(in_size, pad, dilation, kernel, stride):
    return (in_size + 2 * pad - dilation * (kernel - 1) - 1) // stride + 1


def _transpose_conv_out(grad_out_size, stride, output_padding, pad, dilation, kernel):
    return (grad_out_size - 1) * stride - 2 * pad + output_padding + dilation * (kernel - 1) + 1


@solves('gradOutput.shape',
        sources=['_N.value', '_Cin_per_group.value', '_Cout_per_group.value', '_groups.value',
                 '_Din.value', '_Hin.value', '_Win.value',
                 '_kD.value', '_kH.value', '_kW.value',
                 '_sD.value', '_sH.value', '_sW.value',
                 '_pD.value', '_pH.value', '_pW.value',
                 '_dD.value', '_dH.value', '_dW.value',
                 'transposed.value'])
def solve_gradOutput_shape(N, Cin_pg, Cout_pg, groups,
                           Din, Hin, Win,
                           kD, kH, kW,
                           sD, sH, sW,
                           pD, pH, pW,
                           dD, dH, dW,
                           transposed):
    if transposed:
        Cin = int(Cin_pg) * int(groups)
        result = [int(N), Cin, int(Din), int(Hin), int(Win)]
    else:
        assert (Din + 2 * pD) >= ((kD - 1) * dD + 1), \
            f"D dim violates formula: Din={Din},pD={pD},kD={kD},dD={dD}"
        assert (Hin + 2 * pH) >= ((kH - 1) * dH + 1), \
            f"H dim violates formula: Hin={Hin},pH={pH},kH={kH},dH={dH}"
        assert (Win + 2 * pW) >= ((kW - 1) * dW + 1), \
            f"W dim violates formula: Win={Win},pW={pW},kW={kW},dW={dW}"
        Cout = int(Cout_pg) * int(groups)
        Dout = _conv_out(Din, pD, dD, kD, sD)
        Hout = _conv_out(Hin, pH, dH, kH, sH)
        Wout = _conv_out(Win, pW, dW, kW, sW)
        assert Dout >= 1 and Hout >= 1 and Wout >= 1, \
            f"output spatial dim non-positive: {Dout},{Hout},{Wout}"
        result = [int(N), Cout, int(Dout), int(Hout), int(Wout)]
    return result


@solves('input.shape',
        sources=['_N.value', '_Cin_per_group.value', '_Cout_per_group.value', '_groups.value',
                 '_Din.value', '_Hin.value', '_Win.value',
                 '_kD.value', '_kH.value', '_kW.value',
                 '_sD.value', '_sH.value', '_sW.value',
                 '_pD.value', '_pH.value', '_pW.value',
                 '_dD.value', '_dH.value', '_dW.value',
                 '_opD.value', '_opH.value', '_opW.value',
                 'transposed.value'])
def solve_input_shape(N, Cin_pg, Cout_pg, groups,
                      Din, Hin, Win,
                      kD, kH, kW,
                      sD, sH, sW,
                      pD, pH, pW,
                      dD, dH, dW,
                      opD, opH, opW,
                      transposed):
    if transposed:
        Cout = int(Cout_pg) * int(groups)
        Din_fwd = _transpose_conv_out(Din, sD, opD, pD, dD, kD)
        Hin_fwd = _transpose_conv_out(Hin, sH, opH, pH, dH, kH)
        Win_fwd = _transpose_conv_out(Win, sW, opW, pW, dW, kW)
        assert Din_fwd >= 1 and Hin_fwd >= 1 and Win_fwd >= 1, \
            f"transposed conv output non-positive: {Din_fwd},{Hin_fwd},{Win_fwd}"
        result = [int(N), Cout, int(Din_fwd), int(Hin_fwd), int(Win_fwd)]
    else:
        Cin = int(Cin_pg) * int(groups)
        result = [int(N), Cin, int(Din), int(Hin), int(Win)]
    assert len(result) == 5, f"input.shape must be 5D, got {result}"
    assert all(v >= 1 for v in result), f"input.shape has non-positive dim: {result}"
    return result


@solves('gradInput.shape', sources=['input.shape'])
def solve_gradInput_shape(input_shape):
    result = list(input_shape)
    assert len(result) == 5
    return result


@solves('gradWeight.shape', sources=['weight.shape'])
def solve_gradWeight_shape(weight_shape):
    result = list(weight_shape)
    assert len(result) == 5
    return result


@solves('gradBias.shape',
        sources=['_Cout_per_group.value', '_groups.value'])
def solve_gradBias_shape(Cout_pg, groups):
    Cout = int(Cout_pg) * int(groups)
    assert Cout >= 1
    return [Cout]


# ---------------------------- Array .value 推导 ------------------------------

@solves('biasSizes.value',
        sources=['_Cout_per_group.value', '_groups.value'])
def solve_biasSizes_value(Cout_pg, groups):
    result = [int(Cout_pg) * int(groups)]
    assert len(result) == 1 and result[0] >= 1, f"biasSizes invalid: {result}"
    return result


@solves('stride.value', sources=['_sD.value', '_sH.value', '_sW.value'])
def solve_stride_value(sD, sH, sW):
    result = [int(sD), int(sH), int(sW)]
    assert len(result) == 3 and all(v >= 1 for v in result), \
        f"stride invalid: {result}"
    return result


@solves('padding.value', sources=['_pD.value', '_pH.value', '_pW.value'])
def solve_padding_value(pD, pH, pW):
    result = [int(pD), int(pH), int(pW)]
    assert len(result) == 3 and all(v >= 0 for v in result), \
        f"padding invalid: {result}"
    return result


@solves('dilation.value', sources=['_dD.value', '_dH.value', '_dW.value'])
def solve_dilation_value(dD, dH, dW):
    result = [int(dD), int(dH), int(dW)]
    assert len(result) == 3 and all(v >= 1 for v in result), \
        f"dilation invalid: {result}"
    return result


@solves('outputPadding.value',
        sources=['transposed.value', '_sD.value', '_sH.value', '_sW.value',
                 '_opD.value', '_opH.value', '_opW.value'])
def solve_outputPadding_value(transposed_value, sD, sH, sW, opD, opH, opW):
    if not transposed_value:
        return [0, 0, 0]
    op_d = min(int(opD), int(sD) - 1)
    op_h = min(int(opH), int(sH) - 1)
    op_w = min(int(opW), int(sW) - 1)
    assert 0 <= op_d < int(sD), f"outputPadding[0]={op_d} not in [0,{sD})"
    assert 0 <= op_h < int(sH), f"outputPadding[1]={op_h} not in [0,{sH})"
    assert 0 <= op_w < int(sW), f"outputPadding[2]={op_w} not in [0,{sW})"
    return [op_d, op_h, op_w]


@solves('groups.value', sources=['_groups.value'])
def solve_groups_value(groups_v):
    g = int(groups_v)
    assert 1 <= g <= 65535, f"groups out of range: {g}"
    return g
