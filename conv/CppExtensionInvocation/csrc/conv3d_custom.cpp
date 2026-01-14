/**
 * @file conv3d_custom.cpp
 *
 * Copyright (C) 2024-2025. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"

using torch::autograd::Function;
using torch::autograd::AutogradContext;
using variable_list = std::vector<at::Tensor>;

constexpr static uint8_t NCDHW_DIM = 5;
constexpr static uint8_t DC1HWN1N0C0_DIM = 7;
constexpr static uint8_t CONV_ATTRS_DIM = 3;
constexpr static uint8_t N_DIM_IDX_NCDHW = 0;
constexpr static uint8_t C_DIM_IDX_NCDHW = 1;
constexpr static uint8_t D_DIM_IDX_NCDHW = 2;
constexpr static uint8_t H_DIM_IDX_NCDHW = 3;
constexpr static uint8_t W_DIM_IDX_NCDHW = 4;
constexpr static uint8_t D_DIM_IDX_DC1HWN1N0C0 = 0;
constexpr static uint8_t H_DIM_IDX_DC1HWN1N0C0 = 2;
constexpr static uint8_t W_DIM_IDX_DC1HWN1N0C0 = 3;
constexpr static uint8_t ATTRS_D_DIM_IDX_NCDHW = 0;
constexpr static uint8_t ATTRS_H_DIM_IDX_NCDHW = 1;
constexpr static uint8_t ATTRS_W_DIM_IDX_NCDHW = 2;

torch::Tensor CreateOutputTensor(const torch::Tensor &input, const torch::Tensor &weight,
                                 const c10::IntArrayRef &strides, const c10::IntArrayRef &pads,
                                 const c10::IntArrayRef &dilations, int64_t oriCout)
{
    int64_t N = input.size(N_DIM_IDX_NCDHW);
    int64_t D = input.size(D_DIM_IDX_NCDHW);
    int64_t H = input.size(H_DIM_IDX_NCDHW);
    int64_t W = input.size(W_DIM_IDX_NCDHW);
    vector<int64_t> kernelSize = {weight.size(D_DIM_IDX_DC1HWN1N0C0), weight.size(H_DIM_IDX_DC1HWN1N0C0),
                                  weight.size(W_DIM_IDX_DC1HWN1N0C0)};

    int64_t Do = (D + 2 * pads[ATTRS_D_DIM_IDX_NCDHW] -
                  dilations[ATTRS_D_DIM_IDX_NCDHW] * (kernelSize[ATTRS_D_DIM_IDX_NCDHW] - 1) - 1) /
                     strides[ATTRS_D_DIM_IDX_NCDHW] +
                 1;
    int64_t Ho = (H + 2 * pads[ATTRS_H_DIM_IDX_NCDHW] -
                  dilations[ATTRS_H_DIM_IDX_NCDHW] * (kernelSize[ATTRS_H_DIM_IDX_NCDHW] - 1) - 1) /
                     strides[ATTRS_H_DIM_IDX_NCDHW] +
                 1;
    int64_t Wo = (W + 2 * pads[ATTRS_W_DIM_IDX_NCDHW] -
                  dilations[ATTRS_W_DIM_IDX_NCDHW] * (kernelSize[ATTRS_W_DIM_IDX_NCDHW] - 1) - 1) /
                     strides[ATTRS_W_DIM_IDX_NCDHW] +
                 1;

    TORCH_CHECK(N > 0, "Output of N has to be positive, but got ", N);
    TORCH_CHECK(oriCout > 0, "Output of C has to be positive, but got ", oriCout);
    TORCH_CHECK(Do > 0, "Output of D has to be positive, but got ", Do);
    TORCH_CHECK(Ho > 0, "Output of H has to be positive, but got ", Ho);
    TORCH_CHECK(Wo > 0, "Output of W has to be positive, but got ", Wo);

    return torch::zeros({N, oriCout, Do, Ho, Wo}, input.options());
}

// 为NPU设备注册前向实现
at::Tensor conv3d_custom_impl_npu(const torch::Tensor &input, const torch::Tensor &weight,
                                  const c10::IntArrayRef &strides, const c10::IntArrayRef &pads,
                                  const c10::IntArrayRef &dilations, int64_t oriCout,
                                  const c10::optional<torch::Tensor> &bias, bool enableHF32)
{
    TORCH_CHECK(torch_npu::utils::is_npu(input), "Input tensor must be on NPU device");
    TORCH_CHECK(torch_npu::utils::is_npu(weight), "Weight tensor must be on NPU device");
    if (bias.has_value()) {
        TORCH_CHECK(torch_npu::utils::is_npu(bias.value()), "Bias tensor must be on NPU device");
    }
    TORCH_CHECK(input.dim() == NCDHW_DIM, "Input must be 5D (N, C, D, H, W)");

    TORCH_CHECK(weight.dim() == DC1HWN1N0C0_DIM, "Weight must be 7D (D, C1, H, W, N1, N0, C0)");
    TORCH_CHECK(strides.size() == CONV_ATTRS_DIM, "Stride must have 3 elements");
    TORCH_CHECK(pads.size() == CONV_ATTRS_DIM, "Padding must have 3 elements");
    TORCH_CHECK(dilations.size() == CONV_ATTRS_DIM, "Dilation must have 3 elements");

    at::IntArrayRef output_padding = {0, 0, 0};
    auto output = CreateOutputTensor(input, weight, strides, pads, dilations, oriCout);
    int8_t cube_math_type = enableHF32 ? 3 : 0;
    bool transpose = false;
    int groups = 1;
    EXEC_NPU_CMD(aclnnConvolution, input, weight, bias, strides, pads, dilations, transpose, output_padding, groups,
                 output, cube_math_type);
    return output;
}

// 通过继承torch::autograd::Function类实现前反向绑定
class Conv3dCustomFunction : public torch::autograd::Function<Conv3dCustomFunction> {
public:
    static at::Tensor forward(AutogradContext *ctx, torch::Tensor input, torch::Tensor weight, c10::IntArrayRef strides,
                              c10::IntArrayRef pads, c10::IntArrayRef dilations, int64_t oriCout,
                              c10::optional<torch::Tensor> bias, bool enableHF32)
    {
        at::AutoDispatchBelowADInplaceOrView guard;
        static auto op = torch::Dispatcher::singleton()
                             .findSchemaOrThrow("myops::conv3d_custom", "")
                             .typed<decltype(conv3d_custom_impl_npu)>();

        auto result = op.call(input, weight, strides, pads, dilations, oriCout, bias, enableHF32);
        return result;
    }

    static variable_list backward(AutogradContext *ctx, variable_list grad_outputs)
    {
        return {};
    }
};

// 使用的时候调用apply()方法
at::Tensor conv3d_custom_autograd(const torch::Tensor &input, const torch::Tensor &weight,
                                  const c10::IntArrayRef &strides, const c10::IntArrayRef &pads,
                                  const c10::IntArrayRef &dilations, int64_t oriCout,
                                  const c10::optional<torch::Tensor> &bias, bool enableHF32)
{
    return Conv3dCustomFunction::apply(input, weight, strides, pads, dilations, oriCout, bias, enableHF32);
}

// 为NPU设备注册前反向实现
// NPU设备在pytorch 2.1及以上版本使用的设备名称是PrivateUse1，在2.1以下版本用的是XLA，如果是2.1以下版本PrivateUse1需要改成XLA
TORCH_LIBRARY_IMPL(myops, PrivateUse1, m)
{
    m.impl("conv3d_custom", &conv3d_custom_impl_npu);
}

// 给op绑定NPU的自动求导实现
// 如果是pytorch 2.1以下的版本，AutogradPrivateUse1需要改成AutogradXLA
TORCH_LIBRARY_IMPL(myops, AutogradPrivateUse1, m)
{
    m.impl("conv3d_custom", &conv3d_custom_autograd);
}