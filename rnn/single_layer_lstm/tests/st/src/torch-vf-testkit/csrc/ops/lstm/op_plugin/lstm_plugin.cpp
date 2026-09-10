/**
 * torch.ops.npu_vf_testkits.lstm -- signature-compatible with aten's lstm.input, and differentiable.
 *
 * WHY THIS EXISTS. The comparison we want is three legs of the SAME signature: this operator on the
 * NPU, torch._VF.lstm at float64 as golden, torch._VF.lstm at float32 as the competitor. Driving
 * aclnnLSTM instead would mean a different signature on our leg, no gradients at all, and -- because
 * op-plugin's ShouldFallbackToAclOp demands params.size() == 4 -- no way to reach the operator with
 * more than one layer.
 *
 * We dispatch ourselves, so none of that applies: multi-layer is just this file calling the kernel
 * once per layer, which is what aten's apply_layer_stack does with FullLayer, and the backward is
 * a real autograd node, so `loss.backward()` compares against `_VF.lstm`'s own gradients.
 */

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/autograd.h>
#include <torch/library.h>

#include <cstring>
#include <vector>

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "../op_host/lstm_grad_tiling.h"
#include "../op_host/lstm_tiling.h"
#include "../op_kernel/lstm_grad_launch.h"
#include "../op_kernel/lstm_launch.h"

namespace npu_vf_testkits {

namespace {

constexpr int64_t kParamsPerLayer = 4; // w_ih, w_hh, b_ih, b_hh
constexpr size_t kSavedPerLayer = 11;  // x, w, h0, c0, h, c, i, j, f, o, tanhc

/* The kernel takes ONE fused weight [I + H, 4H]: input rows first, then the hidden rows already
 * transposed -- that is the operand the recurrence's cube wants, so the kernel reaches it with a
 * pointer offset and never copies. PyTorch keeps them apart and untransposed, as [4H, I] and
 * [4H, H]. Gate order needs no permutation: aten's flat-weight column order is i, f, g, o and this
 * operator's "ifjo" is the same thing with g spelled j. */
at::Tensor FuseWeights(const at::Tensor &w_ih, const at::Tensor &w_hh)
{
    return at::cat({w_ih.t(), w_hh.t()}, /*dim=*/0).contiguous();
}

template <typename T> at::Tensor StructToDevice(const T &s, const at::Tensor &like)
{
    auto host = at::empty({static_cast<int64_t>(sizeof(T))},
                          at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(host.data_ptr(), &s, sizeof(T));
    return host.to(like.device());
}

struct LayerForward {
    at::Tensor y;     // [T, B, H]  == h for every step
    at::Tensor c;     // [T, B, H]
    at::Tensor i, j, f, o, tanhc;
};

/* One FullLayer: one layer, one direction, the whole time axis, one kernel launch. */
LayerForward RunOneLayer(const at::Tensor &x, const at::Tensor &w, const at::Tensor &b, const at::Tensor &h0,
                         const at::Tensor &c0)
{
    const int64_t T = x.size(0);
    const int64_t B = x.size(1);
    const int64_t I = x.size(2);
    const int64_t H = h0.size(1);

    auto plan = PlanLstmTiling(static_cast<uint32_t>(T), static_cast<uint32_t>(B), static_cast<uint32_t>(I),
                               static_cast<uint32_t>(H), /*seq_len_max=*/0);
    TORCH_CHECK(plan.ok, "npu_vf_testkits.lstm: ", plan.why);

    const auto opts = x.options();
    LayerForward r;
    r.y = at::empty({T, B, H}, opts);
    auto out_h = at::empty({T, B, H}, opts); // identical to y; the kernel writes both
    r.c = at::empty({T, B, H}, opts);
    r.i = at::empty({T, B, H}, opts);
    r.j = at::empty({T, B, H}, opts);
    r.f = at::empty({T, B, H}, opts);
    r.o = at::empty({T, B, H}, opts);
    r.tanhc = at::empty({T, B, H}, opts);

    /* Direct launch hands the kernel our buffer as the base of its own area -- there is no runtime
     * reserve in front of it, unlike the aclnn path. */
    auto workspace = at::empty({static_cast<int64_t>(plan.workspace_floats)}, opts);
    auto tiling = StructToDevice(plan.data, x);

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t block_dim = plan.data.blockDim;
    auto y = r.y, c = r.c, gi = r.i, gj = r.j, gf = r.f, go = r.o, gt = r.tanhc;

    auto call = [=]() -> int {
        launch_single_layer_lstm_fp32(
            (GM_ADDR)x.data_ptr(), (GM_ADDR)w.data_ptr(), (GM_ADDR)b.data_ptr(), (GM_ADDR)h0.data_ptr(),
            (GM_ADDR)c0.data_ptr(), /*seq_length=*/nullptr, (GM_ADDR)y.data_ptr(), (GM_ADDR)out_h.data_ptr(),
            (GM_ADDR)c.data_ptr(), (GM_ADDR)gi.data_ptr(), (GM_ADDR)gj.data_ptr(), (GM_ADDR)gf.data_ptr(),
            (GM_ADDR)go.data_ptr(), (GM_ADDR)gt.data_ptr(), (GM_ADDR)workspace.data_ptr(),
            (GM_ADDR)tiling.data_ptr(), block_dim, stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("SingleLayerLstm", call);
    return r;
}

struct LayerBackward {
    at::Tensor dw;      // [I + H, 4H]
    at::Tensor db;      // [4H]
    at::Tensor dx;      // [T, B, I]
    at::Tensor dh_prev; // [B, H]
    at::Tensor dc_prev; // [B, H]
};

LayerBackward RunOneLayerBackward(const at::Tensor &x, const at::Tensor &w, const at::Tensor &h0,
                                  const at::Tensor &c0, const at::Tensor &h, const at::Tensor &c,
                                  const at::Tensor &dy, const at::Tensor &dh, const at::Tensor &dc,
                                  const at::Tensor &gi, const at::Tensor &gj, const at::Tensor &gf,
                                  const at::Tensor &go, const at::Tensor &gt)
{
    const int64_t T = x.size(0);
    const int64_t B = x.size(1);
    const int64_t I = x.size(2);
    const int64_t H = h0.size(1);

    auto plan = PlanLstmGradTiling(T, B, I, H, /*has_bias=*/true);
    TORCH_CHECK(plan.ok, "npu_vf_testkits.lstm backward: ", plan.why);

    /* zeros, not empty. dw and db are accumulated across time steps and across the cores that own
     * different column chunks, so whatever was in the buffer would be added to the answer. dx is
     * written per chunk and dh_prev / dc_prev only on the last step; zeroing all five costs one
     * memset and removes a whole class of "it was right yesterday" bug. */
    const auto opts = x.options();
    LayerBackward r;
    r.dw = at::zeros({I + H, 4 * H}, opts);
    r.db = at::zeros({4 * H}, opts);
    r.dx = at::zeros({T, B, I}, opts);
    r.dh_prev = at::zeros({B, H}, opts);
    r.dc_prev = at::zeros({B, H}, opts);

    auto tiling = StructToDevice(plan.data, x);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t block_dim = plan.block_dim;
    auto dw = r.dw, db = r.db, dx = r.dx, dhp = r.dh_prev, dcp = r.dc_prev;

    auto call = [=]() -> int {
        launch_single_layer_lstm_grad_fp32(
            (GM_ADDR)x.data_ptr(), (GM_ADDR)w.data_ptr(), (GM_ADDR)h0.data_ptr(), (GM_ADDR)c0.data_ptr(),
            (GM_ADDR)h.data_ptr(), (GM_ADDR)c.data_ptr(), (GM_ADDR)dy.data_ptr(), (GM_ADDR)dh.data_ptr(),
            (GM_ADDR)dc.data_ptr(), (GM_ADDR)gi.data_ptr(), (GM_ADDR)gj.data_ptr(), (GM_ADDR)gf.data_ptr(),
            (GM_ADDR)go.data_ptr(), (GM_ADDR)gt.data_ptr(), (GM_ADDR)dw.data_ptr(), (GM_ADDR)db.data_ptr(),
            (GM_ADDR)dx.data_ptr(), (GM_ADDR)dhp.data_ptr(), (GM_ADDR)dcp.data_ptr(),
            (GM_ADDR)tiling.data_ptr(), block_dim, stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("SingleLayerLstmGrad", call);
    return r;
}

void CheckWindow(const at::Tensor &input, at::TensorList hx, at::TensorList params, bool has_biases,
                 int64_t num_layers, double dropout, bool bidirectional)
{
    /* Refuse, never fall back. A testkit that quietly computed the right answer down some other path
     * would report green for an operator it never ran. */
    TORCH_CHECK(!bidirectional, "npu_vf_testkits.lstm: bidirectional is outside this operator's window");
    TORCH_CHECK(has_biases, "npu_vf_testkits.lstm: has_biases=False is outside this operator's window");
    TORCH_CHECK(dropout == 0.0,
                "npu_vf_testkits.lstm: dropout must be 0 -- it draws from the global RNG, so there is no "
                "golden to compare against");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "npu_vf_testkits.lstm: fp32 only, got ", input.scalar_type());
    TORCH_CHECK(hx.size() == 2, "npu_vf_testkits.lstm: hx must be [h0, c0]");
    TORCH_CHECK(num_layers > 0, "npu_vf_testkits.lstm: num_layers must be positive");
    TORCH_CHECK(static_cast<int64_t>(params.size()) == num_layers * kParamsPerLayer,
                "npu_vf_testkits.lstm: expected ", num_layers * kParamsPerLayer, " params for ", num_layers,
                " layers, got ", params.size());
}

} // namespace

/* ------------------------------------------------------------------------------------------------
 * Plain forward. Registered on PrivateUse1, so it runs when autograd is off (inference_mode, or a
 * case that never calls backward).
 * ---------------------------------------------------------------------------------------------- */
std::tuple<at::Tensor, at::Tensor, at::Tensor> lstm_npu(const at::Tensor &input, at::TensorList hx,
                                                        at::TensorList params, bool has_biases,
                                                        int64_t num_layers, double dropout, bool train,
                                                        bool bidirectional, bool batch_first)
{
    const c10::OptionalDeviceGuard guard(input.device());
    CheckWindow(input, hx, params, has_biases, num_layers, dropout, bidirectional);

    auto layer_input = batch_first ? input.transpose(0, 1).contiguous() : input.contiguous();
    std::vector<at::Tensor> hy_layers, cy_layers;
    hy_layers.reserve(num_layers);
    cy_layers.reserve(num_layers);

    /* aten's apply_layer_stack, one layer at a time: the previous layer's outputs become the next
     * layer's inputs, so layer 0 consumes input_size and every later layer consumes hidden_size.
     * No inter-layer dropout -- refused above. */
    for (int64_t l = 0; l < num_layers; ++l) {
        auto w = FuseWeights(params[l * kParamsPerLayer], params[l * kParamsPerLayer + 1]);
        auto b = (params[l * kParamsPerLayer + 2] + params[l * kParamsPerLayer + 3]).contiguous();
        auto h0 = hx[0].select(0, l).contiguous();
        auto c0 = hx[1].select(0, l).contiguous();
        auto out = RunOneLayer(layer_input, w, b, h0, c0);
        layer_input = out.y;
        hy_layers.push_back(out.y.select(0, out.y.size(0) - 1));
        cy_layers.push_back(out.c.select(0, out.c.size(0) - 1));
    }

    auto output = batch_first ? layer_input.transpose(0, 1).contiguous() : layer_input;
    return {output, at::stack(hy_layers, 0), at::stack(cy_layers, 0)};
}

/* ------------------------------------------------------------------------------------------------
 * Autograd node. `hx_and_params` is [h0, c0, p0 .. p_{4L-1}] flattened into one list.
 *
 * The type has to be at::TensorList, not variable_list. torch's ExtractVariables
 * (custom_function.h:396-425) has an at::TensorList overload that flattens the list into one entry
 * per tensor, while a variable_list falls through to the generic overload and is counted as a
 * single NON-variable argument. Get that wrong and backward is asked for four gradients when it has
 * 3 + 4L to give.
 *
 * backward must therefore return one entry per extracted argument, in order:
 *   input, h0, c0, p0 .. p_{4L-1}, num_layers, batch_first
 * The last two are not tensors; they still need a slot, filled with an undefined Tensor.
 * ---------------------------------------------------------------------------------------------- */
class LstmFunction : public torch::autograd::Function<LstmFunction> {
public:
    static torch::autograd::variable_list forward(torch::autograd::AutogradContext *ctx, const at::Tensor &input,
                                                  at::TensorList hx_and_params, int64_t num_layers,
                                                  bool batch_first)
    {
        at::AutoDispatchBelowADInplaceOrView guard;

        const at::Tensor &h0_all = hx_and_params[0];
        const at::Tensor &c0_all = hx_and_params[1];

        auto layer_input = batch_first ? input.transpose(0, 1).contiguous() : input.contiguous();
        std::vector<at::Tensor> saved, hy_layers, cy_layers;
        saved.reserve(static_cast<size_t>(num_layers) * kSavedPerLayer);

        for (int64_t l = 0; l < num_layers; ++l) {
            auto w = FuseWeights(hx_and_params[2 + l * kParamsPerLayer], hx_and_params[3 + l * kParamsPerLayer]);
            auto b = (hx_and_params[4 + l * kParamsPerLayer] + hx_and_params[5 + l * kParamsPerLayer]).contiguous();
            auto h0 = h0_all.select(0, l).contiguous();
            auto c0 = c0_all.select(0, l).contiguous();
            auto out = RunOneLayer(layer_input, w, b, h0, c0);

            /* Everything the backward reads. h is out.y -- the kernel writes y and output_h from the
             * same buffer, so there is nothing else to keep. */
            saved.insert(saved.end(), {layer_input, w, h0, c0, out.y, out.c, out.i, out.j, out.f, out.o,
                                       out.tanhc});

            layer_input = out.y;
            hy_layers.push_back(out.y.select(0, out.y.size(0) - 1));
            cy_layers.push_back(out.c.select(0, out.c.size(0) - 1));
        }

        ctx->save_for_backward(saved);
        ctx->saved_data["num_layers"] = num_layers;
        ctx->saved_data["batch_first"] = batch_first;

        auto output = batch_first ? layer_input.transpose(0, 1).contiguous() : layer_input;
        return {output, at::stack(hy_layers, 0), at::stack(cy_layers, 0)};
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext *ctx,
                                                   torch::autograd::variable_list grad_outputs)
    {
        at::AutoDispatchBelowADInplaceOrView guard;

        const auto saved = ctx->get_saved_variables();
        const int64_t L = ctx->saved_data["num_layers"].toInt();
        const bool batch_first = ctx->saved_data["batch_first"].toBool();

        auto grad_out = grad_outputs[0];
        auto grad_hy = grad_outputs[1];
        auto grad_cy = grad_outputs[2];

        /* aten hands an undefined tensor when an output was not used. Zeros carry the same meaning
         * and the kernel has no "absent" encoding. */
        const at::Tensor &x0 = saved[0];
        auto zeros_like_y = [&](const at::Tensor &like) { return at::zeros_like(like); };
        if (!grad_out.defined()) {
            grad_out = at::zeros({saved[4].size(0), saved[4].size(1), saved[4].size(2)}, x0.options());
        } else if (batch_first) {
            grad_out = grad_out.transpose(0, 1);
        }
        grad_out = grad_out.contiguous();

        std::vector<at::Tensor> grad_params(static_cast<size_t>(L) * kParamsPerLayer);
        std::vector<at::Tensor> dh0(static_cast<size_t>(L)), dc0(static_cast<size_t>(L));
        at::Tensor dy = grad_out;

        for (int64_t l = L - 1; l >= 0; --l) {
            const size_t base = static_cast<size_t>(l) * kSavedPerLayer;
            const at::Tensor &x = saved[base + 0];
            const at::Tensor &w = saved[base + 1];
            const at::Tensor &h0 = saved[base + 2];
            const at::Tensor &c0 = saved[base + 3];
            const at::Tensor &h = saved[base + 4];
            const at::Tensor &c = saved[base + 5];
            const at::Tensor &gi = saved[base + 6];
            const at::Tensor &gj = saved[base + 7];
            const at::Tensor &gf = saved[base + 8];
            const at::Tensor &go = saved[base + 9];
            const at::Tensor &gt = saved[base + 10];

            at::Tensor dh = grad_hy.defined() ? grad_hy.select(0, l).contiguous() : zeros_like_y(h0);
            at::Tensor dc = grad_cy.defined() ? grad_cy.select(0, l).contiguous() : zeros_like_y(c0);

            auto g = RunOneLayerBackward(x, w, h0, c0, h, c, dy, dh, dc, gi, gj, gf, go, gt);

            const int64_t I = x.size(2);
            /* dw is [I + H, 4H] laid out like w. PyTorch wants the two halves back apart and
             * untransposed. b_ih and b_hh both get db: the operator was handed their sum, and
             * d(b_ih + b_hh)/d(b_ih) == d(.)/d(b_hh) == 1. */
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 0] = g.dw.slice(0, 0, I).t().contiguous();
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 1] = g.dw.slice(0, I).t().contiguous();
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 2] = g.db;
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 3] = g.db;

            dh0[static_cast<size_t>(l)] = g.dh_prev;
            dc0[static_cast<size_t>(l)] = g.dc_prev;
            dy = g.dx; // this layer's input gradient is the layer below's output gradient
        }

        auto grad_input = batch_first ? dy.transpose(0, 1).contiguous() : dy;

        torch::autograd::variable_list grads;
        grads.reserve(1 + 2 + grad_params.size() + 2);
        grads.push_back(grad_input);
        grads.push_back(at::stack(dh0, 0));
        grads.push_back(at::stack(dc0, 0));
        for (auto &g : grad_params) {
            grads.push_back(g);
        }
        grads.emplace_back(); // num_layers -- not a tensor, but it still occupies a slot
        grads.emplace_back(); // batch_first
        return grads;
    }
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> lstm_autograd(const at::Tensor &input, at::TensorList hx,
                                                             at::TensorList params, bool has_biases,
                                                             int64_t num_layers, double dropout, bool train,
                                                             bool bidirectional, bool batch_first)
{
    const c10::OptionalDeviceGuard guard(input.device());
    CheckWindow(input, hx, params, has_biases, num_layers, dropout, bidirectional);

    std::vector<at::Tensor> hx_and_params;
    hx_and_params.reserve(2 + params.size());
    hx_and_params.push_back(hx[0]);
    hx_and_params.push_back(hx[1]);
    for (const auto &p : params) {
        hx_and_params.push_back(p);
    }

    /* The cast is load-bearing. Function::apply deduces from what is PASSED, not from what forward
     * declares, and ExtractVariables only flattens when the deduced type is at::TensorList -- a
     * std::vector<Tensor> matches its generic template first and gets counted as one non-variable
     * argument, so backward is then asked for four gradients instead of 3 + 4L. */
    auto out = LstmFunction::apply(input, at::TensorList(hx_and_params), num_layers, batch_first);
    return {out[0], out[1], out[2]};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> lstm_meta(const at::Tensor &input, at::TensorList hx,
                                                         at::TensorList params, bool has_biases,
                                                         int64_t num_layers, double dropout, bool train,
                                                         bool bidirectional, bool batch_first)
{
    TORCH_CHECK(hx.size() == 2, "hx must be [h0, c0]");
    const int64_t H = hx[0].size(2);
    const int64_t seq = batch_first ? input.size(1) : input.size(0);
    const int64_t B = batch_first ? input.size(0) : input.size(1);
    auto out = batch_first ? at::empty({B, seq, H}, input.options()) : at::empty({seq, B, H}, input.options());
    return {out, at::empty_like(hx[0]), at::empty_like(hx[1])};
}

TORCH_LIBRARY_FRAGMENT(npu_vf_testkits, m)
{
    // Copied verbatim from native_functions.yaml's lstm.input so the three legs line up parameter
    // for parameter. lstm.data (PackedSequence) is not offered: packed input is outside the
    // operator's window to begin with.
    m.def("lstm(Tensor input, Tensor[] hx, Tensor[] params, bool has_biases, int num_layers, float dropout, "
          "bool train, bool bidirectional, bool batch_first) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(npu_vf_testkits, Meta, m)
{
    m.impl("lstm", lstm_meta);
}

TORCH_LIBRARY_IMPL(npu_vf_testkits, PrivateUse1, m)
{
    m.impl("lstm", lstm_npu);
}

TORCH_LIBRARY_IMPL(npu_vf_testkits, AutogradPrivateUse1, m)
{
    m.impl("lstm", lstm_autograd);
}

} // namespace npu_vf_testkits
