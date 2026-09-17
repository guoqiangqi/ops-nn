/**
 * torch.ops.npu_vf_testkits.lstm -- signature-compatible with aten's lstm.input.
 *
 * WHY THIS EXISTS. The comparison we want is three legs of the SAME signature: this operator on the
 * NPU, torch._VF.lstm at float64 as golden, and same-dtype CUDA as the competitor.
 * The default ACLNN adapter is registered at the end of this file; the implementations below
 * retain explicit l0op/raw diagnostic paths with their own layer stacking and autograd.
 * Those diagnostic paths do not validate public ACLNN parameter handling or dispatch.
 * The default ACLNN adapter is forward-only, and keeps all layer dispatch in production code.
 */

#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/autograd.h>
#include <torch/library.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "../op_host/lstm_grad_tiling.h"
#include "../op_host/lstm_tiling.h"
#include "../op_kernel/lstm_grad_launch.h"
#include "../op_kernel/lstm_launch.h"
#ifdef NPU_VF_FORWARD_ACLNN
#include "lstm_aclnn.h"
#endif
#ifdef NPU_VF_FORWARD_L0
#include "lstm_l0.h"
#endif

namespace npu_vf_testkits {

namespace {

constexpr int64_t kParamsPerLayer = 4; // w_ih, w_hh, b_ih, b_hh
constexpr size_t kSavedPerLayer = 11;  // x, w, h0, c0, h, c, i, j, f, o, tanhc
constexpr int64_t kGates = 4;
constexpr int64_t kC0 = 8;        // fp32 fractal width, == SingleLayerLstmFwd::C0F
constexpr int64_t kC0Bytes = 32;  // the fractal is 32 BYTES; its ELEMENT count follows the dtype

/* ------------------------------------------------------------------------------------------------
 * PADDING I AND H UP TO THE FRACTAL WIDTH
 *
 * The kernel does no internal padding: input_size and hidden_size must be multiples of 8 or the
 * tiling refuses (lstm_tiling.cpp:31-33). Real models are full of shapes that are not -- a 300-wide
 * embedding, a 100-wide hidden -- and unaligned shapes are the largest tier of the matrix upstream
 * settled on. So the host pads up to the next multiple of 8, runs the padded problem, and slices
 * the answer back.
 *
 * The padding is exact, not approximate, and it is worth writing down why. Give the padded hidden
 * units a zero bias, zero weight rows and a zero initial state: then z = 0, so i = f = o =
 * sigmoid(0) = 0.5 and j = tanh(0) = 0, so c = 0.5 * c_prev + 0.5 * 0. With c_prev starting at zero
 * the padded cell stays exactly zero forever, and h = o * tanh(0) = 0 with it. The padded hidden
 * columns therefore feed nothing back into the recurrence. The zero rows in w cut the same path a
 * second time, so neither one alone has to be trusted.
 *
 * What this costs, and it must not be forgotten when reading a report: a padded row tests the
 * operator TOGETHER WITH this wrapper, not a remainder path in the kernel -- there is none. And the
 * arithmetic grows: I 17 -> 24 with H 17 -> 24 is a little under 2x.
 *
 * NPU_VF_TESTKITS_NO_PAD=1 turns the padding off, so an unaligned shape is refused again. That is
 * what keeps the padded tier from being circular: if this wrapper ever started rounding shapes it
 * ought to refuse, every padded row would stay green and say nothing.
 * ---------------------------------------------------------------------------------------------- */
/* Read every call, not once into a static. A switch that only takes effect when it is set before
 * the process starts is a trap: the test that turns padding off would appear to pass while the
 * padding was still on. It is a getenv per layer, a handful per launch. */
bool PaddingEnabled()
{
    const char *v = std::getenv("NPU_VF_TESTKITS_NO_PAD");
    return !(v != nullptr && v[0] != '\0' && v[0] != '0');
}

/* ------------------------------------------------------------------------------------------------
 * THE TWO AXES NO LONGER SHARE ONE FRACTAL WIDTH.
 *
 * C0 is 32 BYTES, so it is 8 elements at fp32 and 16 at fp16 and bf16. input_size is phase A's K
 * axis and phase A is the only place the caller's dtype reaches the cube, so ITS rule follows the
 * dtype. hidden_size is bounded by phase B and the epilogue, which the operator keeps in fp32 at
 * every dtype so that the recurrence state is never rounded -- so ITS rule stays at 8.
 * --------------------------------------------------------------------------------------------- */
int64_t WidthOf(c10::ScalarType t)
{
    return (t == at::kFloat) ? 4 : 2; // callers have already refused everything else
}

/* input_size's padded width. IT NO LONGER FOLLOWS THE DTYPE: phase A widens x and w[0:I] to fp32
 * before the cube sees them, so the fp32 fractal governs at all three dtypes. The parameter stays
 * so the call sites read the same and so a future divergence has a place to live. */
int64_t InputC0(c10::ScalarType t)
{
    (void)t;
    return kC0;
}

int64_t AlignTo(int64_t n, int64_t c0)
{
    return PaddingEnabled() ? ((n + c0 - 1) / c0) * c0 : n;
}

/* hidden_size's padded width.
 *
 * IN A MULTI-LAYER STACK THIS SAME WIDTH BECOMES THE NEXT LAYER'S input_size, so it has to satisfy
 * both rules at once; with one layer it only has to satisfy the hidden one. Padding every stack to
 * the wider rule would be simpler and would also stop H = 8, 24, 40 ... from ever reaching the
 * kernel at fp16 -- exactly the values that show hidden_size's rule did NOT move with the dtype. */
int64_t AlignHidden(int64_t h, c10::ScalarType t, int64_t num_layers)
{
    const int64_t in_c0 = InputC0(t);
    const int64_t c0 = (num_layers > 1 && in_c0 > kC0) ? in_c0 : kC0;
    return AlignTo(h, c0);
}

/* input_size's padded width, WITH A FLOOR OF ONE C0 BLOCK.
 *
 * AlignTo(0, c0) is 0, and an operand with no columns has no fractal at all -- the tiling refuses
 * it. input_size 0 is a shape torch computes, though: the input projection contributes nothing and
 * the gates are h @ W_hh + b. Padding to one block of zeros gives the cube a well-formed operand
 * whose product with the likewise zero-padded w_ih is the zero that contribution should be, so the
 * degenerate case runs down the ordinary path with no branch anywhere below this line.
 *
 * Both forwards call this -- lstm_npu and LstmFunction::forward -- because either can be the one a
 * given call reaches, and a width they disagreed on would be a silently wrong projection. */
int64_t PaddedInputWidth(int64_t input_size, c10::ScalarType t)
{
    const int64_t c0 = InputC0(t);
    const int64_t w = AlignTo(input_size, c0);
    return (w == 0) ? c0 : w;
}

/* Widen the last axis with zeros. */
at::Tensor PadTail(const at::Tensor &t, int64_t width)
{
    const int64_t have = t.size(t.dim() - 1);
    return have == width ? t.contiguous() : at::constant_pad_nd(t, {0, width - have}).contiguous();
}

/* [.., 4 * from] -> [.., 4 * to], keeping the first `to` columns of each gate block -- the inverse
 * of how a padded weight and bias are laid out, and the shape every gate-wise gradient comes in. */
at::Tensor NarrowGates(const at::Tensor &t, int64_t to, int64_t from)
{
    if (to == from) {
        return t;
    }
    const int64_t d = t.dim() - 1;
    std::vector<at::Tensor> parts;
    parts.reserve(kGates);
    for (int64_t g = 0; g < kGates; ++g) {
        parts.push_back(t.slice(d, g * from, g * from + to));
    }
    return at::cat(parts, d).contiguous();
}

/* The kernel takes ONE fused weight [Ip + Hp, 4Hp]: input rows first, then the hidden rows already
 * transposed -- that is the operand the recurrence's cube wants, so the kernel reaches it with a
 * pointer offset and never copies. PyTorch keeps them apart and untransposed, as [4H, I] and
 * [4H, H]. Gate order needs no permutation: aten's flat-weight column order is i, f, g, o and this
 * operator's "ifjo" is the same thing with g spelled j. */
at::Tensor FuseWeights(const at::Tensor &w_ih, const at::Tensor &w_hh, int64_t ip, int64_t hp)
{
    const int64_t I = w_ih.size(1);
    const int64_t H = w_hh.size(1);
    auto fused = at::cat({w_ih.t(), w_hh.t()}, /*dim=*/0).contiguous(); // [I + H, 4H]
    if (I == ip && H == hp) {
        return fused;
    }
    auto out = at::zeros({ip + hp, kGates * hp}, fused.options());
    for (int64_t g = 0; g < kGates; ++g) {
        auto src = fused.slice(1, g * H, g * H + H); // [I + H, H] -- one gate
        out.slice(0, 0, I).slice(1, g * hp, g * hp + H).copy_(src.slice(0, 0, I));
        out.slice(0, ip, ip + H).slice(1, g * hp, g * hp + H).copy_(src.slice(0, I, I + H));
    }
    return out;
}

/* b_ih + b_hh, widened per gate block. The operator is handed the sum: it has one bias row.
 *
 * AND IT IS FP32 WHATEVER THE CALLER'S DTYPE IS. `b` is the one input whose dtype does not follow
 * x: it reaches the cube through the bias table, which takes fp32 and nothing else. The sum is
 * formed at the caller's width first and converted after, which is the order aclnn_lstm.cpp uses
 * for the same reason -- adding two half tensors then converting matches what the framework path
 * does, converting first would not. */
at::Tensor FuseBias(const at::Tensor &b_ih, const at::Tensor &b_hh, int64_t hp)
{
    /* CONVERT FIRST, THEN ADD. `(b_ih + b_hh).to(kFloat)` performs the addition at the CALLER's
     * width and rounds the sum before the kernel ever sees it -- up to half an fp16 ulp of error in
     * a value the operator then treats as exact. The float64 reference adds in float64, so that
     * rounding shows up as a whole ulp on the output: measured with x and the initial state set to
     * zero, where the gates ARE the bias, 17% of outputs came back one ulp off the correctly
     * rounded result, and the two arms of the same kernel disagreed at fp16 and fp32. Widening the
     * cube's operands does not touch it -- the loss is upstream of the cube. */
    auto b = (b_ih.to(at::kFloat) + b_hh.to(at::kFloat)).contiguous();
    const int64_t H = b.size(0) / kGates;
    if (H == hp) {
        return b;
    }
    auto out = at::zeros({kGates * hp}, b.options());
    for (int64_t g = 0; g < kGates; ++g) {
        out.slice(0, g * hp, g * hp + H).copy_(b.slice(0, g * H, g * H + H));
    }
    return out;
}

template <typename T> at::Tensor StructToDevice(const T &s, const at::Tensor &like)
{
    auto host = at::empty({static_cast<int64_t>(sizeof(T))},
                          at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(host.data_ptr(), &s, sizeof(T));
    return host.to(like.device());
}

struct LayerForward {
    at::Tensor y; // [T, B, H] at the operator's width -- the layer's result
    /* The saved state, fp32 at every operator width. `h` is the same quantity as `y`; the kernel
     * writes both, one narrowed and one not, because the backward reads this one. See the
     * allocation in RunOneLayerForward for why it stays wide. */
    at::Tensor h;
    at::Tensor c;
    at::Tensor i, j, f, o, tanhc;
};

/* The operator is built once per element width, so the launcher is chosen by dtype rather than
 * passed one. Returning nullptr rather than falling back to fp32: a testkit that quietly ran the
 * wrong binary would report green for a dtype it never exercised. */
#ifndef NPU_VF_FORWARD_L0
using LstmLaunchFn = void (*)(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                              GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, uint32_t, void *);

LstmLaunchFn LaunchFor(c10::ScalarType t)
{
    switch (t) {
        case at::kFloat:
            return &launch_single_layer_lstm_fp32;
        case at::kHalf:
            return &launch_single_layer_lstm_fp16;
        case at::kBFloat16:
            return &launch_single_layer_lstm_bf16;
        default:
            return nullptr;
    }
}
#endif

/* One FullLayer: one layer, one direction, the whole time axis, one kernel launch. */
LayerForward RunOneLayer(const at::Tensor &x, const at::Tensor &w, const at::Tensor &b, const at::Tensor &h0,
                         const at::Tensor &c0, int64_t logicalInputSize, int64_t logicalHiddenSize)
{
    const int64_t T = x.size(0);
    const int64_t B = x.size(1);
    const int64_t I = x.size(2);
    const int64_t H = h0.size(1);
    TORCH_CHECK(logicalInputSize >= 0 && logicalInputSize <= I &&
                    logicalHiddenSize > 0 && logicalHiddenSize <= H,
                "npu_vf_testkits.lstm: logical input/hidden extents must fit padded storage extents");

    /* THE OPERATOR'S WIDTH IS w's, NOT x's. x arrives fp32 at every width (see the note at the
     * launch below), so reading the dtype off it would pick the fp32 kernel for a half layer. */
    const auto dt = w.scalar_type();
#ifndef NPU_VF_FORWARD_L0
    auto *launch = LaunchFor(dt);
    TORCH_CHECK(launch != nullptr, "npu_vf_testkits.lstm: no kernel for ", dt);
#endif
    TORCH_CHECK(h0.scalar_type() == dt && c0.scalar_type() == dt,
                "npu_vf_testkits.lstm: init_h / init_c must match w's dtype");
    /* The bias is the exception, and it is checked rather than converted here: converting at the
     * launch site would hide a caller that forgot, and FuseBias is where the conversion belongs. */
    TORCH_CHECK(b.scalar_type() == at::kFloat, "npu_vf_testkits.lstm: b must be fp32, got ", b.scalar_type());

#ifndef NPU_VF_FORWARD_L0
    auto plan = PlanLstmTiling(static_cast<uint32_t>(T), static_cast<uint32_t>(B), static_cast<uint32_t>(I),
                               static_cast<uint32_t>(H), /*seq_len_max=*/0,
                               static_cast<uint32_t>(WidthOf(dt)), static_cast<uint32_t>(logicalInputSize),
                               static_cast<uint32_t>(logicalHiddenSize));
    TORCH_CHECK(plan.ok, "npu_vf_testkits.lstm: ", plan.why);
#endif

    const auto opts = w.options();
    /* THE SAVED PLANES ARE fp32 AT EVERY OPERATOR WIDTH, AND THE OPERATOR DECLARES THEM SO.
     *
     * `y` is the result and follows x. output_h, output_c and the five gate planes are the state
     * SingleLayerLstmGrad reads back; they are fp32 in the recurrence and the kernel now writes
     * them out without narrowing. Allocating them at x's width instead would hand the kernel half
     * the bytes it writes.
     *
     * The reason they stay wide is measured, not stylistic: with fp32 state the backward's worst
     * mare over all five gradients is 0.82 - 0.99 against the L2 limit of 2.0, and with the state
     * narrowed to the operator's own width it is 13 - 105, at both half and bfloat16. */
    const auto save_opts = opts.dtype(at::kFloat);
    LayerForward r;
    r.y = at::empty({T, B, H}, opts);
    r.h = at::empty({T, B, H}, save_opts); // the same quantity as y, kept wide
    r.c = at::empty({T, B, H}, save_opts);
    r.i = at::empty({T, B, H}, save_opts);
    r.j = at::empty({T, B, H}, save_opts);
    r.f = at::empty({T, B, H}, save_opts);
    r.o = at::empty({T, B, H}, save_opts);
    r.tanhc = at::empty({T, B, H}, save_opts);

#ifdef NPU_VF_FORWARD_L0
    RunLstmL0(x.to(at::kFloat).contiguous(), w, b, h0, c0,
               {r.y, r.h, r.c, r.i, r.j, r.f, r.o, r.tanhc}, logicalInputSize, logicalHiddenSize);
#else
    /* Direct launch hands the kernel our buffer as the base of its own area -- there is no runtime
     * reserve in front of it, unlike the aclnn path.
     *
     * FLOATS, NOT `opts`. The four buffers behind this pointer -- igates, hAll, cAll, store -- are
     * the recurrence's own numbers, and the operator keeps those in fp32 at every dtype. Sizing it
     * from x's options would allocate half the bytes at fp16 and bf16, and the kernel would write
     * past the end of it. */
    auto workspace = at::empty({static_cast<int64_t>(plan.workspace_floats)}, opts.dtype(at::kFloat));
    auto tiling = StructToDevice(plan.data, x);

    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t block_dim = plan.data.blockDim;
    auto y = r.y, out_h = r.h, c = r.c, gi = r.i, gj = r.j, gf = r.f, go = r.o, gt = r.tanhc;

    /* x REACHES THE KERNEL AS fp32, WHATEVER THE OPERATOR'S WIDTH IS. In a stacked LSTM layer
     * l+1's x is layer l's h, which comes back fp32 already; layer 0's is an exact widening of the
     * caller's own tensor. See the note at xF32 in the kernel for what the narrowing used to cost.
     * The cast is a no-op when x is already fp32. */
    auto x_f32 = x.to(at::kFloat).contiguous();
    auto call = [=]() -> int {
        launch(
            (GM_ADDR)x_f32.data_ptr(), (GM_ADDR)w.data_ptr(), (GM_ADDR)b.data_ptr(), (GM_ADDR)h0.data_ptr(),
            (GM_ADDR)c0.data_ptr(), /*seq_length=*/nullptr, (GM_ADDR)y.data_ptr(), (GM_ADDR)out_h.data_ptr(),
            (GM_ADDR)c.data_ptr(), (GM_ADDR)gi.data_ptr(), (GM_ADDR)gj.data_ptr(), (GM_ADDR)gf.data_ptr(),
            (GM_ADDR)go.data_ptr(), (GM_ADDR)gt.data_ptr(), (GM_ADDR)workspace.data_ptr(),
            (GM_ADDR)tiling.data_ptr(), block_dim, stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("SingleLayerLstm", call);
#endif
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

    const int64_t elem_bytes = static_cast<int64_t>(c10::elementSize(w.scalar_type())); // w, not x -- x is fp32
    auto plan = PlanLstmGradTiling(T, B, I, H, /*has_bias=*/true, elem_bytes);
    TORCH_CHECK(plan.ok, "npu_vf_testkits.lstm backward: ", plan.why);

    /* THE SAVED STATE REACHES THE KERNEL AS fp32; x, w, dy, dh, dc AND THE OUTPUTS DO NOT.
     *
     * The seven planes already arrive wide -- the forward writes them that way. init_h and init_c
     * are the caller's own tensors and arrive at the caller's width, so they are widened here; the
     * cast is exact and invents nothing, and it puts them in the same region the kernel fills from
     * the h and c histories when a time block's predecessor is inside the sequence rather than at
     * its start. */
    for (const auto &pl : {h, c, gi, gj, gf, go, gt}) {
        TORCH_CHECK(pl.scalar_type() == at::kFloat,
                    "npu_vf_testkits.lstm backward: the saved state must be float32, got ", pl.scalar_type());
    }
    auto h0_f32 = h0.to(at::kFloat).contiguous();
    auto c0_f32 = c0.to(at::kFloat).contiguous();
    auto x_f32 = x.to(at::kFloat).contiguous();   // exact; see r.dx
    auto dy_f32 = dy.to(at::kFloat).contiguous(); // the layer above's dx, or the caller's grad_output

    /* zeros, not empty. dw and db are accumulated across time steps and across the cores that own
     * different column chunks, so whatever was in the buffer would be added to the answer. dx is
     * written per chunk and dh_prev / dc_prev only on the last step; zeroing all five costs one
     * memset and removes a whole class of "it was right yesterday" bug. */
    const auto opts = w.options(); // the operator's width; x and dy are fp32
    LayerBackward r;
    /* THE BACKWARD TAKES w AND PRODUCES dw AS [4H, I+H] -- THE TRANSPOSE OF THE FORWARD'S FUSED
     * WEIGHT, AND THE TWO KERNELS REALLY DO DISAGREE ABOUT THIS.
     *
     * The forward wants [I+H, 4H] because its rows [I, I+H) ARE W_hh already transposed, which its
     * cube reads with a pointer offset. The backward's regbase kernel reads 4H ROWS of pitch
     * (I+H) -- `single_layer_lstm_grad_regbase_small.h` says so at the w staging copy, "w[:, I:I+H]:
     * 4H rows of H cols out of a (I+H)-pitched GM matrix", and every stride there is built from
     * `cols_ = inputSize_ + hidden_`.
     *
     * Feeding it the forward's layout is silent: the shapes multiply out, the kernel runs, the
     * FORWARD outputs stay correct because they never touch this buffer, and every gradient comes
     * back wrong. Measured against a float64 autograd reference at T=4 B=3 I=17 H=16 fp32, the
     * forward outputs agreed to 2.7e-8 while dx, dh0, dc0, dw and db were off by 0.25 to 2.0
     * absolute -- and our dw_hh came back holding dw_ih's value range, which is the transpose
     * showing through.
     *
     * The transpose is done HERE rather than at the call sites so that `LayerBackward::dw` keeps
     * one meaning -- the forward's layout -- for everything downstream. */
    auto w_bwd = w.t().contiguous();               // [4H, I+H], what the backward reads
    auto dw_bwd = at::zeros({4 * H, I + H}, opts); // [4H, I+H], what the backward writes
    r.db = at::zeros({4 * H}, opts);
    /* dx IS fp32: it is the layer below's dy, and only the bottom layer's reaches the caller,
     * which narrows it there. Same argument as x -- see the note at Init in the kernel. */
    r.dx = at::zeros({T, B, I}, opts.dtype(at::kFloat));
    r.dh_prev = at::zeros({B, H}, opts);
    r.dc_prev = at::zeros({B, H}, opts);

    auto tiling = StructToDevice(plan.data, x);
    /* ZEROS, AND fp32 WHATEVER x IS. The per-time-block partial sums of dw and db are atomic-added
     * into this; see the note on LstmGradTilingResult::workspace_floats. Empty at float32, where
     * the outputs are their own accumulators -- an empty tensor's data_ptr is null and the kernel
     * never dereferences it there. */
    auto ws = at::zeros({plan.workspace_floats}, opts.dtype(at::kFloat));
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t block_dim = plan.block_dim;
    auto dw = dw_bwd, db = r.db, dx = r.dx, dhp = r.dh_prev, dcp = r.dc_prev;
    auto ih = h0_f32, ic = c0_f32, xf = x_f32, dyf = dy_f32;

    /* Chosen by dtype, not passed one -- the same discipline LaunchFor uses for the forward, and
     * for the same reason: a testkit that quietly ran the fp32 binary for a half call would report
     * green for a width it never exercised. */
    using LstmGradLaunchFn = void (*)(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                                      GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                                      GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, uint32_t, void *);
    LstmGradLaunchFn launch = nullptr;
    switch (w.scalar_type()) {
        case at::kFloat:
            launch = &launch_single_layer_lstm_grad_fp32;
            break;
        case at::kHalf:
            launch = &launch_single_layer_lstm_grad_fp16;
            break;
        case at::kBFloat16:
            launch = &launch_single_layer_lstm_grad_bf16;
            break;
        default:
            break;
    }
    TORCH_CHECK(launch != nullptr, "npu_vf_testkits.lstm backward: ", w.scalar_type(),
                " has no SingleLayerLstmGrad binary -- the OpDef declares {float32, float16, bfloat16}");

    auto call = [=]() -> int {
        launch(
            (GM_ADDR)xf.data_ptr(), (GM_ADDR)w_bwd.data_ptr(), (GM_ADDR)ih.data_ptr(), (GM_ADDR)ic.data_ptr(),
            (GM_ADDR)h.data_ptr(), (GM_ADDR)c.data_ptr(), (GM_ADDR)dyf.data_ptr(), (GM_ADDR)dh.data_ptr(),
            (GM_ADDR)dc.data_ptr(), (GM_ADDR)gi.data_ptr(), (GM_ADDR)gj.data_ptr(), (GM_ADDR)gf.data_ptr(),
            (GM_ADDR)go.data_ptr(), (GM_ADDR)gt.data_ptr(), (GM_ADDR)dw.data_ptr(), (GM_ADDR)db.data_ptr(),
            (GM_ADDR)dx.data_ptr(), (GM_ADDR)dhp.data_ptr(), (GM_ADDR)dcp.data_ptr(),
            (GM_ADDR)ws.data_ptr(), (GM_ADDR)tiling.data_ptr(), block_dim, stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("SingleLayerLstmGrad", call);
    /* Back to the forward's layout, so `LayerBackward::dw` means the same thing as `w` does. */
    r.dw = dw_bwd.t().contiguous();
    return r;
}

/* ------------------------------------------------------------------------------------------------
 * TWO KINDS OF REFUSAL, TWO FUNCTIONS. Keeping them apart is the whole point.
 *
 * CheckShapeContract  The call is malformed. `torch._VF.lstm` turns it down too, so a reject case
 *                     asserts BOTH legs refuse. This is the operator's shape contract, the same one
 *                     spec.yaml lists under shape_constraints.global_constraints.
 *
 * CheckTestkitScope   The call is perfectly legal and torch computes it. We refuse only because THIS
 *                     FILE has not implemented it, or because the comparison cannot judge it. Never
 *                     a reject case -- reporting it as one would call a to-do a defect.
 *
 * Refuse either way, never fall back. A testkit that quietly computed the right answer down some
 * other path would report green for an operator it never ran.
 * ---------------------------------------------------------------------------------------------- */

/* WHY THIS FUNCTION HAS TO EXIST HERE.
 *
 * The real operator's host tiling validates these relations (DESIGN.md 3.3 step 3: x [T,B,I],
 * w [I+H,4H], b [4H], init_h/init_c [B,H]). This testkit does not go through it -- it has its own
 * PlanLstmTiling, and that one takes four scalars, so it cannot compare w_ih.size(1) against
 * x.size(2) even in principle. Rewriting the host side dropped this layer; these checks put it back.
 *
 * Without them the failure mode is the bad one: not "refused for the wrong reason" but "not refused
 * at all, and the kernel computed something from mismatched operands".
 */
void CheckShapeContract(const at::Tensor &input, at::TensorList hx, at::TensorList params,
                        int64_t num_layers, bool batch_first)
{
    TORCH_CHECK(input.dim() == 3, "npu_vf_testkits.lstm: input must be [T, B, I] (or [B, T, I] with "
                                  "batch_first), got rank ", input.dim());
    /* The dtype gate is NOT here any more, and the move is the point of the taxonomy above:
     * torch._VF.lstm computes fp16, bf16 and fp64 quite happily, so refusing one of them is never a
     * shape-contract failure. What this operator does and does not implement is a testkit-scope
     * question and lives in CheckTestkitScope. */
    TORCH_CHECK(hx.size() == 2, "npu_vf_testkits.lstm: hx must be [h0, c0], got ", hx.size(), " tensor(s)");
    TORCH_CHECK(num_layers > 0, "npu_vf_testkits.lstm: num_layers must be positive, got ", num_layers);
    TORCH_CHECK(static_cast<int64_t>(params.size()) == num_layers * kParamsPerLayer,
                "npu_vf_testkits.lstm: expected ", num_layers * kParamsPerLayer, " params for ", num_layers,
                " layers, got ", params.size());

    const int64_t batch = batch_first ? input.size(0) : input.size(1);
    const int64_t input_size = input.size(2);
    /* ONLY THE TIME AXIS HAS TO BE POSITIVE, and the other two are not an oversight.
     *   batch 0     torch._VF.lstm returns (T, 0, H), (1, 0, H), (1, 0, H) -- an empty result, not
     *               an error, and a caller that slices a batch to nothing gets it routinely.
     *   input_size 0 torch computes it too: the input projection contributes nothing and the gates
     *               are h @ W_hh + b. The shape is legal; only the arithmetic degenerates.
     *   hidden 0    every output is empty, so there is nothing to compute and nothing to refuse.
     * A zero-length SEQUENCE is different: torch itself raises "Expected sequence length to be
     * larger than 0 in RNN", so refusing it is matching the reference rather than narrowing it.
     * The axis that carries time depends on batch_first, which is why this is not input.size(0). */
    const int64_t seq_len = batch_first ? input.size(1) : input.size(0);
    TORCH_CHECK(seq_len > 0, "npu_vf_testkits.lstm: every extent of input must be positive, got ",
                input.sizes());

    for (size_t n = 0; n < hx.size(); ++n) {
        const char *what = (n == 0) ? "h0" : "c0";
        TORCH_CHECK(hx[n].dim() == 3, "npu_vf_testkits.lstm: ", what,
                    " must be [num_layers, B, H], got rank ", hx[n].dim());
        TORCH_CHECK(hx[n].size(0) == num_layers, "npu_vf_testkits.lstm: ", what, " has ", hx[n].size(0),
                    " layer(s), num_layers is ", num_layers);
        TORCH_CHECK(hx[n].size(1) == batch, "npu_vf_testkits.lstm: ", what, " has batch ", hx[n].size(1),
                    ", input has batch ", batch);
        TORCH_CHECK(hx[n].scalar_type() == input.scalar_type(), "npu_vf_testkits.lstm: ", what,
                    " is ", hx[n].scalar_type(), ", input is ", input.scalar_type());
    }
    /* NO LOWER BOUND ON hidden_size. Zero is legal and yields empty outputs -- see the note on the
     * input extents. What still has to agree is h0's hidden against c0's. */
    const int64_t hidden = hx[0].size(2);
    TORCH_CHECK(hx[1].size(2) == hidden, "npu_vf_testkits.lstm: c0 hidden ", hx[1].size(2),
                " disagrees with h0 hidden ", hidden);

    /* Layer 0 consumes input_size; every later layer consumes hidden_size -- apply_layer_stack. */
    for (int64_t l = 0; l < num_layers; ++l) {
        const int64_t expect_in = (l == 0) ? input_size : hidden;
        const at::Tensor &w_ih = params[l * kParamsPerLayer + 0];
        const at::Tensor &w_hh = params[l * kParamsPerLayer + 1];
        const at::Tensor &b_ih = params[l * kParamsPerLayer + 2];
        const at::Tensor &b_hh = params[l * kParamsPerLayer + 3];

        TORCH_CHECK(w_ih.dim() == 2 && w_ih.size(0) == kGates * hidden && w_ih.size(1) == expect_in,
                    "npu_vf_testkits.lstm: layer ", l, " w_ih must be [", kGates * hidden, ", ",
                    expect_in, "], got ", w_ih.sizes());
        TORCH_CHECK(w_hh.dim() == 2 && w_hh.size(0) == kGates * hidden && w_hh.size(1) == hidden,
                    "npu_vf_testkits.lstm: layer ", l, " w_hh must be [", kGates * hidden, ", ",
                    hidden, "], got ", w_hh.sizes());
        TORCH_CHECK(b_ih.dim() == 1 && b_ih.size(0) == kGates * hidden,
                    "npu_vf_testkits.lstm: layer ", l, " b_ih must be [", kGates * hidden, "], got ",
                    b_ih.sizes());
        TORCH_CHECK(b_hh.dim() == 1 && b_hh.size(0) == kGates * hidden,
                    "npu_vf_testkits.lstm: layer ", l, " b_hh must be [", kGates * hidden, "], got ",
                    b_hh.sizes());
        auto same_dtype = [&](const at::Tensor &p, const char *name) {
            TORCH_CHECK(p.scalar_type() == input.scalar_type(), "npu_vf_testkits.lstm: layer ", l,
                        " ", name, " is ", p.scalar_type(), ", input is ", input.scalar_type());
        };
        same_dtype(w_ih, "w_ih");
        same_dtype(w_hh, "w_hh");
        same_dtype(b_ih, "b_ih");
        same_dtype(b_hh, "b_hh");
    }
}

/* Legal calls this testkit does not drive. See the header comment above for why none of these is a
 * reject case: torch computes all three. */
void CheckTestkitScope(const at::Tensor &input, bool needs_backward, bool has_biases, double dropout,
                       bool bidirectional)
{
    /* FORWARD AND BACKWARD NOW TAKE THE SAME THREE WIDTHS, and getting there was a change to the
     * OPERATOR as well as to this file.
     *
     * SingleLayerLstm was always built for fp32, fp16 and bf16. SingleLayerLstmGrad declared
     * {DT_FLOAT, DT_FLOAT16} and its ascend950 binary config carried two entries, so bf16 had no
     * declaration and no binary -- while the shipped class had been width-generic all along
     * (LoadF32<T> casts up, StoreF32<T> casts down with CAST_RINT, layout_.Fill takes sizeof(T)).
     * The change added DT_BF16 to all 22 tensors of the OpDef, a third entry to the binary config,
     * and a third instantiation to this testkit's launcher. The class itself was not edited.
     *
     * What this file contributed to the old restriction was its own: a check here that pinned the
     * backward to fp32, a launcher hardcoded to <float>, and a tiling that passed 4 bytes whatever
     * the caller's width was. All three were testkit bugs wearing the operator's name. */
    const auto dt = input.scalar_type();
    const bool forward_ok = (dt == at::kFloat || dt == at::kHalf || dt == at::kBFloat16);
    TORCH_CHECK(forward_ok, "npu_vf_testkits.lstm: ", dt,
                " is legal for lstm.input; this operator implements fp32, fp16 and bf16");
    TORCH_CHECK(!needs_backward || forward_ok, "npu_vf_testkits.lstm: ", dt,
                " is not one of the widths SingleLayerLstmGrad declares.");

    TORCH_CHECK(!bidirectional,
                "npu_vf_testkits.lstm: bidirectional is legal for lstm.input and in scope for the "
                "operator (one launch per direction, composed above it) -- this testkit has not "
                "implemented the composition yet");
    TORCH_CHECK(has_biases,
                "npu_vf_testkits.lstm: has_biases=False is legal for lstm.input (two params per "
                "layer, equivalent to b = 0) -- this testkit has not implemented it yet");
    TORCH_CHECK(dropout == 0.0,
                "npu_vf_testkits.lstm: dropout is legal and never reaches this operator (aten applies "
                "it between layers), but it draws from the global RNG, so the three legs would each "
                "draw a different mask and there is no golden to compare against -- not tested");
}

/* THE RESULT WHEN THERE IS NOTHING TO COMPUTE: batch 0 or hidden_size 0. Both make every one of
 * the three outputs empty, so there is no kernel to launch and no tiling to pick -- and launching
 * one would be worse than pointless, since every on-chip extent is derived from a row count or a
 * column count that is zero here.
 *
 * THE SHAPES STILL HAVE TO BE RIGHT. An empty tensor carries extents, and a caller that stacks or
 * concatenates the result reads them: y is [T, B, H] (transposed under batch_first), h_n and c_n
 * are [num_layers, B, H]. torch._VF.lstm returns exactly these, which is what this matches.
 *
 * input_size 0 is NOT handled here. That case has real work to do -- the gates are h @ W_hh + b and
 * the recurrence runs over every timestep -- so it goes down the ordinary path, where
 * PaddedInputWidth gives it one C0 block of zeros to project. */
bool IsEmptyResult(int64_t batch, int64_t hidden)
{
    return batch == 0 || hidden == 0;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> EmptyResult(const at::Tensor &input, int64_t num_layers,
                                                           int64_t batch, int64_t hidden, bool batch_first)
{
    const int64_t seq = batch_first ? input.size(1) : input.size(0);
    auto y = batch_first ? at::empty({batch, seq, hidden}, input.options())
                         : at::empty({seq, batch, hidden}, input.options());
    return {y, at::empty({num_layers, batch, hidden}, input.options()),
            at::empty({num_layers, batch, hidden}, input.options())};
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
    CheckTestkitScope(input, /*needs_backward=*/false, has_biases, dropout, bidirectional);
    CheckShapeContract(input, hx, params, num_layers, batch_first);

    const int64_t H = hx[0].size(2);
    const int64_t B = batch_first ? input.size(0) : input.size(1);
    if (IsEmptyResult(B, H)) {
        return EmptyResult(input, num_layers, B, H, batch_first);
    }
    const int64_t hp = AlignHidden(H, input.scalar_type(), num_layers);

    /* Everything below runs at the padded widths. Note what does NOT happen between layers: layer
     * l+1's input size is layer l's hidden size, so its padded input size is the same hp the
     * previous layer already produced. The stack is padded once, at the bottom, and unpadded once,
     * at the top. */
    auto layer_input = PadTail(batch_first ? input.transpose(0, 1) : input,
                               PaddedInputWidth(input.size(2), input.scalar_type()));
    std::vector<at::Tensor> hy_layers, cy_layers;
    hy_layers.reserve(num_layers);
    cy_layers.reserve(num_layers);
    at::Tensor last_y; // the top layer's narrowed output -- what the caller gets back

    /* aten's apply_layer_stack, one layer at a time: the previous layer's outputs become the next
     * layer's inputs, so layer 0 consumes input_size and every later layer consumes hidden_size.
     * No inter-layer dropout -- refused above. */
    for (int64_t l = 0; l < num_layers; ++l) {
        const int64_t ip = layer_input.size(2);
        auto w = FuseWeights(params[l * kParamsPerLayer], params[l * kParamsPerLayer + 1], ip, hp);
        auto b = FuseBias(params[l * kParamsPerLayer + 2], params[l * kParamsPerLayer + 3], hp);
        auto h0 = PadTail(hx[0].select(0, l), hp);
        auto c0 = PadTail(hx[1].select(0, l), hp);
        auto out = RunOneLayer(layer_input, w, b, h0, c0, params[l * kParamsPerLayer].size(1),
                               params[l * kParamsPerLayer + 1].size(1));
        /* THE NEXT LAYER CONSUMES THE fp32 h; THE CALLER GETS THE NARROWED y. Both hold the same
         * numbers. The inter-layer tensor is internal to the stack and the reference evaluates the
         * whole stack at one width, so narrowing it would be an approximation error the reference
         * does not make -- but `output` is the caller's own tensor and follows the caller's width. */
        layer_input = out.h;
        last_y = out.y;
        hy_layers.push_back(out.y.select(0, out.y.size(0) - 1).slice(1, 0, H).contiguous());
        // c_n is a result and follows the caller's width; out.c is the saved copy and is fp32.
        cy_layers.push_back(
            out.c.select(0, out.c.size(0) - 1).slice(1, 0, H).to(out.y.scalar_type()).contiguous());
    }

    auto y = last_y.slice(2, 0, H);
    auto output = batch_first ? y.transpose(0, 1).contiguous() : y.contiguous();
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

        const int64_t H = h0_all.size(2);
        /* THE SAME DTYPE-AWARE RULE AS lstm_npu, and it has to be: this is the Autograd-key
         * forward, so it is what a narrow-dtype call reaches whenever grad mode is on -- which is
         * the ordinary case for a harness that never calls backward. Padding with the fp32 rule
         * here sent input_size 33 to 40 instead of 48 at fp16, and tiling then refused it for not
         * being a multiple of 16. At fp32 both expressions give the same number, so the fp32 path
         * is unchanged.
         *
         * The BACKWARD is still fp32 only, enforced in CheckTestkitScope by `grad_reachable`: a
         * narrow call only gets here when no input requires grad, so the gradients this forward
         * saves for can never be asked of it. */
        const auto dt_ = input.scalar_type();
        const int64_t hp = AlignHidden(H, dt_, num_layers);
        const int64_t input_size = input.size(2);

        /* The whole stack, and everything handed to the backward, is kept at the padded widths.
         * Slicing the archives back down here would only mean padding them again on the way in. */
        auto layer_input = PadTail(batch_first ? input.transpose(0, 1) : input,
                                   PaddedInputWidth(input_size, dt_));
        std::vector<at::Tensor> saved, hy_layers, cy_layers;
        at::Tensor last_y; // the top layer's narrowed output
        saved.reserve(static_cast<size_t>(num_layers) * kSavedPerLayer);

        for (int64_t l = 0; l < num_layers; ++l) {
            const int64_t ip = layer_input.size(2);
            auto w = FuseWeights(hx_and_params[2 + l * kParamsPerLayer],
                                 hx_and_params[3 + l * kParamsPerLayer], ip, hp);
            auto b = FuseBias(hx_and_params[4 + l * kParamsPerLayer],
                              hx_and_params[5 + l * kParamsPerLayer], hp);
            auto h0 = PadTail(h0_all.select(0, l), hp);
            auto c0 = PadTail(c0_all.select(0, l), hp);
            auto out = RunOneLayer(layer_input, w, b, h0, c0,
                                   hx_and_params[2 + l * kParamsPerLayer].size(1),
                                   hx_and_params[3 + l * kParamsPerLayer].size(1));

            /* Everything the backward reads. `out.h` rather than `out.y`: the two hold the same
             * quantity, and the backward needs the fp32 one. */
            saved.insert(saved.end(), {layer_input, w, h0, c0, out.h, out.c, out.i, out.j, out.f, out.o,
                                       out.tanhc});

            /* THE NEXT LAYER CONSUMES THE fp32 h, NOT THE NARROWED y. Both hold the same numbers;
              * the inter-layer tensor is internal to the stack and the reference evaluates the
              * whole stack at one width, so narrowing here would be an approximation error the
              * reference does not make. Measured at T=3 B=5 I=33 H=17 float16, two layers: mare on
              * the upper layer's dw_ih is 26.7 when this narrows and 0.97 when it does not. */
            layer_input = out.h;
            last_y = out.y; // the caller's `output` is the narrowed one
            hy_layers.push_back(out.y.select(0, out.y.size(0) - 1).slice(1, 0, H).contiguous());
            /* c_n is a result and follows the caller's width; out.c is the saved copy and is fp32. */
            cy_layers.push_back(
                out.c.select(0, out.c.size(0) - 1).slice(1, 0, H).to(out.y.scalar_type()).contiguous());
        }

        ctx->save_for_backward(saved);
        ctx->saved_data["num_layers"] = num_layers;
        ctx->saved_data["batch_first"] = batch_first;
        ctx->saved_data["hidden"] = H;
        ctx->saved_data["input_size"] = input_size;

        auto y = last_y.slice(2, 0, H);
        auto output = batch_first ? y.transpose(0, 1).contiguous() : y.contiguous();
        return {output, at::stack(hy_layers, 0), at::stack(cy_layers, 0)};
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext *ctx,
                                                   torch::autograd::variable_list grad_outputs)
    {
        at::AutoDispatchBelowADInplaceOrView guard;

        const auto saved = ctx->get_saved_variables();
        const int64_t L = ctx->saved_data["num_layers"].toInt();
        const bool batch_first = ctx->saved_data["batch_first"].toBool();
        const int64_t H = ctx->saved_data["hidden"].toInt();
        const int64_t input_size = ctx->saved_data["input_size"].toInt();
        /* Derived from the saved tensors rather than hard-coded to kC0, so that forward and
         * backward cannot pad to different widths. Reachable only at fp32 today (see
         * `grad_reachable`), where this equals AlignTo(H, kC0). */
        const auto dt_ = saved[0].scalar_type();
        const int64_t hp = AlignHidden(H, dt_, L);

        auto grad_out = grad_outputs[0];
        auto grad_hy = grad_outputs[1];
        auto grad_cy = grad_outputs[2];

        /* aten hands an undefined tensor when an output was not used. Zeros carry the same meaning
         * and the kernel has no "absent" encoding. The incoming gradients are at the caller's
         * logical widths and have to be widened to match the archives, which were kept padded. */
        const at::Tensor &x0 = saved[0];
        auto zeros_like_y = [&](const at::Tensor &like) { return at::zeros_like(like); };
        if (!grad_out.defined()) {
            grad_out = at::zeros({saved[4].size(0), saved[4].size(1), saved[4].size(2)}, x0.options());
        } else {
            grad_out = PadTail(batch_first ? grad_out.transpose(0, 1) : grad_out, hp);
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

            at::Tensor dh = grad_hy.defined() ? PadTail(grad_hy.select(0, l), hp) : zeros_like_y(h0);
            at::Tensor dc = grad_cy.defined() ? PadTail(grad_cy.select(0, l), hp) : zeros_like_y(c0);

            auto g = RunOneLayerBackward(x, w, h0, c0, h, c, dy, dh, dc, gi, gj, gf, go, gt);

            const int64_t ip = x.size(2);            // padded input width of this layer
            const int64_t I = (l == 0) ? input_size : H; // what the caller's weight is shaped by
            /* dw is [ip + hp, 4hp] laid out like w. PyTorch wants the two halves back apart,
             * untransposed and at the caller's widths: rows past I (or past ip + H) and columns past
             * H inside each gate block are the padding's own gradient and are dropped. b_ih and
             * b_hh both get db: the operator was handed their sum, and d(b_ih + b_hh)/d(b_ih) ==
             * d(.)/d(b_hh) == 1. */
            auto dw_ih = NarrowGates(g.dw.slice(0, 0, I), H, hp);       // [I, 4H]
            auto dw_hh = NarrowGates(g.dw.slice(0, ip, ip + H), H, hp); // [H, 4H]
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 0] = dw_ih.t().contiguous();
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 1] = dw_hh.t().contiguous();
            auto db = NarrowGates(g.db, H, hp);
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 2] = db;
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 3] = db;

            dh0[static_cast<size_t>(l)] = g.dh_prev.slice(1, 0, H).contiguous();
            dc0[static_cast<size_t>(l)] = g.dc_prev.slice(1, 0, H).contiguous();
            /* This layer's input gradient is the layer below's output gradient, and no re-padding
             * happens on the way: layer l's padded input width IS layer l-1's padded hidden width. */
            dy = g.dx;
        }

        /* The bottom layer's dx is the only one the caller sees, and it is the only place the
         * chain narrows -- every dy above it stayed fp32. */
        auto dx = dy.slice(2, 0, input_size).to(x0.scalar_type());
        auto grad_input = batch_first ? dx.transpose(0, 1).contiguous() : dx.contiguous();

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

    /* WHETHER A BACKWARD CAN HAPPEN IS A PROPERTY OF THE TENSORS, NOT OF WHICH ENTRY POINT RAN.
     *
     * This is the Autograd-key registration, so it is what a plain call reaches whenever the caller
     * is not inside inference_mode -- including a harness that only ever compares forward outputs.
     * Refusing the narrow dtypes here unconditionally turned every fp16 and bf16 forward case into
     * an error, which is what the first TTK run reported: 13 of 20 cases failed on a backward that
     * was never going to run.
     *
     * The precise condition is the one autograd itself uses: a graph is built, and backward is
     * therefore reachable, only if grad mode is on AND some input requires grad. When neither
     * holds, LstmFunction::apply still runs but its backward is unreachable, so the narrow dtypes
     * are as safe here as they are in lstm_npu. */
    const bool grad_reachable =
        at::GradMode::is_enabled() &&
        (input.requires_grad() ||
         std::any_of(hx.begin(), hx.end(), [](const at::Tensor &t) { return t.requires_grad(); }) ||
         std::any_of(params.begin(), params.end(), [](const at::Tensor &t) { return t.requires_grad(); }));

    CheckTestkitScope(input, /*needs_backward=*/grad_reachable, has_biases, dropout, bidirectional);
    CheckShapeContract(input, hx, params, num_layers, batch_first);

    /* Before the autograd node, not inside it: with no rows or no hidden units there is no kernel
     * to differentiate, and LstmFunction would have to carry a saved-tensor set for a graph whose
     * every gradient is empty. */
    {
        const int64_t B = batch_first ? input.size(0) : input.size(1);
        const int64_t H = hx[0].size(2);
        if (IsEmptyResult(B, H)) {
            return EmptyResult(input, num_layers, B, H, batch_first);
        }
    }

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
#ifdef NPU_VF_FORWARD_ACLNN
    m.impl("lstm", LstmAclnn);
#else
    m.impl("lstm", lstm_npu);
#endif
}

TORCH_LIBRARY_IMPL(npu_vf_testkits, AutogradPrivateUse1, m)
{
#ifdef NPU_VF_FORWARD_ACLNN
    m.impl("lstm", LstmAclnn);
#else
    m.impl("lstm", lstm_autograd);
#endif
}

} // namespace npu_vf_testkits
