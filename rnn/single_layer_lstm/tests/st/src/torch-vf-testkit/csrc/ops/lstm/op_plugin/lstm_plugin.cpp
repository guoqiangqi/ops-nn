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

#include <cstdlib>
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

int64_t InputC0(c10::ScalarType t)
{
    return kC0Bytes / WidthOf(t);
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

/* ------------------------------------------------------------------------------------------------
 * THE INPUT'S PADDED WIDTH, INCLUDING THE ONE CASE WHERE PADDING HAS TO INVENT A COLUMN.
 *
 * input_size == 0 is a legal call with a NON-empty answer: output is still [T, B, H], and the
 * recurrence runs on h0, c0, w_hh and the two biases alone with the input projection identically
 * zero. The kernel cannot be handed input_size = 0 -- PlanLstmTiling refuses it at
 * lstm_tiling.cpp:27-29, and rightly, because there is no fractal to load -- so the wrapper widens
 * the empty input to ONE fractal of zeros. What the cube then computes is x * W with x == 0, which
 * is the zero the caller asked for exactly, not an approximation of it.
 *
 * WRITTEN AS AN EXPLICIT PaddingEnabled() TEST, NOT AS max(c0, AlignTo(n, c0)). AlignTo is the
 * IDENTITY when padding is off (lstm_plugin.cpp:93-96), so `max(c0, AlignTo(0, c0))` would raise 0
 * to c0 in BOTH modes, and NPU_VF_TESTKITS_NO_PAD=1 would quietly start computing the very rows it
 * exists to refuse. The no-pad mode is the counter-proof that this wrapper is not rounding shapes
 * the operator ought to turn down; a helper that works around it is worse than no helper at all.
 * ---------------------------------------------------------------------------------------------- */
int64_t AlignInput(int64_t n, int64_t c0)
{
    if (n == 0) {
        return PaddingEnabled() ? c0 : 0; // 0 goes on to the tiling, which refuses it
    }
    return AlignTo(n, c0);
}

/* Widen the last axis with zeros. */
at::Tensor PadTail(const at::Tensor &t, int64_t width)
{
    const int64_t have = t.size(t.dim() - 1);
    return have == width ? t.contiguous() : at::constant_pad_nd(t, {0, width - have}).contiguous();
}

/* 4 * from -> 4 * to along `d`, keeping the first `to` entries of each gate block -- the inverse of
 * how a padded weight and bias are laid out, and the shape every gate-wise gradient comes in.
 *
 * THE AXIS IS A PARAMETER BECAUSE THE TWO WEIGHT LAYOUTS DISAGREE ABOUT IT. The forward's fused
 * weight is [I + H, 4H], so its gate blocks are COLUMNS; the backward's is [4H, I + H], so its gate
 * blocks are ROWS. db is 1-D and the axis is 0 either way. */
at::Tensor NarrowGates(const at::Tensor &t, int64_t to, int64_t from, int64_t d)
{
    if (to == from) {
        return t;
    }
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

/* ------------------------------------------------------------------------------------------------
 * THE BACKWARD READS THE FUSED WEIGHT IN THE OTHER LAYOUT, AND IT IS A TRANSPOSE, NOT A RESHAPE.
 *
 * SingleLayerLstm takes w as [I + H, 4H] -- that is what FuseWeights above builds and what the
 * forward tiling validates. SingleLayerLstmGrad takes the SAME matrix transposed, [4H, I + H]:
 * single_layer_lstm_grad_regbase_small.h:116-118 sets gates_ = 4H and cols_ = I + H, :203-207 reads
 * w[:, I:I+H] as `blockCount = gates_` rows of `srcStride = inputSize_` pitch, and :344 addresses
 * gate `slot` at row offset slot * H. Gate blocks are ROWS here and COLUMNS there.
 *
 * Handing the forward's tensor straight to the backward is what this file used to do, and it is the
 * worst possible bug shape: the two layouts have the same element count and the same last address,
 * so the kernel reads `W.reshape(4H, I + H)` instead of `W.t()`, computes gradients off a permuted
 * weight, and NEVER faults. Note that I == 3H is not an exception -- the reshape is the identity
 * view then, so the kernel gets W itself where it wanted W^T.
 *
 * The transpose is materialised rather than elided by fusing it into FuseWeights, because the
 * forward needs its own layout unchanged and is verified against it.
 * ---------------------------------------------------------------------------------------------- */
at::Tensor TransposeWeightsForBackward(const at::Tensor &w_fwd)
{
    return w_fwd.t().contiguous(); // [ip + hp, 4hp] -> [4hp, ip + hp]
}

/* b_ih + b_hh, widened per gate block. The operator is handed the sum: it has one bias row.
 *
 * AND IT IS FP32 WHATEVER THE CALLER'S DTYPE IS. `b` is the one input whose dtype does not follow
 * x: it reaches the cube through the bias table, which takes fp32 and nothing else.
 *
 * CONVERT FIRST, THEN ADD. `(b_ih + b_hh).to(kFloat)` rounds the sum at the CALLER's width before
 * the kernel ever sees it, and the operator then treats that rounded value as exact. Both addends
 * are exact in fp32 and so is their sum, so converting first loses nothing; adding first costs up
 * to half a narrow ulp, and the float64 reference adds in float64, so that lands on the output as a
 * whole ulp.
 *
 * It is worth far more than it looks. Under a third-party leg fixed at fp32 -- which is what
 * spec.yaml:310-311 asks for -- the ratio's denominator clamps to the row dtype's own ulp, so
 * `mare` stops meaning "how do we compare to the competitor" and starts meaning "how many ulp are
 * we off". Measured on the first 50 rows with that leg: 23 of 32 fp16/bf16 rows fail, at 2 to 95
 * ulp, while the same rows pass comfortably against a leg run at the row's own width because that
 * leg carries the same handicap. An earlier revision of this comment defended the old order on the
 * grounds that it "matches what the framework path does". It does match it; the framework path is
 * wrong too, and saying so here is what stops the next reader from restoring it. */
at::Tensor FuseBias(const at::Tensor &b_ih, const at::Tensor &b_hh, int64_t hp)
{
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
    at::Tensor y;     // [T, B, H]  == h for every step
    at::Tensor c;     // [T, B, H]
    at::Tensor i, j, f, o, tanhc;
};

/* The operator is built once per element width, so the launcher is chosen by dtype rather than
 * passed one. Returning nullptr rather than falling back to fp32: a testkit that quietly ran the
 * wrong binary would report green for a dtype it never exercised. */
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

/* One FullLayer: one layer, one direction, the whole time axis, one kernel launch. */
LayerForward RunOneLayer(const at::Tensor &x, const at::Tensor &w, const at::Tensor &b, const at::Tensor &h0,
                         const at::Tensor &c0)
{
    const int64_t T = x.size(0);
    const int64_t B = x.size(1);
    const int64_t I = x.size(2);
    const int64_t H = h0.size(1);

    const auto dt = x.scalar_type();
    auto *launch = LaunchFor(dt);
    TORCH_CHECK(launch != nullptr, "npu_vf_testkits.lstm: no kernel for ", dt);
    TORCH_CHECK(w.scalar_type() == dt && h0.scalar_type() == dt && c0.scalar_type() == dt,
                "npu_vf_testkits.lstm: w / init_h / init_c must match x's dtype");
    /* The bias is the exception, and it is checked rather than converted here: converting at the
     * launch site would hide a caller that forgot, and FuseBias is where the conversion belongs. */
    TORCH_CHECK(b.scalar_type() == at::kFloat, "npu_vf_testkits.lstm: b must be fp32, got ", b.scalar_type());

    auto plan = PlanLstmTiling(static_cast<uint32_t>(T), static_cast<uint32_t>(B), static_cast<uint32_t>(I),
                               static_cast<uint32_t>(H), /*seq_len_max=*/0,
                               static_cast<uint32_t>(WidthOf(dt)));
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
    auto y = r.y, c = r.c, gi = r.i, gj = r.j, gf = r.f, go = r.o, gt = r.tanhc;

    auto call = [=]() -> int {
        launch(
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
    at::Tensor dw;      // [4H, I + H] -- the BACKWARD's layout, transposed from the forward's
    at::Tensor db;      // [4H]
    at::Tensor dx;      // [T, B, I]
    at::Tensor dh_prev; // [B, H]
    at::Tensor dc_prev; // [B, H]
};

/* The backward kernel is built once per element width too, so its launcher is chosen by dtype
 * exactly as the forward's is -- and getting this one wrong is worse. The forward's three entry
 * points differ in which binary they invoke; the backward's differ in HOW THE KERNEL TYPES EVERY
 * POINTER IT IS GIVEN (single_layer_lstm_grad_regbase_small.h:132-149 casts all nineteen GM
 * arguments to `__gm__ T*`). Hand fp16 buffers to the fp32 instantiation and nothing refuses: it
 * reads pairs of halves as floats and writes gradients that are wrong without being detectably so.
 *
 * nullptr rather than a fp32 fallback, same rule as LaunchFor above. */
using LstmGradLaunchFn = void (*)(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                                  GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR,
                                  GM_ADDR, GM_ADDR, uint32_t, void *);

LstmGradLaunchFn LstmGradLaunchFor(c10::ScalarType t)
{
    switch (t) {
        case at::kFloat:
            return &launch_single_layer_lstm_grad_fp32;
        case at::kHalf:
            return &launch_single_layer_lstm_grad_fp16;
        case at::kBFloat16:
            return &launch_single_layer_lstm_grad_bf16;
        default:
            return nullptr;
    }
}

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

    /* Dtype first, and the three tensors that carry it are checked against each other before
     * anything is sized from it. Everything below -- which launcher runs, how much UB the plan
     * claims, what dtype the five outputs are allocated at -- follows x.
     *
     * The gate archives (i/j/f/o/tanhc), h, c and the incoming dy/dh/dc come from this file's own
     * forward and are at x's dtype by construction, so they are not re-checked here. */
    const auto dt = x.scalar_type();
    auto *launch = LstmGradLaunchFor(dt);
    TORCH_CHECK(launch != nullptr, "npu_vf_testkits.lstm backward: no kernel for ", dt);
    TORCH_CHECK(w.scalar_type() == dt && h0.scalar_type() == dt && c0.scalar_type() == dt,
                "npu_vf_testkits.lstm backward: w / init_h / init_c must match x's dtype");

    auto plan = PlanLstmGradTiling(T, B, I, H, /*has_bias=*/true, WidthOf(dt));
    TORCH_CHECK(plan.ok, "npu_vf_testkits.lstm backward: ", plan.why);

    /* The one thing this function cannot check for itself is the one that was wrong: w's layout.
     * [4H, I + H] and [I + H, 4H] hold the same number of elements, so a size check on the total
     * would pass either way -- assert the extents. */
    TORCH_CHECK(w.dim() == 2 && w.size(0) == kGates * H && w.size(1) == I + H,
                "npu_vf_testkits.lstm backward: w must be [", kGates * H, ", ", I + H,
                "] (gate blocks are ROWS here, unlike the forward), got ", w.sizes());

    /* zeros, not empty. dw and db are accumulated across time steps and across the cores that own
     * different column chunks, so whatever was in the buffer would be added to the answer. dx is
     * written per chunk and dh_prev / dc_prev only on the last step; zeroing all five costs one
     * memset and removes a whole class of "it was right yesterday" bug. */
    const auto opts = x.options();
    LayerBackward r;
    r.dw = at::zeros({4 * H, I + H}, opts); // StoreDwChunk / StoreDwChunkTail write 4H rows of pitch I+H
    r.db = at::zeros({4 * H}, opts);
    r.dx = at::zeros({T, B, I}, opts);
    r.dh_prev = at::zeros({B, H}, opts);
    r.dc_prev = at::zeros({B, H}, opts);

    auto tiling = StructToDevice(plan.data, x);
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    const uint32_t block_dim = plan.block_dim;
    auto dw = r.dw, db = r.db, dx = r.dx, dhp = r.dh_prev, dcp = r.dc_prev;

    auto call = [=]() -> int {
        launch((GM_ADDR)x.data_ptr(), (GM_ADDR)w.data_ptr(), (GM_ADDR)h0.data_ptr(), (GM_ADDR)c0.data_ptr(),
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
    /* ONLY THE TIME AXIS IS STILL REQUIRED TO BE POSITIVE, and the other two left for a reason.
     *
     * B == 0, I == 0 and H == 0 are legal calls that torch computes, and the requirement already
     * settled where they belong: spec.yaml:214-215 says the main table's 36 empty-tensor rows are
     * "仅针对VF接口，非本单层内核范围扩展" -- this wrapper's job, not the kernel's. So this file
     * answers them itself instead of refusing them; see the degenerate branches in lstm_npu and
     * LstmFunction::forward, and AlignInput for the I == 0 one.
     *
     * T == 0 is NOT in that set: torch refuses it too, with "Expected sequence length to be larger
     * than 0 in RNN" (measured on the CPU leg of both empty_sequence reject rows), so it stays a
     * shape-contract failure and keeps its two reject rows. The wording here mirrors aten's.
     *
     * The axis has to be picked now that only one of the two is checked: T is size(0) normally and
     * size(1) under batch_first. The old form tested both extents at once and therefore also caught
     * B == 0 -- by accident, not by design. */
    const int64_t seq = batch_first ? input.size(1) : input.size(0);
    TORCH_CHECK(seq > 0, "npu_vf_testkits.lstm: sequence length must be larger than 0, got input ",
                input.sizes(), batch_first ? " with batch_first" : "");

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
    /* hidden_size is no longer required to be positive either -- H == 0 is answered, not refused.
     * The agreement between h0 and c0 still is: a c0 that disagrees with h0 is malformed at any
     * width, H == 0 included, and vf_invalid__cell_hidden_width is that row. */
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
void CheckTestkitScope(const at::Tensor &input, bool has_biases, double dropout, bool bidirectional)
{
    /* THE FORWARD AND THE BACKWARD NOW SUPPORT THE SAME SET, and they did not always.
     *
     * This check used to read `!needs_backward || dt == at::kFloat`, and the reason was never that
     * the backward computes fp32-only arithmetic -- LstmGradRegbaseSmall is a template and does all
     * of its arithmetic in fp32 registers at every width, loading and storing through LoadF32 /
     * StoreF32. The reason was that op_kernel/ built ONE instantiation of it, `<float>`, and the
     * kernel types every GM pointer it holds as T. So the narrow dtypes had to be refused here or
     * they would have been reinterpreted there, silently.
     *
     * What replaced it: three grad translation units (op_kernel/lstm_grad_launch_{fp32,fp16,bf16})
     * and a dispatch, LstmGradLaunchFor, which returns nullptr rather than defaulting. The gate is
     * the same shape as the forward's because there is nothing left to distinguish them.
     *
     * WHAT THIS DOES NOT PROMISE. Passing this check is not a promise that the row will run --
     * path S's window is much tighter than the forward's, and PlanLstmGradTiling still turns down
     * H > 64 and anything whose UB layout does not fit. Of the backward case table's 333 narrow
     * rows, 119 land inside that window once the budget is costed at the true element width; the
     * rest get a shaped refusal from the tiling rather than a dtype refusal from here, which is the
     * distinction the two-function taxonomy above exists to keep.
     *
     * 119 IS THE SHAPE-SIDE MEASURED FIGURE AND IT IS THE ONE TO QUOTE FOR REACH. Its partition of
     * the 333 (130 turned down by H > 64, 76 by the UB budget, 8 degenerate) and its +/- 2 are in
     * op_host/lstm_grad_tiling.h, above PlanLstmGradTiling, along with why the accuracy-side
     * figures quoted for this change are not the same measurement. */
    const auto dt = input.scalar_type();
    const bool dtype_ok = (dt == at::kFloat || dt == at::kHalf || dt == at::kBFloat16);
    TORCH_CHECK(dtype_ok, "npu_vf_testkits.lstm: ", dt,
                " is legal for lstm.input; this operator implements fp32, fp16 and bf16");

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

/* ------------------------------------------------------------------------------------------------
 * B == 0 AND H == 0: THE ANSWER IS THREE CORRECTLY SHAPED EMPTY TENSORS, AND NOTHING ELSE.
 *
 * Neither a refusal nor a kernel launch. Both zeros sit in every output extent at once -- output is
 * [T, B, H] (or [B, T, H] under batch_first) and h_n / c_n are [num_layers, B, H] -- so whichever of
 * the two is zero, all three returns are empty, and that is precisely what torch returns. There is
 * no recurrence left to run either way: B == 0 leaves no row to run it on, H == 0 no state to carry.
 *
 * NOT the same thing as the I == 0 case above it, and the two must not be merged: input_size == 0
 * has a NON-empty answer and does reach the kernel, widened.
 *
 * Called AFTER CheckShapeContract, not instead of it. A malformed call does not stop being
 * malformed because one of its extents is zero -- vf_invalid__empty_input_weight and its four
 * siblings are exactly rows whose weights are empty and whose shapes still disagree, and they are
 * still refused before this branch can answer them.
 *
 * zeros rather than empty: the case table judges these rows on shape, dtype and numel and says in
 * as many words that an empty output is not to be divided through ("空输出不做 max/mean/L2 除法"),
 * so this is not about the values -- there are none. It is about never handing back a buffer this
 * file did not write.
 * ---------------------------------------------------------------------------------------------- */
std::tuple<at::Tensor, at::Tensor, at::Tensor> DegenerateOutputs(const at::Tensor &input, int64_t batch,
                                                                 int64_t hidden, int64_t num_layers,
                                                                 bool batch_first)
{
    const int64_t seq = batch_first ? input.size(1) : input.size(0);
    const auto opts = input.options();
    auto output = batch_first ? at::zeros({batch, seq, hidden}, opts)
                              : at::zeros({seq, batch, hidden}, opts);
    return {output, at::zeros({num_layers, batch, hidden}, opts),
            at::zeros({num_layers, batch, hidden}, opts)};
}

} // namespace

/* ------------------------------------------------------------------------------------------------
 * Plain forward. Registered on PrivateUse1.
 *
 * PRIVATEUSE1 IS NOT REACHED BY A CALL THAT MERELY NEVER ASKS FOR GRADIENTS. AutogradPrivateUse1
 * sits above it and wins whenever it is in the dispatch set, which is always except under
 * InferenceMode; `requires_grad` does not enter into it. So there are exactly two ways in:
 * inference_mode, or lstm_autograd forwarding here once it has established that no gradient was
 * asked for. Why it must FORWARD rather than fall through is written at that call site.
 * ---------------------------------------------------------------------------------------------- */
std::tuple<at::Tensor, at::Tensor, at::Tensor> lstm_npu(const at::Tensor &input, at::TensorList hx,
                                                        at::TensorList params, bool has_biases,
                                                        int64_t num_layers, double dropout, bool train,
                                                        bool bidirectional, bool batch_first)
{
    const c10::OptionalDeviceGuard guard(input.device());
    CheckTestkitScope(input, has_biases, dropout, bidirectional);
    CheckShapeContract(input, hx, params, num_layers, batch_first);

    const int64_t H = hx[0].size(2);
    const int64_t B = batch_first ? input.size(0) : input.size(1);
    if (B == 0 || H == 0) {
        return DegenerateOutputs(input, B, H, num_layers, batch_first);
    }
    const int64_t hp = AlignHidden(H, input.scalar_type(), num_layers);

    /* Everything below runs at the padded widths. Note what does NOT happen between layers: layer
     * l+1's input size is layer l's hidden size, so its padded input size is the same hp the
     * previous layer already produced. The stack is padded once, at the bottom, and unpadded once,
     * at the top. */
    auto layer_input = PadTail(batch_first ? input.transpose(0, 1) : input,
                              AlignInput(input.size(2), InputC0(input.scalar_type())));
    std::vector<at::Tensor> hy_layers, cy_layers;
    hy_layers.reserve(num_layers);
    cy_layers.reserve(num_layers);

    /* aten's apply_layer_stack, one layer at a time: the previous layer's outputs become the next
     * layer's inputs, so layer 0 consumes input_size and every later layer consumes hidden_size.
     * No inter-layer dropout -- refused above. */
    for (int64_t l = 0; l < num_layers; ++l) {
        const int64_t ip = layer_input.size(2);
        auto w = FuseWeights(params[l * kParamsPerLayer], params[l * kParamsPerLayer + 1], ip, hp);
        auto b = FuseBias(params[l * kParamsPerLayer + 2], params[l * kParamsPerLayer + 3], hp);
        auto h0 = PadTail(hx[0].select(0, l), hp);
        auto c0 = PadTail(hx[1].select(0, l), hp);
        auto out = RunOneLayer(layer_input, w, b, h0, c0);
        layer_input = out.y;
        hy_layers.push_back(out.y.select(0, out.y.size(0) - 1).slice(1, 0, H).contiguous());
        cy_layers.push_back(out.c.select(0, out.c.size(0) - 1).slice(1, 0, H).contiguous());
    }

    auto y = layer_input.slice(2, 0, H);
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
        /* THE SAME TWO PADDING RULES AS lstm_npu, NOT A SIMPLER PAIR. This used to be
         * AlignTo(H, kC0) with AlignInput(.., kC0) below, justified by "this path is fp32 only" --
         * true while the backward's launcher built one width, and false the moment it built three.
         *
         * Both halves matter and they fail differently. input_size's fractal is 32 BYTES, so it is
         * 16 elements at fp16 / bf16, and PlanLstmTiling refuses anything else
         * (op_host/lstm_tiling.cpp:41-47): padding to 8 would have the FORWARD turn the row down
         * before the backward was ever consulted -- 205 of the backward case table's 333 narrow
         * rows, measured. hidden_size's fractal stays 8 at every dtype, except that in a multi-layer
         * stack this width becomes the next layer's input_size and must satisfy the other rule too,
         * which is the whole of what AlignHidden encodes.
         *
         * hp is ARCHIVED rather than recomputed in backward(). It has to match the width the saved
         * tensors were actually padded to, and AlignHidden is not a pure function of its arguments:
         * it consults NPU_VF_TESTKITS_NO_PAD on every call, deliberately, so that flipping the
         * switch takes effect immediately. Flipping it between a forward and its backward would
         * otherwise slice archives at a width nothing wrote. */
        const auto dt = input.scalar_type();
        const int64_t hp = AlignHidden(H, dt, num_layers);
        const int64_t input_size = input.size(2);

        /* ------------------------------------------------------------------------------------
         * B == 0 / H == 0 HAVE TO BE ANSWERED HERE TOO, AND HERE RATHER THAN IN lstm_autograd.
         *
         * Returning early from lstm_autograd -- before LstmFunction::apply -- would hand the
         * caller three tensors with no grad_fn, and npu_vf_testkits.lstm_train's
         * `torch.autograd.grad(outs, leaves, ...)` (__init__.py) then raises "one of the
         * differentiated Tensors appears to not have been used in the graph": the backward rows
         * of these two families would report as a rejection instead of as an answer. Inside the
         * Function the node is built, its edges reach every leaf, and this class's own backward
         * supplies the gradients.
         *
         * And every one of those gradients is exactly zero, not approximately: with B == 0 or
         * H == 0 all three outputs are empty, so any loss built from them is a constant in every
         * input. The case table asks for the same thing in words -- "非空参数梯度应为零" for the
         * B == 0 family, "非空dx应为零" for H == 0.
         *
         * What is saved is the argument list itself, in the order backward must return it:
         * input, h0, c0, p0 .. p_{4L-1}. That is the only thing the degenerate backward needs,
         * because zeros_like is all it does with them. ------------------------------------- */
        const int64_t B = batch_first ? input.size(0) : input.size(1);
        ctx->saved_data["degenerate"] = (B == 0 || H == 0);
        if (B == 0 || H == 0) {
            std::vector<at::Tensor> args;
            args.reserve(1 + hx_and_params.size());
            args.push_back(input);
            for (const auto &t : hx_and_params) {
                args.push_back(t);
            }
            ctx->save_for_backward(args);
            auto degenerate = DegenerateOutputs(input, B, H, num_layers, batch_first);
            return {std::get<0>(degenerate), std::get<1>(degenerate), std::get<2>(degenerate)};
        }

        /* The whole stack, and everything handed to the backward, is kept at the padded widths.
         * Slicing the archives back down here would only mean padding them again on the way in. */
        auto layer_input = PadTail(batch_first ? input.transpose(0, 1) : input, AlignInput(input_size, InputC0(dt)));
        std::vector<at::Tensor> saved, hy_layers, cy_layers;
        saved.reserve(static_cast<size_t>(num_layers) * kSavedPerLayer);

        for (int64_t l = 0; l < num_layers; ++l) {
            const int64_t ip = layer_input.size(2);
            auto w = FuseWeights(hx_and_params[2 + l * kParamsPerLayer],
                                 hx_and_params[3 + l * kParamsPerLayer], ip, hp);
            auto b = FuseBias(hx_and_params[4 + l * kParamsPerLayer],
                              hx_and_params[5 + l * kParamsPerLayer], hp);
            auto h0 = PadTail(h0_all.select(0, l), hp);
            auto c0 = PadTail(c0_all.select(0, l), hp);
            auto out = RunOneLayer(layer_input, w, b, h0, c0);

            /* Everything the backward reads. h is out.y -- the kernel writes y and output_h from the
             * same buffer, so there is nothing else to keep. */
            saved.insert(saved.end(), {layer_input, w, h0, c0, out.y, out.c, out.i, out.j, out.f, out.o,
                                       out.tanhc});

            layer_input = out.y;
            hy_layers.push_back(out.y.select(0, out.y.size(0) - 1).slice(1, 0, H).contiguous());
            cy_layers.push_back(out.c.select(0, out.c.size(0) - 1).slice(1, 0, H).contiguous());
        }

        ctx->save_for_backward(saved);
        ctx->saved_data["num_layers"] = num_layers;
        ctx->saved_data["batch_first"] = batch_first;
        ctx->saved_data["hidden"] = H;
        ctx->saved_data["input_size"] = input_size;
        ctx->saved_data["hp"] = hp; // the width the archives above were padded to -- see its comment

        auto y = layer_input.slice(2, 0, H);
        auto output = batch_first ? y.transpose(0, 1).contiguous() : y.contiguous();
        return {output, at::stack(hy_layers, 0), at::stack(cy_layers, 0)};
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext *ctx,
                                                   torch::autograd::variable_list grad_outputs)
    {
        at::AutoDispatchBelowADInplaceOrView guard;

        /* THE DEGENERATE FAMILIES SHORT-CIRCUIT BEFORE ANYTHING ELSE IS READ. forward returned
         * without running a single layer, so the archive holds the ARGUMENT LIST -- input, h0, c0,
         * p0 .. p_{4L-1}, already in the order this function must return -- and not the eleven
         * tensors per layer the loop below indexes. None of the other saved_data keys was set
         * either, which is why this test comes before them and reads only its own.
         *
         * zeros_like, one per saved argument: an empty output makes every loss a constant, so each
         * gradient is exactly zero at the caller's own shape and dtype. */
        if (ctx->saved_data["degenerate"].toBool()) {
            const auto args = ctx->get_saved_variables();
            torch::autograd::variable_list grads;
            grads.reserve(args.size() + 2);
            for (const auto &t : args) {
                grads.push_back(at::zeros_like(t));
            }
            grads.emplace_back(); // num_layers -- not a tensor, but it still occupies a slot
            grads.emplace_back(); // batch_first
            return grads;
        }

        const auto saved = ctx->get_saved_variables();
        const int64_t L = ctx->saved_data["num_layers"].toInt();
        const bool batch_first = ctx->saved_data["batch_first"].toBool();
        const int64_t H = ctx->saved_data["hidden"].toInt();
        const int64_t input_size = ctx->saved_data["input_size"].toInt();
        const int64_t hp = ctx->saved_data["hp"].toInt(); // what forward actually padded to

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

            /* w was saved in the FORWARD's layout, which is not the one this kernel reads. See
             * TransposeWeightsForBackward. Named, not inlined into the call: the launch holds the
             * pointer, so the buffer must outlive the expression. */
            auto w_grad = TransposeWeightsForBackward(w);
            auto g = RunOneLayerBackward(x, w_grad, h0, c0, h, c, dy, dh, dc, gi, gj, gf, go, gt);

            const int64_t ip = x.size(2);            // padded input width of this layer
            const int64_t I = (l == 0) ? input_size : H; // what the caller's weight is shaped by
            /* dw is [4hp, ip + hp] laid out like the w this kernel read: gate blocks are ROWS of hp
             * each, the input half is columns [0, ip) and the hidden half columns [ip, ip + hp).
             * That is already PyTorch's own orientation -- w_ih is [4H, I] -- so the two halves come
             * out with no transpose at all, only the padding dropped: rows past H inside each gate
             * block, and columns past I (or past ip + H), are the padding's own gradient.
             *
             * The same split on the shipping side is aclnn_lstm_backward.cpp:1270-1277, offset {0,0}
             * size {4H, I} and offset {0, I} size {4H, H}.
             *
             * b_ih and b_hh both get db: the operator was handed their sum, and
             * d(b_ih + b_hh)/d(b_ih) == d(.)/d(b_hh) == 1. */
            auto dw_ih = NarrowGates(g.dw.slice(1, 0, I), H, hp, /*d=*/0);       // [4H, I]
            auto dw_hh = NarrowGates(g.dw.slice(1, ip, ip + H), H, hp, /*d=*/0); // [4H, H]
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 0] = dw_ih.contiguous();
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 1] = dw_hh.contiguous();
            auto db = NarrowGates(g.db, H, hp, /*d=*/0);
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 2] = db;
            grad_params[static_cast<size_t>(l) * kParamsPerLayer + 3] = db;

            dh0[static_cast<size_t>(l)] = g.dh_prev.slice(1, 0, H).contiguous();
            dc0[static_cast<size_t>(l)] = g.dc_prev.slice(1, 0, H).contiguous();
            /* This layer's input gradient is the layer below's output gradient, and no re-padding
             * happens on the way: layer l's padded input width IS layer l-1's padded hidden width. */
            dy = g.dx;
        }

        auto dx = dy.slice(2, 0, input_size);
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

    /* A CALL THAT ASKS FOR NO GRADIENT IS A PLAIN FORWARD, AND IS ROUTED AS ONE.
     *
     * This kernel is reached for every call outside InferenceMode, whatever requires_grad says. The
     * reason this branch was written was a dtype one: it would otherwise impose the BACKWARD's dtype
     * rule on forward-only work, and fp16 / bf16 forwards -- which the operator implements and which
     * pass -- came back refused with "the backward here is fp32 only". 334 of the 500 forward cases
     * were lost to exactly that, measured.
     *
     * THAT REASON IS GONE AND THE BRANCH IS KEPT. CheckTestkitScope no longer asks whether a
     * gradient is coming, and LstmFunction::forward now pads by the same two rules lstm_npu does,
     * so falling through would no longer refuse anything extra -- it would merely be wasteful:
     * an autograd node nobody will call, and eleven archived tensors per layer held alive by
     * save_for_backward until the graph is dropped. */
    const bool wants_grad = [&] {
        if (!at::GradMode::is_enabled()) {
            return false;
        }
        if (input.requires_grad()) {
            return true;
        }
        for (const auto &t : hx) {
            if (t.requires_grad()) {
                return true;
            }
        }
        for (const auto &t : params) {
            if (t.requires_grad()) {
                return true;
            }
        }
        return false;
    }();
    if (!wants_grad) {
        return lstm_npu(input, hx, params, has_biases, num_layers, dropout, train, bidirectional,
                        batch_first);
    }

    CheckTestkitScope(input, has_biases, dropout, bidirectional);
    CheckShapeContract(input, hx, params, num_layers, batch_first);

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
