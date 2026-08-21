#ifndef INPLACE_APPLY_ADAM_WITH_AMSGRAD_GEIR_ADAPTER_H
#define INPLACE_APPLY_ADAM_WITH_AMSGRAD_GEIR_ADAPTER_H

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "operator_factory.h"
#include "support/geir_common.h"
#include "support/geir_manifest.h"

namespace geir_test::adapter {

// Operator-specific adaptation surface.  The runner, manifest loader and
// logging support are reused unchanged; only this file binds the operator
// contract (11 inputs / 4 in-place outputs / 1 attr) and the independent
// AMSGrad reference computation.
inline constexpr const char *kOpType = "InplaceApplyAdamWithAmsgrad";

inline constexpr size_t kNumInputs = 11;
inline constexpr size_t kNumOutputs = 4;

// Input names in proto.md order.
inline const std::vector<std::string> kInputNames = {
    "var", "m", "v", "vhat",
    "beta1_power", "beta2_power", "lr",
    "beta1", "beta2", "epsilon", "grad",
};

// Output names (in-place aliases of same-name inputs).
inline const std::vector<std::string> kOutputNames = {
    "var", "m", "v", "vhat",
};

// Indices of state-tensor inputs (share state shape).
inline constexpr std::array<size_t, 5> kStateSlots = {0, 1, 2, 3, 10};
// Indices of scalar-hyperparam inputs (share scalar shape).
inline constexpr std::array<size_t, 6> kScalarSlots = {4, 5, 6, 7, 8, 9};

struct Case {
    std::string id;
    DType dtype = DType::kF32;            // var/m/v/vhat/grad/scalars dtype
    DType grad_dtype = DType::kF32;       // grad dtype (differs on mismatch)
    std::vector<int64_t> state_shape;      // var/m/v/vhat shape
    std::vector<int64_t> grad_shape;       // grad shape (differs on mismatch)
    std::vector<int64_t> scalar_shape;     // scalar hyperparam shape ([] or [1])
    std::vector<int64_t> expected_shape;   // output shape (= state_shape)
    DType expected_dtype = DType::kF32;
    bool expect_reject = false;
};

// Typical AMSGrad hyperparameter values (deterministic, finite, non-extreme).
struct HyperParams {
    double beta1_power = 0.9;
    double beta2_power = 0.999;
    double lr = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
};

inline HyperParams DefaultHyperParams() { return {}; }

inline Case FromManifest(const ManifestCase &source)
{
    Case result;
    result.id = source.id;
    result.dtype = source.input0_dtype;
    result.grad_dtype = source.input1_dtype;
    result.state_shape = source.input0_shape;
    result.scalar_shape = source.input1_shape;
    result.expected_shape = source.expected_shape;
    result.expected_dtype = source.expected_dtype;
    result.expect_reject = source.expect_reject;

    const auto grad_it = source.fields.find("grad_shape");
    if (grad_it != source.fields.end()) {
        std::vector<int64_t> parsed;
        if (!ParseShape(grad_it->second, parsed)) {
            throw std::invalid_argument(
                "invalid grad_shape for case " + source.id);
        }
        result.grad_shape = parsed;
    } else {
        result.grad_shape = result.state_shape;
    }

    const auto precision = source.fields.find("precision");
    if (precision == source.fields.end() || precision->second == "-") {
        if (!source.expect_reject && source.mode != "dtype-callback") {
            throw std::invalid_argument(
                "accepted value case requires a precision standard");
        }
    } else if (precision->second != "float-community") {
        throw std::invalid_argument("unsupported precision standard: " +
                                    precision->second);
    }
    return result;
}

inline Case RouteCase()
{
    Case result;
    result.id = "route-target";
    result.state_shape = {2, 3};
    result.grad_shape = {2, 3};
    result.scalar_shape = {};
    result.expected_shape = {2, 3};
    return result;
}

inline ge::DataType RouteOutputDType() { return ge::DT_FLOAT; }

inline ge::DataType RejectOutputDType(const Case &test_case)
{
    return ToGeType(test_case.dtype);
}

inline std::vector<DType> InputDTypes(const Case &test_case)
{
    // 11 inputs: 10 share dtype, grad uses grad_dtype.
    std::vector<DType> dtypes(kNumInputs, test_case.dtype);
    dtypes[10] = test_case.grad_dtype;
    return dtypes;
}

inline std::vector<DType> ExpectedOutputDTypes(const Case &test_case)
{
    return std::vector<DType>(kNumOutputs, test_case.expected_dtype);
}

inline std::string DTypeSignature(const Case &test_case)
{
    return std::string(GeTypeName(ToGeType(test_case.dtype))) + "->" +
        GeTypeName(ToGeType(test_case.expected_dtype));
}

struct GraphBinding {
    ge::Operator node;
    std::string node_name;
};

inline GraphBinding BuildGraph(ge::Graph &graph, const Case &test_case,
                               bool dynamic_inputs,
                               ge::DataType output_decl_dtype)
{
    const std::string node_name = SafeNodeName(test_case.id);
    ge::Operator node =
        ge::OperatorFactory::CreateOperator(node_name.c_str(), kOpType);

    std::vector<ge::Operator> data_nodes;
    for (size_t i = 0; i < kNumInputs; ++i) {
        const bool is_state = std::find(kStateSlots.begin(),
                                        kStateSlots.end(), i) !=
            kStateSlots.end();
        const auto &shape = is_state
            ? (i == 10 ? test_case.grad_shape : test_case.state_shape)
            : test_case.scalar_shape;
        const DType dt = (i == 10) ? test_case.grad_dtype : test_case.dtype;
        const ge::TensorDesc desc =
            dynamic_inputs
            ? MakeUnknownRankDesc(ToGeType(dt))
            : MakeDesc(shape, ToGeType(dt));
        const std::string data_name =
            node_name + "_" + kInputNames[i];
        ge::Operator data =
            ge::OperatorFactory::CreateOperator(data_name.c_str(), "Data");
        data.SetAttr("index", static_cast<int64_t>(i));
        data.UpdateInputDesc("x", desc);
        data.UpdateOutputDesc("y", desc);
        graph.AddOp(data);
        node.SetInput(kInputNames[i].c_str(), data);
        data_nodes.push_back(data);
    }

    for (size_t i = 0; i < kNumOutputs; ++i) {
        node.UpdateOutputDesc(
            kOutputNames[i].c_str(),
            MakeUnknownRankDesc(output_decl_dtype));
    }

    graph.SetInputs(data_nodes)
        .SetOutputs(std::vector<ge::Operator>{node});
    return {node, node_name};
}

// Deterministic state-tensor values (finite, non-extreme, normal value range).
inline std::vector<double> StateValues(const std::vector<int64_t> &shape,
                                       int slot)
{
    const int64_t count = Numel(shape);
    std::vector<double> values(
        static_cast<size_t>(std::max<int64_t>(0, count)));
    for (size_t i = 0; i < values.size(); ++i) {
        const int64_t idx = static_cast<int64_t>(i);
        switch (slot) {
            case 0:  // var
                values[i] = static_cast<double>((idx % 7) - 3) * 0.1;
                break;
            case 1:  // m
                values[i] = static_cast<double>((idx % 5) - 2) * 0.05;
                break;
            case 2:  // v
                values[i] = static_cast<double>((idx % 4) + 1) * 0.01;
                break;
            case 3:  // vhat
                values[i] = static_cast<double>((idx % 3) + 1) * 0.01;
                break;
            case 10:  // grad
                values[i] = static_cast<double>((idx % 11) - 5) * 0.02;
                break;
            default:
                values[i] = 0.0;
                break;
        }
    }
    return values;
}

inline double RoundTo(double value, DType dtype)
{
    const std::vector<uint8_t> bytes = Encode({value}, dtype);
    return Decode(bytes.data(), 0U, dtype);
}

inline std::vector<ge::Tensor> MakeFeeds(const Case &test_case)
{
    const HyperParams hp = DefaultHyperParams();
    const DType dt = test_case.dtype;
    const DType gdt = test_case.grad_dtype;

    auto state_feed = [&](int slot) {
        const auto &shape = (slot == 10)
            ? test_case.grad_shape : test_case.state_shape;
        const DType used = (slot == 10) ? gdt : dt;
        std::vector<double> raw = StateValues(
            (slot == 10) ? test_case.grad_shape : test_case.state_shape,
            slot);
        for (double &v : raw) v = RoundTo(v, used);
        return MakeFeed(
            (slot == 10) ? test_case.grad_shape : test_case.state_shape,
            used, raw);
    };

    auto scalar_feed = [&](double value) {
        const int64_t n = std::max<int64_t>(1, Numel(test_case.scalar_shape));
        std::vector<double> vals(static_cast<size_t>(n), value);
        for (double &v : vals) v = RoundTo(v, dt);
        return MakeFeed(test_case.scalar_shape, dt, vals);
    };

    return {
        state_feed(0),   // var
        state_feed(1),   // m
        state_feed(2),   // v
        state_feed(3),   // vhat
        scalar_feed(hp.beta1_power),
        scalar_feed(hp.beta2_power),
        scalar_feed(hp.lr),
        scalar_feed(hp.beta1),
        scalar_feed(hp.beta2),
        scalar_feed(hp.epsilon),
        state_feed(10),  // grad
    };
}

// Independent CPU reference: AMSGrad single-step update (spec formula).
// Matches DESIGN §4.1 golden = tf.raw_ops.ResourceApplyAdamWithAmsgrad: TF
// receives scalar hyperparams as dtype-typed tensors and computes in the
// variable dtype, so the golden must round scalars to the target dtype before
// computing (same as MakeFeeds does for the kernel input).  Does not call
// kernel or GEIR derivation.
inline ExpectedOutput MakeExpected(const Case &test_case)
{
    ExpectedOutput expected;
    if (test_case.expect_reject) {
        return expected;
    }

    const HyperParams hp = DefaultHyperParams();
    const DType dt = test_case.expected_dtype;
    const auto &shape = test_case.expected_shape;
    const int64_t n = Numel(shape);

    std::vector<double> var = StateValues(test_case.state_shape, 0);
    std::vector<double> m = StateValues(test_case.state_shape, 1);
    std::vector<double> v = StateValues(test_case.state_shape, 2);
    std::vector<double> vhat = StateValues(test_case.state_shape, 3);
    std::vector<double> grad = StateValues(test_case.grad_shape, 10);

    // Round state-tensor inputs to dtype precision (matching kernel I/O dtype).
    for (size_t i = 0; i < var.size(); ++i) {
        var[i] = RoundTo(var[i], dt);
        m[i] = RoundTo(m[i], dt);
        v[i] = RoundTo(v[i], dt);
        vhat[i] = RoundTo(vhat[i], dt);
        grad[i] = RoundTo(grad[i], dt);
    }

    // Round scalar hyperparams to dtype before computing — DESIGN §4.1: golden
    // = tf.raw_ops.ResourceApplyAdamWithAmsgrad, which receives dtype-typed
    // scalars (e.g. bf16(0.999)=1.0 → alpha=0; f16(1e-8)=0.0).  Without this
    // rounding the golden diverges from the kernel for f16/bf16.
    const double beta1_power = RoundTo(hp.beta1_power, dt);
    const double beta2_power = RoundTo(hp.beta2_power, dt);
    const double lr = RoundTo(hp.lr, dt);
    const double beta1 = RoundTo(hp.beta1, dt);
    const double beta2 = RoundTo(hp.beta2, dt);
    const double epsilon = RoundTo(hp.epsilon, dt);

    // alpha is a T-dtype scalar in TF (each op rounds to dtype); mirror that
    // here so bf16 alpha = round(lr * round(sqrt(round(1 - 1.0))) / round(...))
    // collapses to 0 exactly as TF does.
    const double one_minus_b2p = RoundTo(1.0 - beta2_power, dt);
    const double sqrt_term = RoundTo(std::sqrt(one_minus_b2p), dt);
    const double lr_sqrt = RoundTo(lr * sqrt_term, dt);
    const double one_minus_b1p = RoundTo(1.0 - beta1_power, dt);
    const double alpha = RoundTo(lr_sqrt / one_minus_b1p, dt);

    // Precompute (1 - beta1) and (1 - beta2) in T-dtype (TF scalar arithmetic).
    const double one_minus_beta1 = RoundTo(1.0 - beta1, dt);
    const double one_minus_beta2 = RoundTo(1.0 - beta2, dt);

    std::vector<double> m_new(var.size());
    std::vector<double> v_new(var.size());
    std::vector<double> vhat_new(var.size());
    std::vector<double> var_new(var.size());

    for (size_t i = 0; i < var.size(); ++i) {
        // TF incremental form (spec math_semantics.formula):
        //   m += (grad - m) * (1 - beta1)
        //   v += (grad*grad - v) * (1 - beta2)
        //   vhat = where(vhat < v_new, v_new, vhat)
        //   var -= (m_new * alpha) / (sqrt(vhat_new) + epsilon)
        // Each arithmetic op rounds to T dtype, matching the kernel's T-dtype
        // vector ops (kernel verified consistent with TF via blackbox 612/612).
        // Without per-op rounding, near-zero products (e.g. m_new * alpha ≈ 6e-7
        // for f16) diverge by several subnormal ULPs → large relative error.
        const double grad_m = RoundTo(grad[i] - m[i], dt);
        const double delta_m = RoundTo(grad_m * one_minus_beta1, dt);
        m_new[i] = RoundTo(m[i] + delta_m, dt);

        const double gg = RoundTo(grad[i] * grad[i], dt);
        const double gg_v = RoundTo(gg - v[i], dt);
        const double delta_v = RoundTo(gg_v * one_minus_beta2, dt);
        v_new[i] = RoundTo(v[i] + delta_v, dt);

        vhat_new[i] = RoundTo(
            (vhat[i] < v_new[i]) ? v_new[i] : vhat[i], dt);

        const double sqrt_vhat = RoundTo(std::sqrt(vhat_new[i]), dt);
        const double denom = RoundTo(sqrt_vhat + epsilon, dt);
        const double m_alpha = RoundTo(m_new[i] * alpha, dt);
        const double quotient = RoundTo(m_alpha / denom, dt);
        var_new[i] = RoundTo(var[i] - quotient, dt);
    }

    const size_t out_count = static_cast<size_t>(std::max<int64_t>(0, n));

    // Four outputs: var, m, v, vhat (in-place aliases).
    // Each output has the same shape; values differ per output.
    for (size_t out = 0; out < kNumOutputs; ++out) {
        OutputSpec s;
        s.shape = shape;
        s.dtype = dt;
        s.values.resize(out_count);
        for (size_t i = 0; i < out_count && i < var.size(); ++i) {
            switch (out) {
                case 0: s.values[i] = RoundTo(var_new[i], dt); break;
                case 1: s.values[i] = RoundTo(m_new[i], dt); break;
                case 2: s.values[i] = RoundTo(v_new[i], dt); break;
                case 3: s.values[i] = RoundTo(vhat_new[i], dt); break;
            }
        }
        expected.outputs.push_back(std::move(s));
    }
    return expected;
}

inline std::string FeedText(const Case &test_case)
{
    return std::string("var:") + ShapeString(test_case.state_shape) + "/" +
        GeTypeName(ToGeType(test_case.dtype)) + ",grad:" +
        ShapeString(test_case.grad_shape) + "/" +
        GeTypeName(ToGeType(test_case.grad_dtype));
}

}  // namespace geir_test::adapter

#endif
