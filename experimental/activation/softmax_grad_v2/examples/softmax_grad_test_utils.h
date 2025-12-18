#pragma once

#include <vector>
#include <random>
#include <chrono>
#include <cmath>
#include <iostream>

// 测试用例描述
struct SoftmaxGradV2TestCase {
    std::vector<int64_t> shape;  // ND shape
    int64_t axis;                // softmax dim，允许负轴
};

// 1. CPU 参考实现（float 版）
// 公式：dx = softmax * (grad_softmax - sum(softmax * grad_softmax, axis, keepdims=True))
inline void SoftmaxGradV2Cpu(const std::vector<int64_t> &shape, int64_t axis,
                           const float *softmax, const float *grad_softmax,
                           float *grad_x)
{
    int64_t rank = static_cast<int64_t>(shape.size());
    if (axis < 0) axis += rank;

    int64_t outer = 1;
    int64_t inner = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= shape[i];
    for (int64_t i = axis + 1; i < rank; ++i) inner *= shape[i];
    int64_t dim = shape[axis];

    for (int64_t o = 0; o < outer; ++o) {
        for (int64_t in = 0; in < inner; ++in) {
            double sum = 0.0;
            for (int64_t j = 0; j < dim; ++j) {
                int64_t idx = ((o * dim + j) * inner + in);
                double y  = static_cast<double>(softmax[idx]);
                double dy = static_cast<double>(grad_softmax[idx]);
                sum += y * dy;
            }
            for (int64_t j = 0; j < dim; ++j) {
                int64_t idx = ((o * dim + j) * inner + in);
                double y  = static_cast<double>(softmax[idx]);
                double dy = static_cast<double>(grad_softmax[idx]);
                double dx = (dy - sum) * y;
                grad_x[idx] = static_cast<float>(dx);
            }
        }
    }
}

// 固定随机种子，这样 CPU 和 NPU 用同一样本
inline void FillRandom(std::vector<float> &v, float low, float high, uint32_t seed)
{
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(low, high);
    for (auto &x : v) x = dist(gen);
}

// 精度对比：返回 maxAbs / maxRel，同时打印出来
inline std::pair<double, double> CompareTensor(const std::vector<float> &ref,
                                               const std::vector<float> &test,
                                               double atol = 1e-3,
                                               double rtol = 1e-3)
{
    if (ref.size() != test.size()) {
        std::cerr << "Size mismatch: ref=" << ref.size()
                  << ", test=" << test.size() << std::endl;
        return {1e9, 1e9};
    }
    double maxAbs = 0.0;
    double maxRel = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i];
        double b = test[i];
        double absDiff = std::abs(a - b);
        double denom = std::max(std::abs(a), 1e-6);
        double relDiff = absDiff / denom;
        if (absDiff > maxAbs) maxAbs = absDiff;
        if (relDiff > maxRel) maxRel = relDiff;
    }
    std::cout << "MaxAbsDiff = " << maxAbs
              << ", MaxRelDiff = " << maxRel
              << " (atol=" << atol << ", rtol=" << rtol << ")\n";
    return {maxAbs, maxRel};
}

// 简单计时工具：返回单次平均毫秒
template <typename Fn>
inline double Benchmark(Fn &&fn, int warmup = 5, int iters = 50)
{
    for (int i = 0; i < warmup; ++i) fn();

    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto end = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(end - start).count();
    return ms / iters;
}
