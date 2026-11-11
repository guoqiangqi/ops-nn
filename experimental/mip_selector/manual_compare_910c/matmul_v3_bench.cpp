// Direct CANN MatMulV3 harness for same-type FP32, BF16 and FP16.
#include <acl/acl.h>
#include <acl/acl_op.h>
#include <acl/acl_op_compiler.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace {
struct Options {
    int device = 0, warmup = 5, repetitions = 5;
    int m = 0, n = 0, k = 0;
    std::string dtype;
};

Options Parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) throw std::invalid_argument("missing option value");
        const std::string key = argv[i], value = argv[i + 1];
        if (key == "--dtype") {
            o.dtype = value;
            continue;
        }
        std::size_t consumed = 0;
        const int number = std::stoi(value, &consumed);
        if (consumed != value.size()) throw std::invalid_argument("invalid " + key);
        if (key == "--device") o.device = number;
        else if (key == "--m") o.m = number;
        else if (key == "--n") o.n = number;
        else if (key == "--k") o.k = number;
        else if (key == "--warmup") o.warmup = number;
        else if (key == "--repetitions") o.repetitions = number;
        else throw std::invalid_argument("unknown option " + key);
    }
    if (std::min({o.m, o.n, o.k, o.repetitions}) < 1 || o.warmup < 0 ||
        o.device < 0 || std::max({o.m, o.n, o.k}) > 1000000)
        throw std::invalid_argument("dimensions, device or repetition count out of range");
    return o;
}

void Check(int rc, const char* operation) {
    if (rc == 0) return;
    const char* detail = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(operation) + " failed with " +
        std::to_string(rc) + (detail ? std::string(" ") + detail : ""));
}

struct Runtime {
    aclrtStream stream = nullptr;
    int device = -1;
    Runtime() { Check(aclInit(nullptr), "aclInit"); }
    void Start(int index) {
        Check(aclrtSetDevice(index), "aclrtSetDevice");
        device = index;
        Check(aclrtCreateStream(&stream), "aclrtCreateStream");
    }
    ~Runtime() {
        if (stream) aclrtDestroyStream(stream);
        if (device >= 0) aclrtResetDevice(device);
        aclFinalize();
    }
};

struct Tensor {
    void* data = nullptr;
    aclTensorDesc* desc = nullptr;
    aclDataBuffer* buffer = nullptr;
    std::size_t bytes = 0;
    void Allocate(aclDataType type, std::size_t width, int rows, int cols) {
        const std::int64_t shape[] = {rows, cols};
        bytes = static_cast<std::size_t>(rows) * cols * width;
        Check(aclrtMalloc(&data, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
        desc = aclCreateTensorDesc(type, 2, shape, ACL_FORMAT_ND);
        buffer = aclCreateDataBuffer(data, bytes);
        if (!desc || !buffer) throw std::runtime_error("could not create tensor or data buffer");
    }
    ~Tensor() {
        if (buffer) aclDestroyDataBuffer(buffer);
        if (desc) aclDestroyTensorDesc(desc);
        if (data) aclrtFree(data);
    }
};

struct Attributes {
    aclopAttr* ptr = aclopCreateAttr();
    ~Attributes() { if (ptr) aclopDestroyAttr(ptr); }
};

constexpr float kInputs[] = {0.125f, 0.0625f, 0.09375f, 0.03125f};
constexpr std::uint16_t kHalf[] = {0x3000, 0x2c00, 0x2e00, 0x2800};
constexpr std::uint16_t kBfloat[] = {0x3e00, 0x3d80, 0x3dc0, 0x3d00};

double HalfToDouble(std::uint16_t bits) {
    const int exponent = (bits >> 10) & 31;
    const int fraction = bits & 1023;
    if (exponent == 31 || bits & 0x8000)
        throw std::runtime_error("invalid FP16 output");
    return exponent ? std::ldexp(1024.0 + fraction, exponent - 25)
                    : std::ldexp(static_cast<double>(fraction), -24);
}

float BfloatToFloat(std::uint16_t bits) {
    const std::uint32_t extended = static_cast<std::uint32_t>(bits) << 16;
    float value;
    std::memcpy(&value, &extended, sizeof(value));
    return value;
}

double Reference(int m, int n, int k) {
    double sum = 0;
    for (int r = 0; r < 4; ++r) {
        sum += static_cast<double>((k + 3 - r) / 4) *
            kInputs[(m + r) % 4] * kInputs[(n + r) % 4];
    }
    return sum;
}

template<class T>
void CopyInput(const Tensor& target, int rows, int cols, const T (&pattern)[4]) {
    std::vector<T> input(static_cast<std::size_t>(rows) * cols);
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < cols; ++col)
            input[static_cast<std::size_t>(row) * cols + col] = pattern[(row + col) % 4];
    Check(aclrtMemcpy(target.data, target.bytes, input.data(), target.bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE), "copy input");
}

template<class T, class Decode>
double Run(const Options& o, aclDataType type, const T (&pattern)[4], Decode decode) {
    Runtime runtime;
    runtime.Start(o.device);
    Tensor a, b, c;
    a.Allocate(type, sizeof(T), o.m, o.k);
    b.Allocate(type, sizeof(T), o.k, o.n);
    c.Allocate(type, sizeof(T), o.m, o.n);
    CopyInput(a, o.m, o.k, pattern);
    CopyInput(b, o.k, o.n, pattern);

    Attributes attributes;
    if (!attributes.ptr) throw std::runtime_error("aclopCreateAttr failed");
    Check(aclopSetAttrBool(attributes.ptr, "transpose_x1", false), "transpose_x1");
    Check(aclopSetAttrBool(attributes.ptr, "transpose_x2", false), "transpose_x2");
    Check(aclopSetAttrInt(attributes.ptr, "offset_x", 0), "offset_x");
    Check(aclopSetAttrInt(attributes.ptr, "opImplMode", 1), "opImplMode");
    aclTensorDesc* input_desc[] = {a.desc, b.desc};
    aclDataBuffer* inputs[] = {a.buffer, b.buffer};
    aclTensorDesc* output_desc[] = {c.desc};
    aclDataBuffer* outputs[] = {c.buffer};
    Check(aclopCompileAndExecuteV2("MatMulV3", 2, input_desc, inputs, 1, output_desc,
                                  outputs, attributes.ptr, ACL_ENGINE_AICORE, ACL_COMPILE_SYS,
                                  nullptr, runtime.stream), "aclopCompileAndExecuteV2");
    Check(aclrtSynchronizeStream(runtime.stream), "compile synchronize");
    const auto launch = [&] {
        Check(aclopExecuteV2("MatMulV3", 2, input_desc, inputs, 1, output_desc, outputs,
                             attributes.ptr, runtime.stream), "aclopExecuteV2");
    };
    for (int i = 0; i < o.warmup; ++i) launch();
    Check(aclrtSynchronizeStream(runtime.stream), "warmup synchronize");
    for (int i = 0; i < o.repetitions; ++i) launch();
    Check(aclrtSynchronizeStream(runtime.stream), "profile synchronize");

    std::vector<T> result(static_cast<std::size_t>(o.m) * o.n);
    Check(aclrtMemcpy(result.data(), c.bytes, c.data, c.bytes,
                      ACL_MEMCPY_DEVICE_TO_HOST), "copy result");
    double max_relative_error = 0;
    for (int row = 0; row < o.m; ++row) {
        for (int col = 0; col < o.n; ++col) {
            const double expected = Reference(row, col, o.k);
            const double actual = decode(result[static_cast<std::size_t>(row) * o.n + col]);
            if (!std::isfinite(actual)) throw std::runtime_error("non-finite output");
            max_relative_error = std::max(max_relative_error, std::abs(actual - expected) / expected);
        }
    }
    return max_relative_error;
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto o = Parse(argc, argv);
        double error;
        if (o.dtype == "fp32") error = Run(o, ACL_FLOAT, kInputs, [](float v) { return v; });
        else if (o.dtype == "bf16") error = Run(o, ACL_BF16, kBfloat, BfloatToFloat);
        else if (o.dtype == "fp16") error = Run(o, ACL_FLOAT16, kHalf, HalfToDouble);
        else throw std::invalid_argument("dtype must be fp32, bf16 or fp16");
        std::cout << std::setprecision(12)
                  << "{\"kind\":\"matmul_v3_event\",\"dtype\":\"" << o.dtype
                  << "\",\"pid\":" << getpid() << ",\"device\":" << o.device
                  << ",\"m\":" << o.m << ",\"n\":" << o.n << ",\"k\":" << o.k
                  << ",\"repetitions\":" << o.repetitions
                  << ",\"max_relative_error\":" << error << "}\n";
        return error <= .02 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
