#ifndef OP_DEF_REGISTRY_H
#define OP_DEF_REGISTRY_H

#include <string>
#include <vector>
#include <map>

namespace ge {

using graphStatus = int;
constexpr graphStatus GRAPH_SUCCESS = 0;
constexpr graphStatus GRAPH_FAILED = 1;

using DataType = int;
using Format = int;

struct TensorDesc {
    std::vector<int64_t> shape;
    DataType dt = 0;
    Format fmt = 0;
    int64_t GetShapeSize() const {
        int64_t s = 1;
        for (auto dim : shape) s *= dim;
        return s;
    }
    DataType GetDataType() const { return dt; }
    Format GetFormat() const { return fmt; }
};

struct OpDef {
    std::string name_;
    OpDef() = default;
    explicit OpDef(const char* name) : name_(name) {}
    struct InputBuilder {
        OpDef* parent_ = nullptr;
        InputBuilder(OpDef* p) : parent_(p) {}
        template<typename T> T& ParamType(int) { return *static_cast<T*>(this); }
    };
    struct OutputBuilder {
        OpDef* parent_ = nullptr;
        OutputBuilder(OpDef* p) : parent_(p) {}
        template<typename T> T& ParamType(int) { return *static_cast<T*>(this); }
    };
    struct AICoreSetter {
        OpDef* parent_ = nullptr;
        AICoreSetter(OpDef* p) : parent_(p) {}
        template<typename T> T& AddConfig(const char*, const T&) { return *static_cast<T*>(this); }
    };
    InputBuilder Input(const char*) { return InputBuilder(this); }
    OutputBuilder Output(const char*) { return OutputBuilder(this); }
    AICoreSetter AICore() { return AICoreSetter(this); }
    OpDef& SetAttr(const char*, const void*, size_t) { return *this; }
};

struct OpAICoreConfig {
    OpAICoreConfig() = default;
    OpAICoreConfig& DynamicCompileStaticFlag(bool) { return *this; }
    OpAICoreConfig& DynamicFormatFlag(bool) { return *this; }
    OpAICoreConfig& DynamicRankSupportFlag(bool) { return *this; }
    OpAICoreConfig& DynamicShapeSupportFlag(bool) { return *this; }
    OpAICoreConfig& NeedCheckSupportFlag(bool) { return *this; }
    OpAICoreConfig& PrecisionReduceFlag(bool) { return *this; }
};

struct OpDefRegistry {
    static std::map<std::string, OpDef*>& Registry() {
        static std::map<std::string, OpDef*> reg;
        return reg;
    }
    static void Add(const char* name, OpDef* def) {
        Registry()[name] = def;
    }
    static OpDef* Get(const char* name) {
        auto it = Registry().find(name);
        if (it != Registry().end()) return it->second;
        return nullptr;
    }
};

} // namespace ge

#define OP_ADD(op_class_name) \
    static ::ops::op_class_name* op_class_name##_creator(const char* name) { \
        return new ::ops::op_class_name(name); \
    }

#endif // OP_DEF_REGISTRY_H
